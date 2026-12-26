"""scripts/train_teacher.py and scripts/auto_label.py with a fake network: splits, quality check, manifest (no GPU, no real data)."""

import hashlib
import json
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
import yaml

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter
from scripts import auto_label as al
from scripts import train_detection as td
from scripts import train_teacher as tt
from src.platform.labeling.auto_label import Detections
from src.platform.training import flywheel as fw
from src.platform.training import gate
from tests.platform.test_flywheel import GUARD
from tests.scripts.test_label_queue import REFS, SIZE, _queue, env  # noqa: F401 - env is a fixture

DRIVES = {f"{i:06d}": f"drive{i // 2}" for i in range(9)}


def test_held_out_drives_leave_the_training_completely():
    train, held = tt.split_by_drive([f"{i:06d}" for i in range(6)], ["000006"], DRIVES, ["drive1"])
    assert held == ["000002", "000003"] and train == ["000000", "000001", "000004", "000005"]


@pytest.mark.parametrize("val, holdout, word", [
    (["000006"], ["drive9"], "without a frame"),
    (["000005"], ["drive1"], "both official splits"),  # 000004 of the same drive is in train
])
def test_unusable_splits_are_refused(val, holdout, word):
    with pytest.raises(ValueError, match=word):
        tt.split_by_drive([f"{i:06d}" for i in range(5)], val, DRIVES, holdout)


def test_settings_name_five_drives_and_a_lower_limit():
    settings = yaml.safe_load(tt.SETTINGS.read_text())
    assert len(set(settings["holdout_drives"])) == 5 and 0.5 < settings["min_covered"] < 1 and 0.5 < settings["min_precision"] < 1
    assert 0.05 <= settings["hide_from"] < 0.2  # the network reports nothing below 0.05


class FakeTrainer:
    seen: dict = {}

    def __init__(self, model_name, profile):
        self.model_name = model_name

    def train(self, **kw):
        FakeTrainer.seen = kw
        best = kw["project_dir"] / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"trained")
        exp = mlflow.get_experiment_by_name(kw["experiment_name"])
        with mlflow.start_run(experiment_id=exp.experiment_id, tags={"source": "real"}) as run:
            mlflow.log_artifact(str(best))
        return SimpleNamespace(run_id=run.info.run_id, best_weights=best)


def _network(boxes):
    """Finds these (class, score, x0, y0, x1, y1) in every picture."""
    a = np.array(boxes, dtype=float).reshape(-1, 6)
    return lambda weights, pictures, imgsz: [Detections(a[:, 0].astype(int), a[:, 1], a[:, 2:]) for _ in pictures]


@pytest.fixture
def teacher(env, monkeypatch):  # noqa: F811
    """Trains the fake teacher. The fixture pictures of the object benchmark hold known boxes."""
    mlflow.create_experiment(tt.EXPERIMENT, artifact_location=(env / "art2").as_uri())
    root = env / "data/kitti/object"
    ids = (root / "ImageSets/train.txt").read_text().split()
    val = (root / "ImageSets/val.txt").read_text().split()
    monkeypatch.setattr(tt, "load_object_drive_map", lambda *a: {i: "held" if i in ids[:2] else f"d{i}" for i in ids + val})
    monkeypatch.setattr(tt, "YOLOTrainer", FakeTrainer)
    monkeypatch.setattr(tt.torch.cuda, "is_available", lambda: True)
    settings = env / "teacher.yaml"
    settings.write_text(yaml.dump({"holdout_drives": ["held"], "min_precision": 0.8, "min_covered": 0.7, "keep_margin": 0.1, "hide_from": 0.05}))
    for module in (tt, al):
        monkeypatch.setattr(module, "SETTINGS", settings)
    (env / "w").mkdir()
    (env / "w/yolo11m.pt").write_bytes(b"start")

    def run(capsys, network):
        # a library that switched the active experiment during the training must not cost its report
        monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", "0")
        monkeypatch.setattr(tt, "predict", network)
        monkeypatch.setattr(al, "predict", network)
        argv = ["--model", "yolo11m", "--weights-dir", str(env / "w"), "--work-dir", str(env / "work")]
        assert tt.main(argv) == 0
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    return SimpleNamespace(run=run, env=env, root=root, held=ids[:2], train=ids[2:])


def test_teacher_never_sees_held_out_or_val_frames(teacher, capsys):
    report = teacher.run(capsys, _network([]))
    labels = teacher.env / "work/yolo11m/yolo/labels"
    assert sorted(p.stem for p in (labels / "train").iterdir()) == teacher.train
    assert sorted(p.stem for p in (labels / "val").iterdir()) == teacher.held
    assert "not the official val split" in FakeTrainer.seen["eval_protocol"]
    assert FakeTrainer.seen["split_hash"] == KITTIDetectionAdapter(teacher.root, split="train", profile="local-gpu").compute_split_hash()
    logged = json.loads((teacher.env / "art2" / report["run_id"] / "artifacts/teacher.json").read_text())
    assert logged == {k: v for k, v in report.items() if k != "run_id"}
    assert logged["weights_sha256"] == hashlib.sha256(b"trained").hexdigest() and logged["quality"]["Car"]["precision"] == 0


def _strong(teacher, capsys, **quality):
    """A teacher whose report says that it is good enough."""
    report = teacher.run(capsys, _network([(0, 0.9, 10, 20, 60, 80), (1, 0.2, 5, 5, 9, 9)]))
    run_id = report.pop("run_id")
    good = {"precision": 0.9, "recall": 0.6, "covered": 0.9, "real_boxes": 5}
    report |= {"thresholds": dict.fromkeys(al.YOLO_CLASSES, 0.5), "quality": {c: good | quality for c in al.YOLO_CLASSES}}
    mlflow.MlflowClient().log_dict(run_id, report, tt.ARTIFACT)
    return run_id


def _label(queue, run_id):
    return al.main([*queue, "--teacher-run", run_id])


def test_teacher_labels_become_a_manifest_that_the_training_accepts(teacher, capsys, tmp_path):
    run_id, queue = _strong(teacher, capsys), _queue()
    assert _label(queue, run_id) == 0, capsys.readouterr().err
    result = json.loads(capsys.readouterr().out)
    uri = mlflow.get_tracking_uri()
    extra = td.load_flywheel(result["run_id"], result["sha256"], uri, teacher.root)
    assert extra.label_source == "teacher" and len(extra.frames) == len(REFS)
    (box,) = extra.reviewed["0000", "000001"].boxes  # the pedestrian is below the threshold: painted over
    assert extra.reviewed["0000", "000001"].hidden == ((5.0, 5.0, 9.0, 9.0),)
    assert mlflow.get_run(result["run_id"]).data.metrics["hidden_places"] == len(REFS)
    assert box.class_name == "Car" and (box.bbox_2d.x_min, box.bbox_2d.y_max) == (10.0, 80.0)
    assert extra.reviewed["0000", "000001"].size == SIZE
    run = mlflow.get_run(result["run_id"])
    assert (run.data.tags["label_source"], run.data.tags["teacher_run"]) == ("teacher", run_id)
    assert (run.data.metrics["boxes_Car"], run.data.metrics["boxes_Pedestrian"]) == (3, 0)

    # The same two files without the server, as on Kaggle.
    for name in (fw.MANIFEST_ARTIFACT, fw.MATCHES_ARTIFACT):
        mlflow.artifacts.download_artifacts(run_id=result["run_id"], artifact_path=name, dst_path=str(tmp_path / "files"))
    empty = f"sqlite:///{tmp_path / 'empty.db'}"
    assert td.load_flywheel(result["run_id"], result["sha256"], empty, teacher.root, tmp_path / "files") == extra
    with pytest.raises(td.UsageError, match="sha256"):
        td.load_flywheel(result["run_id"], "0" * 64, empty, teacher.root, tmp_path / "files")


@pytest.mark.parametrize("quality, word", [({"covered": 0.6}, "covered 0.600"), ({"precision": 0.5}, "precision 0.500")])
def test_weak_teacher_labels_nothing(teacher, capsys, quality, word):
    run_id = _strong(teacher, capsys, **quality)
    assert _label(_queue(), run_id) == 1
    err = capsys.readouterr().err
    assert "too weak" in err and word in err


def test_replaced_weights_and_archived_teachers_are_refused(teacher, capsys):
    run_id = _strong(teacher, capsys)
    weights = teacher.env / "art2" / run_id / "artifacts/best.pt"
    weights.write_bytes(b"other")
    assert _label(_queue(), run_id) == 1 and "not the model that was measured" in capsys.readouterr().err
    weights.write_bytes(b"trained")
    mlflow.tracking.MlflowClient().set_tag(run_id, "archived", "true")
    assert _label(_queue(), run_id) == 1 and "archived" in capsys.readouterr().err


def test_only_frames_that_wait_for_labels_are_labelled(teacher, capsys):
    run_id = _strong(teacher, capsys)
    assert _label(_queue("dataset_gt"), run_id) == 1 and "do not wait for labels" in capsys.readouterr().err


def test_a_manifest_must_name_its_teacher():
    frame = {"ref": REFS[0], "size": [200, 100], "boxes": []}
    manifest = {"version": 1, "label_source": "teacher", "sources": GUARD.sources, "frames": [frame]}
    with pytest.raises(ValueError, match="names its teacher"):
        fw.verify_manifest(manifest, GUARD)
    assert fw.verify_manifest(manifest | {"teacher": {"run": "r"}}, GUARD)
    with pytest.raises(ValueError, match="names its teacher"):
        fw.verify_manifest(manifest | {"label_source": "human", "teacher": {"run": "r"}}, GUARD)


def test_only_a_teacher_may_hide_places_and_only_inside_the_picture():
    def check(source, version=2, **frame):
        frame = {"ref": REFS[0], "size": [200, 100], "boxes": [], **frame}
        extra = {"teacher": {"run": "r"}} if source == "teacher" else {}
        return fw.verify_manifest({"version": version, "label_source": source, "sources": GUARD.sources, "frames": [frame]} | extra, GUARD)

    assert check("teacher", hidden=[[0, 0, 200, 100]])
    for source, version in (("human", 2), ("teacher", 1)):  # older code reads version 1 and would not paint
        with pytest.raises(ValueError, match="need a teacher"):
            check(source, version, hidden=[[0, 0, 20, 10]])
    with pytest.raises(ValueError, match="need a teacher"):
        check("teacher")
    for bad in ([0, 0, 201, 100], [5, 5, 5, 9], [0, 0, float("nan"), 9], [0, 0, 9]):
        with pytest.raises(ValueError):
            check("teacher", hidden=[bad])


def test_teacher_is_measured_again_without_a_training(teacher, capsys, monkeypatch):
    from scripts import measure_teacher as mt

    old = teacher.run(capsys, _network([(0, 0.9, 10, 20, 60, 80)]))
    client = mlflow.MlflowClient()
    for key, value in (("seed", "42"), ("model_config_hash", "c")):
        client.log_param(old["run_id"], key, value)
    report = {k: v for k, v in old.items() if k not in ("run_id", "hide_from", "hidden_area")}
    client.log_dict(old["run_id"], report, tt.ARTIFACT)  # as before places were hidden
    argv = ["--run", old["run_id"], "--kitti-root", str(teacher.root)]
    assert mt.main(argv) == 0
    new = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert new.pop("run_id") != old.pop("run_id") and new == old
    settings = yaml.safe_load(tt.SETTINGS.read_text())
    tt.SETTINGS.write_text(yaml.dump(settings | {"holdout_drives": ["other"]}))
    monkeypatch.setattr(tt, "held_out", lambda *a: (None, [], []))
    assert mt.main(argv) == 1 and "other held-out drives" in capsys.readouterr().err


def test_selection_cannot_claim_teacher_labels():
    with pytest.raises(ValueError, match="checked teacher"):
        fw.check_label_source("teacher", True)


def test_gate_counts_teacher_labels_but_not_unlabelled_or_dataset_ones():
    assert {"teacher", "human"} == gate.TRUSTED_LABELS
