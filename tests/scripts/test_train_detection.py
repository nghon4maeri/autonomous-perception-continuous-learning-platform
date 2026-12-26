"""scripts/train_detection.py on a tiny synthetic KITTI fixture (CPU, no real data, fake trainer)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.platform.training import flywheel as fw
from tests.datasets.test_adapters import write_fake_png
from tests.platform.test_flywheel import GUARD

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load("smoke_train_detection")
td = _load("train_detection")


@pytest.fixture
def kitti(tmp_path):
    root = tmp_path / "kitti"
    smoke.make_fixture(root, n_train=6, n_val=3)
    return root


@pytest.fixture
def weights(tmp_path):
    d = tmp_path / "weights"
    d.mkdir()
    for m in ("yolov8n", "yolo11n"):
        (d / f"{m}.pt").write_bytes(m.encode())
    return d


class FakeTrainer:
    calls: list = []
    active = 0
    max_active = 0

    def __init__(self, model_name, profile):
        self.model_name, self.profile = model_name, profile

    def train(self, **kw):
        FakeTrainer.active += 1
        FakeTrainer.max_active = max(FakeTrainer.max_active, FakeTrainer.active)
        FakeTrainer.calls.append({"model": self.model_name, "profile": self.profile, **kw})
        FakeTrainer.active -= 1
        return SimpleNamespace(run_id=f"rid-{self.model_name}", metrics={"mAP50": 0.5}, duration_s=3.0)


@pytest.fixture(autouse=True)
def fake_trainer(monkeypatch):
    FakeTrainer.calls, FakeTrainer.active, FakeTrainer.max_active = [], 0, 0
    monkeypatch.setattr(td, "YOLOTrainer", FakeTrainer)
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: True)


def _argv(tmp_path, kitti, weights, *extra):
    return ["--kitti-root", str(kitti), "--yolo-out", str(tmp_path / "yolo"),
            "--weights-dir", str(weights), "--mlflow-uri", f"sqlite:///{tmp_path / 'm.db'}", *extra]


def test_trains_both_models_sequentially_with_hashes_and_weights(tmp_path, kitti, weights, capsys):
    assert td.main(_argv(tmp_path, kitti, weights, "--epochs", "3")) == 0
    assert [c["model"] for c in FakeTrainer.calls] == ["yolov8n", "yolo11n"]
    assert FakeTrainer.max_active == 1
    c = FakeTrainer.calls[0]
    assert c["experiment_name"] == "apcl/track-a/kitti-detection"
    assert c["source"] == "real" and c["profile"] == "local-gpu" and c["seed"] == 42
    assert c["split_hash"] != c["val_split_hash"]
    assert c["weights"] == weights / "yolov8n.pt"
    assert c["extra_params"] == {"epochs": 3}
    assert Path(c["config_path"]).name == "yolov8n_kitti.yaml"
    assert Path(c["dataset_yaml"]).is_file()
    val = (kitti / "ImageSets" / "val.txt").read_text().split()
    assert [p.stem for p in c["latency_images"]] == val and all(p.is_file() for p in c["latency_images"])
    out = capsys.readouterr().out
    assert "run_id=rid-yolov8n" in out and "val_mAP50=0.5000" in out and "duration=3s" in out


def test_local_gpu_uses_full_split_not_dev_cap(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    s = td.dataset_stats(tmp_path / "yolo")
    assert s["train"]["images"] == 6 and s["val"]["images"] == 3  # > local-dev cap of 5 for train
    assert s["train"]["labels"] == 6


def test_hashes_match_adapter(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights))
    from datasets.adapters.kitti.adapter import KITTIDetectionAdapter
    c = FakeTrainer.calls[0]
    assert c["split_hash"] == KITTIDetectionAdapter(root=kitti, split="train", profile="local-gpu").compute_split_hash()
    assert c["val_split_hash"] == KITTIDetectionAdapter(root=kitti, split="val", profile="local-gpu").compute_split_hash()


def test_images_are_symlinks(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert all(p.is_symlink() for p in (tmp_path / "yolo" / "images" / "train").glob("*.png"))


def test_dry_run_does_not_train_and_writes_manifest(tmp_path, kitti, weights, capsys):
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    assert FakeTrainer.calls == []
    m = json.loads((tmp_path / "yolo" / td.MANIFEST_NAME).read_text())
    assert m["counts"] == {"train": 6, "val": 3}
    assert "dry-run" in capsys.readouterr().out


def test_dataset_reused_when_manifest_matches(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    marker = tmp_path / "yolo" / "labels" / "train" / "marker.keep"
    marker.write_text("x")
    capsys.readouterr()
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert "reused" in capsys.readouterr().out
    assert marker.exists()


def test_dataset_rebuilt_when_split_changes(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    (kitti / "ImageSets" / "val.txt").write_text("000008\n")  # was 000006..000008
    capsys.readouterr()
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert "rebuilt" in capsys.readouterr().out
    assert td.dataset_stats(tmp_path / "yolo")["val"]["labels"] == 1


def test_no_cuda_on_local_gpu_exits_nonzero(tmp_path, kitti, weights, monkeypatch):
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: False)
    assert td.main(_argv(tmp_path, kitti, weights)) == td.EXIT_NO_CUDA
    assert FakeTrainer.calls == []


def test_dry_run_allowed_without_cuda(tmp_path, kitti, weights, monkeypatch):
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: False)
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0


def test_missing_mlflow_uri_fails_clearly(tmp_path, kitti, weights, monkeypatch, capsys):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    argv = [a for a in _argv(tmp_path, kitti, weights)[:-2]]
    assert td.main(argv) == td.EXIT_USAGE
    assert "MLFLOW_TRACKING_URI" in capsys.readouterr().err


def test_missing_weights_file_is_usage_error(tmp_path, kitti, weights, capsys):
    (weights / "yolo11n.pt").unlink()
    assert td.main(_argv(tmp_path, kitti, weights)) == td.EXIT_USAGE
    assert "yolo11n.pt" in capsys.readouterr().err
    assert FakeTrainer.calls == []


def test_yolo_out_inside_repo_rejected(tmp_path, kitti, weights):
    argv = _argv(tmp_path, kitti, weights, "--dry-run")
    argv[argv.index("--yolo-out") + 1] = str(td.REPO_ROOT / "yolo_tmp")
    assert td.main(argv) == td.EXIT_USAGE
    assert not (td.REPO_ROOT / "yolo_tmp").exists()


def test_single_model_failure_is_reported_and_nonzero(tmp_path, kitti, weights, monkeypatch, capsys):
    def boom(self, **kw):
        raise RuntimeError("oom")
    monkeypatch.setattr(FakeTrainer, "train", boom)
    assert td.main(_argv(tmp_path, kitti, weights, "--models", "yolov8n")) == 1
    assert "FAILED RuntimeError: oom" in capsys.readouterr().out


def test_experiment_tags_and_loader_options_reach_the_trainer(tmp_path, kitti, weights):
    rc = td.main(_argv(tmp_path, kitti, weights, "--models", "yolo11n", "--epochs", "3", "--workers", "2",
                        "--no-cache",
                        "--experiment", "apcl/track-a/kitti-trainjob", "--tag", "runtime=trainjob"))
    assert rc == 0
    (call,) = FakeTrainer.calls
    assert call["extra_params"] == {"epochs": 3, "workers": 2, "cache": False}
    assert call["experiment_name"] == "apcl/track-a/kitti-trainjob"
    assert call["tags"] == {"runtime": "trainjob"}


@pytest.mark.parametrize("extra", [
    ("--tag", "novalue"), ("--tag", "=x"), ("--tag", "a=1", "--tag", "a=2"), ("--tag", "source=fixture"),
    ("--tag", "promotion=true"),
])
def test_bad_or_reserved_tag_is_a_usage_error(tmp_path, kitti, weights, extra):
    assert td.main(_argv(tmp_path, kitti, weights, *extra)) == 2
    assert not FakeTrainer.calls


def test_labels_of_the_fixed_size_version_are_rebuilt(tmp_path, kitti, weights, capsys):
    """Manifest version 1 marks labels that were normalised with a wrong image size."""
    out = tmp_path / "yolo"
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    label = next((out / "labels" / "train").glob("*.txt"))
    good, before = label.read_text(), td.labels_sha256(out, "train")
    label.write_text("0 0.1 0.1 0.1 0.1")
    assert td.labels_sha256(out, "train") != before
    manifest = out / td.MANIFEST_NAME
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"version": 1}))
    capsys.readouterr()
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    assert "rebuilt" in capsys.readouterr().out
    assert label.read_text() == good and td.labels_sha256(out, "train") == before


def test_label_hashes_reach_the_trainer(tmp_path, kitti, weights):
    assert td.main(_argv(tmp_path, kitti, weights)) == 0
    out = tmp_path / "yolo"
    assert FakeTrainer.calls[0]["data_params"] == {
        "train_labels_sha256": td.labels_sha256(out, "train"), "val_labels_sha256": td.labels_sha256(out, "val"),
    }


def test_directory_that_is_not_ours_is_left_alone(tmp_path, kitti, weights, capsys):
    photo = tmp_path / "yolo" / "images" / "photo.png"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"x")
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 2
    assert photo.read_bytes() == b"x"
    assert "refusing to replace" in capsys.readouterr().err


def test_interrupted_build_is_replaced(tmp_path, kitti, weights, monkeypatch):
    real = td.KITTIYOLOAdapter.build
    monkeypatch.setattr(td.KITTIYOLOAdapter, "build", lambda self: (real(self), 1 / 0))
    with pytest.raises(ZeroDivisionError):
        td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    monkeypatch.setattr(td.KITTIYOLOAdapter, "build", real)
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0


def test_fixture_labels_match_the_drawn_boxes(tmp_path, kitti, weights):
    """Labels in another scale than the image would be cut to slivers at the image edge."""
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    lines = [ln for p in (tmp_path / "yolo" / "labels").rglob("*.txt") for ln in p.read_text().splitlines()]
    assert lines
    for w, h in (map(float, ln.split()[3:]) for ln in lines):
        assert min(w, h) >= 20 / smoke.IMG - 1e-3 and max(w, h) <= 50 / smoke.IMG + 1e-3


@pytest.mark.parametrize("where", ["kitti", "kitti/yolo", "."])
def test_output_is_kept_out_of_the_raw_data(tmp_path, kitti, weights, capsys, where):
    argv = _argv(tmp_path, kitti, weights, "--dry-run")
    argv[argv.index("--yolo-out") + 1] = str(tmp_path / where)
    before = sorted(p for p in tmp_path.rglob("*"))
    assert td.main(argv) == 2
    assert "separate from the KITTI data" in capsys.readouterr().err
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_dataset_of_another_kitti_copy_is_rebuilt(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    other = tmp_path / "copy"
    kitti.rename(other)
    capsys.readouterr()
    assert td.main(_argv(tmp_path, other, weights, "--dry-run")) == 0
    assert "rebuilt" in capsys.readouterr().out


# --- extra frames from the flywheel


CAR = {"label": "Car", "x_min": 0.0, "y_min": 0.0, "x_max": 50.0, "y_max": 25.0}


def _tracking_root(tmp_path, monkeypatch):
    """Sequence 0000 with three frames; frame 1 has a car, a sitting person and a tram."""
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path / "data"))
    root = tmp_path / "data/kitti/tracking/training"
    for i in range(3):
        write_fake_png(root / "image_02/0000" / f"{i:06d}.png", 100, 50)
    box3d = "1.5 1.6 3.9 0 1.5 10 0"
    (root / "calib").mkdir()
    (root / "calib/0000.txt").write_text(f"P2: {smoke.P2}\n")
    (root / "label_02").mkdir()
    (root / "label_02/0000.txt").write_text("".join(
        f"1 {i} {cls} 0 0 0 10 5 60 30 {box3d}\n" for i, cls in enumerate(("Car", "Person", "Tram"))
    ))


def _flywheel_run(tmp_path, monkeypatch, ref="tracking/training/0000/000001", label_source="dataset_gt", **frame):
    monkeypatch.setattr(td.GuardData, "load", lambda root, matches: GUARD if matches.is_file() else 1 / 0)
    manifest = {"version": 1, "label_source": label_source, "sources": GUARD.sources,
                "frames": [{"ref": ref, "score": 1.0, "request_id": "r"} | frame]}
    if label_source == "teacher":
        manifest |= {"teacher": {"run": "t"}, "version": 2 if "hidden" in frame else 1}
    td.mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    exp = td.mlflow.create_experiment("apcl/track-c/smoke-flywheel", artifact_location=(tmp_path / "art").as_uri())
    with td.mlflow.start_run(experiment_id=exp) as run:
        td.mlflow.log_text(fw.manifest_bytes(manifest).decode(), fw.MANIFEST_ARTIFACT)
        td.mlflow.log_text("{}", fw.MATCHES_ARTIFACT)
    return ["--flywheel-run", run.info.run_id, "--flywheel-sha256", hashlib.sha256(fw.manifest_bytes(manifest)).hexdigest()]


def test_flywheel_frames_are_added_to_train_only(tmp_path, kitti, weights, monkeypatch):
    td.main(_argv(tmp_path, kitti, weights))
    plain = FakeTrainer.calls[0]
    _tracking_root(tmp_path, monkeypatch)
    extra = _flywheel_run(tmp_path, monkeypatch)
    assert td.main(_argv(tmp_path, kitti, weights, *extra)) == 0
    call = FakeTrainer.calls[2]
    stats = td.dataset_stats(tmp_path / "yolo")
    assert (stats["train"]["images"], stats["val"]["images"]) == (7, 3)
    label = (tmp_path / "yolo/labels/train/tracking_0000_000001.txt").read_text().splitlines()
    assert label == ["0 0.350000 0.350000 0.500000 0.500000", "1 0.350000 0.350000 0.500000 0.500000"]
    assert (call["split_hash"], call["val_split_hash"]) == (plain["split_hash"], plain["val_split_hash"])
    params, before = call["data_params"], plain["data_params"]
    assert params["val_labels_sha256"] == before["val_labels_sha256"]
    assert params["train_labels_sha256"] != before["train_labels_sha256"]
    assert params["base_train_labels_sha256"] == before["train_labels_sha256"]
    assert (params["flywheel_run"], params["flywheel_manifest_sha256"], params["flywheel_frames"]) == (extra[1], extra[3], "1")
    assert call["tags"]["label_source"] == "dataset_gt"


@pytest.mark.parametrize("boxes, expected", [([CAR], "0 0.250000 0.250000 0.500000 0.500000"), ([], "")])
def test_reviewed_labels_replace_the_ground_truth(tmp_path, kitti, weights, monkeypatch, boxes, expected):
    _tracking_root(tmp_path, monkeypatch)
    (tmp_path / "data/kitti/tracking/training/label_02/0000.txt").unlink()  # not needed: a person has labelled them
    extra = _flywheel_run(tmp_path, monkeypatch, label_source="human", size=[100, 50], boxes=boxes)
    assert td.main(_argv(tmp_path, kitti, weights, *extra)) == 0
    assert (tmp_path / "yolo/labels/train/tracking_0000_000001.txt").read_text() == expected
    assert FakeTrainer.calls[0]["tags"]["label_source"] == "human"


def test_hidden_places_are_painted_in_a_copy_of_the_picture(tmp_path, kitti, weights, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    _tracking_root(tmp_path, monkeypatch)
    (source,) = (tmp_path / "data/kitti/tracking/training").rglob("0000/000001.png")
    cv2.imwrite(str(source), np.full((50, 100, 3), 200, np.uint8))
    before = source.read_bytes()
    extra = _flywheel_run(tmp_path, monkeypatch, label_source="teacher", size=[100, 50], boxes=[CAR], hidden=[[40, 10, 80, 30]])
    assert td.main(_argv(tmp_path, kitti, weights, *extra)) == 0
    made = tmp_path / "yolo/images/train/tracking_0000_000001.png"
    assert not made.is_symlink() and source.read_bytes() == before
    picture = cv2.imread(str(made))
    x1, y1 = int(CAR["x_max"]), int(CAR["y_max"])
    assert (picture[10:30, max(x1, 40):80] == 114).all() and (picture[:y1, int(CAR["x_min"]):x1] == 200).all()
    assert (picture[30:] == 200).all()


def test_labels_for_a_picture_of_another_size_are_refused(tmp_path, kitti, weights, monkeypatch):
    _tracking_root(tmp_path, monkeypatch)
    extra = _flywheel_run(tmp_path, monkeypatch, label_source="human", size=[1242, 375], boxes=[CAR])
    with pytest.raises(ValueError, match="1242"):
        td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra))


def test_flywheel_dataset_is_not_reused_for_a_plain_training(tmp_path, kitti, weights, monkeypatch, capsys):
    _tracking_root(tmp_path, monkeypatch)
    extra = _flywheel_run(tmp_path, monkeypatch)
    td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra))
    td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra))
    assert "(reused)" in capsys.readouterr().out
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert "(rebuilt)" in capsys.readouterr().out
    assert td.dataset_stats(tmp_path / "yolo")["train"]["images"] == 6


@pytest.mark.parametrize("change", [
    {"label_source": "human"}, {"label_source": "auto"}, {"boxes": [], "size": [100, 50]},
    {"label_source": "human", "size": [100, 50], "boxes": [CAR | {"label": "Tram"}]}, {"boxes": []}, {"ref": "object/training/000001"}, {"ref": "tracking/testing/0000/000001"},
    {"ref": "tracking/training/0001/000001"},  # a val drive
])
def test_unsupported_flywheel_manifest_is_refused(tmp_path, kitti, weights, monkeypatch, change):
    _tracking_root(tmp_path, monkeypatch)
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run", *_flywheel_run(tmp_path, monkeypatch, **change))) == 2
    assert not (tmp_path / "yolo").exists()


def test_changed_flywheel_manifest_is_refused(tmp_path, kitti, weights, monkeypatch, capsys):
    _tracking_root(tmp_path, monkeypatch)
    extra = _flywheel_run(tmp_path, monkeypatch)[:3] + ["0" * 64]
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra)) == 2
    assert "sha256" in capsys.readouterr().err
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra[:2])) == 2  # run without hash


def test_flywheel_frame_without_image_or_labels_fails(tmp_path, monkeypatch):
    _tracking_root(tmp_path, monkeypatch)
    root = tmp_path / "data/kitti/tracking"
    for sub in ("images/train", "labels/train"):
        (tmp_path / "out" / sub).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no images"):
        td.add_tracking_frames(root, [("0000", "000009")], tmp_path / "out")
    with pytest.raises(FileNotFoundError, match="0002.txt"):
        td.add_tracking_frames(root, [("0002", "000001")], tmp_path / "out")


def test_archived_or_failed_selection_is_refused(tmp_path, kitti, weights, monkeypatch, capsys):
    _tracking_root(tmp_path, monkeypatch)
    extra = _flywheel_run(tmp_path, monkeypatch)
    client = td.mlflow.MlflowClient()
    client.set_terminated(extra[1], "FAILED")
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra)) == 2
    client.set_terminated(extra[1], "FINISHED")
    client.set_tag(extra[1], "archived", "true")
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run", *extra)) == 2
    assert capsys.readouterr().err.count("archived or did not finish") == 2
