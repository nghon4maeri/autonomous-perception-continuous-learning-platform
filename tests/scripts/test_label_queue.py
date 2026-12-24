"""scripts/label_queue.py: from selected frames to a manifest that a training accepts (no Label Studio, no real data)."""

import hashlib
import json

import mlflow
import pytest

from scripts import label_queue as lq
from scripts import smoke_train_detection as smoke
from scripts import train_detection as td
from src.platform.training import flywheel as fw
from tests.datasets.test_adapters import write_fake_png
from tests.platform.test_flywheel import GUARD, _build, _frame
from tests.platform.test_label_studio import _done, _rect

SIZE = (200, 100)
REFS = [f"tracking/training/0000/{i:06d}" for i in (1, 2, 3)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path / "data"))
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(lq.EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())
    smoke.make_fixture(tmp_path / "data/kitti/object", n_train=6, n_val=3)
    for ref in REFS:
        write_fake_png(tmp_path / "data/kitti/tracking" / lq.image_path(ref), *SIZE)
    monkeypatch.setattr(fw.GuardData, "load", lambda root, matches: GUARD)
    return tmp_path


def _queue(label_source="auto"):
    data = fw.manifest_bytes(_build([_frame("0000", r[-6:]) for r in REFS], label_source=label_source, allow_dataset_gt=True))
    with mlflow.start_run(experiment_id=mlflow.get_experiment_by_name(lq.EXPERIMENT).experiment_id) as run:
        mlflow.log_text(data.decode(), fw.MANIFEST_ARTIFACT)
        mlflow.log_text("{}", fw.MATCHES_ARTIFACT)
    return ["--run", run.info.run_id, "--sha256", hashlib.sha256(data).hexdigest()]


def _tasks(env, queue):
    assert lq.main(["export", *queue, "--out", str(env / "out")]) == 0
    return json.loads((env / "out/tasks.json").read_text())


def _import(env, queue, tasks):
    (env / "export.json").write_text(json.dumps(tasks))
    return lq.main(["import", *queue, "--file", str(env / "export.json")])


def _box(label="Car"):
    return _rect(label, original_width=SIZE[0], original_height=SIZE[1])


def test_tasks_show_the_pictures_without_any_suggestion(env):
    tasks = _tasks(env, _queue())
    assert [t["data"]["ref"] for t in tasks] == REFS and all(set(t) == {"data"} for t in tasks)
    assert tasks[0]["data"]["image"] == "/data/local-files/?d=kitti/tracking/training/image_02/0000/000001.png"
    assert (tasks[0]["data"]["width"], tasks[0]["data"]["height"]) == SIZE
    assert "<RectangleLabels" in (env / "out/labeling_config.xml").read_text()


def test_review_becomes_a_manifest_that_the_training_accepts(env, capsys):
    queue = _queue()
    tasks = _tasks(env, queue)
    tasks[0]["annotations"] = [_done(_box(), _box("Pedestrian"))]
    tasks[1]["annotations"] = [_done()]
    tasks[2]["annotations"] = [_done(_box(), was_cancelled=True)]
    capsys.readouterr()
    assert _import(env, queue, tasks) == 0, capsys.readouterr().err
    result = json.loads(capsys.readouterr().out)
    extra = td.load_flywheel(result["run_id"], result["sha256"], mlflow.get_tracking_uri(), env / "data/kitti/object")
    assert extra.label_source == "human" and extra.frames == (("0000", "000001"), ("0000", "000002"))
    labels = extra.reviewed["0000", "000001"]
    assert labels.size == SIZE and [(b.class_id, b.class_name) for b in labels.boxes] == [(0, "Car"), (1, "Pedestrian")]
    assert (labels.boxes[0].bbox_2d.x_min, labels.boxes[0].bbox_2d.y_max) == (20.0, 60.0)
    assert extra.reviewed["0000", "000002"].boxes == []

    run = mlflow.get_run(result["run_id"])
    assert run.data.tags["label_source"] == "human" and run.data.tags["queue_run"] == queue[1]
    assert run.data.params["queue_sha256"] == queue[3] and run.data.params["manifest_sha256"] == result["sha256"]
    m = run.data.metrics
    assert (m["frames_reviewed"], m["frames_not_reviewed"], m["frames_without_objects"], m["boxes"]) == (2, 1, 1, 2)
    assert [f.path for f in mlflow.artifacts.list_artifacts(run_id=result["run_id"], artifact_path="label_studio")]


def test_frames_nobody_has_reviewed_cannot_be_trained_on(env):
    queue = _queue()
    with pytest.raises(td.UsageError, match="nobody has reviewed"):
        td.load_flywheel(queue[1], queue[3], mlflow.get_tracking_uri(), env / "data/kitti/object")


def test_only_a_queue_is_exported_and_nothing_empty_is_imported(env, capsys):
    assert lq.main(["export", *_queue("dataset_gt"), "--out", str(env / "out")]) == 1
    assert "wait for a reviewer" in capsys.readouterr().err and not (env / "out").exists()
    queue = _queue()
    assert _import(env, queue, _tasks(env, queue)) == 1  # no field annotations
    assert _import(env, queue, [t | {"annotations": []} for t in _tasks(env, queue)]) == 1
    assert "no frame has been reviewed" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["{}", "[1]", '[{"data": {}}]', "not json", '{"a": 1}'])
def test_file_of_another_kind_is_refused_without_a_traceback(env, capsys, content):
    queue = _queue()
    (env / "export.json").write_text(content)
    assert lq.main(["import", *queue, "--file", str(env / "export.json")]) == 1
    assert "error: " in capsys.readouterr().err  # after the progress bar of MLflow


def test_unknown_run_is_refused_without_a_traceback(env, capsys):
    assert lq.main(["export", "--run", "0" * 32, "--sha256", "0" * 64, "--out", str(env / "out")]) == 1
    assert "error: " in capsys.readouterr().err  # after the progress bar of MLflow
