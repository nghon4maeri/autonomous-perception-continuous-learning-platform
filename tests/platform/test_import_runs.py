"""Copying runs of a local store to the tracking server (SQLite to SQLite)."""

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.platform.tracking.import_runs import import_runs

NAME = "apcl/track-a/kitti-teacher"


@pytest.fixture
def store(tmp_path):
    folder = tmp_path / "kaggle"
    folder.mkdir()
    mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
    exp = mlflow.create_experiment(NAME, artifact_location=(folder / "artifacts" / NAME.replace("/", "__")).as_uri())
    with mlflow.start_run(experiment_id=exp, run_name="teacher", tags={"track": "A", "source": "real"}) as run:
        mlflow.log_params({f"p{i}": i for i in range(150)})
        for step, v in enumerate((0.1, 0.4)):
            mlflow.log_metric("mAP50", v, step=step)
        mlflow.log_text("{}", "sub/teacher.json")
    return folder, run.info.run_id


def _target(tmp_path):
    return f"sqlite:///{tmp_path / 'server.db'}"


def test_copy_has_everything_and_names_its_origin(store, tmp_path):
    folder, old = store
    MlflowClient(_target(tmp_path)).create_experiment(NAME, artifact_location=(tmp_path / "art").as_uri())
    new = import_runs(folder, "kaggle/apcl-teacher", _target(tmp_path))[old]
    source, target = MlflowClient(f"sqlite:///{folder / 'mlflow.db'}"), MlflowClient(_target(tmp_path))
    a, b = source.get_run(old), target.get_run(new)
    assert b.data.params == a.data.params and len(b.data.params) == 150 and b.data.metrics == {"mAP50": 0.4}
    assert [m.value for m in target.get_metric_history(new, "mAP50")] == [0.1, 0.4]
    assert (b.info.status, b.info.start_time, b.info.end_time, b.info.run_name) == (
        "FINISHED", a.info.start_time, a.info.end_time, "teacher")
    assert b.data.tags["source_run_id"] == old and b.data.tags["origin"] == "kaggle/apcl-teacher" and b.data.tags["track"] == "A"
    assert (tmp_path / "art" / new / "artifacts/sub/teacher.json").read_text() == "{}"
    assert import_runs(folder, "kaggle/apcl-teacher", _target(tmp_path)) == {old: new}  # not copied twice
    assert len(target.search_runs([b.info.experiment_id])) == 1


def test_interrupted_copy_is_marked_and_repeated(store, tmp_path, monkeypatch):
    folder, old = store
    MlflowClient(_target(tmp_path)).create_experiment(NAME, artifact_location=(tmp_path / "art").as_uri())
    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(MlflowClient, "log_artifacts", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        import_runs(folder, "kaggle/x", _target(tmp_path))
    new = import_runs(folder, "kaggle/x", _target(tmp_path))[old]
    target = MlflowClient(_target(tmp_path))
    runs = target.search_runs([target.get_run(new).info.experiment_id])
    assert sorted(r.info.status for r in runs) == ["FAILED", "FINISHED"] and target.get_run(new).info.status == "FINISHED"


def test_run_that_never_ended_is_left_out(store, tmp_path, caplog):
    folder, old = store
    source = MlflowClient(f"sqlite:///{folder / 'mlflow.db'}")
    killed = source.create_run(source.get_experiment_by_name(NAME).experiment_id).info.run_id
    MlflowClient(_target(tmp_path)).create_experiment(NAME, artifact_location=(tmp_path / "art").as_uri())
    assert set(import_runs(folder, "kaggle/x", _target(tmp_path))) == {old} and killed in caplog.text


def test_missing_store_or_foreign_experiment_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        import_runs(tmp_path, "kaggle/x", _target(tmp_path))
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    with mlflow.start_run(experiment_id=mlflow.create_experiment("other", artifact_location=(tmp_path / "a").as_uri())):
        pass
    with pytest.raises(ValueError, match="apcl/"):
        import_runs(tmp_path, "kaggle/x", _target(tmp_path))
