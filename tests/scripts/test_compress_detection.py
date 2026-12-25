"""scripts/compress_detection.py: what the MLflow run records (no real data, no model)."""

import hashlib

import mlflow
import pytest

from scripts import compress_detection as cd
from scripts import smoke_train_detection as smoke
from scripts import train_detection as td


@pytest.fixture
def training(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    smoke.make_fixture(tmp_path / "kitti", n_train=6, n_val=3)
    _, val_hash, _ = td.split_hashes(tmp_path / "kitti", cd.PROFILE)
    (tmp_path / "best.pt").write_bytes(b"weights")
    for name in ("apcl/track-a/kitti-detection", cd.EXPERIMENT):
        mlflow.create_experiment(name, artifact_location=(tmp_path / name).as_uri())
    exp = mlflow.get_experiment_by_name("apcl/track-a/kitti-detection").experiment_id

    def make(split=val_hash):
        with mlflow.start_run(experiment_id=exp, tags={"source": "real"}) as run:
            mlflow.log_params({"model": "yolo11n", "seed": "43", "dataset_id": "kitti", "val_split_hash": split,
                               "model_config_hash": "c"})
            mlflow.log_artifact(str(tmp_path / "best.pt"))
        return run.info.run_id

    return make


def _main(tmp_path, run_id):
    return cd.main(["--run", run_id, "--kitti-root", str(tmp_path / "kitti"), "--yolo-out", str(tmp_path / "yolo")])


def test_run_keeps_numbers_files_and_the_link_to_the_training(tmp_path, training, monkeypatch):
    def fake(weights, kitti_root, labels, work):
        assert weights.read_bytes() == b"weights" and len(list(labels.glob("*.txt"))) == 3
        (work / "int8_224x640.onnx").write_bytes(b"small")
        return {"cpu_int8_224x640": {"size_mb": 3.0, "mAP50": 0.5, "mAP50_95": 0.3, "p50_ms": 9.0, "p99_ms": 12.0}}

    monkeypatch.setattr(cd, "compare", fake)
    source = training()
    assert _main(tmp_path, source) == 0
    (run,) = mlflow.search_runs(experiment_names=[cd.EXPERIMENT], output_format="list")
    assert run.data.tags["evaluated_run"] == source and run.data.tags["split"] == "val"
    assert run.data.metrics["cpu_int8_224x640/mAP50"] == 0.5
    assert not any(k.startswith("latency_") for k in run.data.metrics)  # the promotion gate looks for these
    assert run.data.params["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    files = {a.path for a in mlflow.artifacts.list_artifacts(run_id=run.info.run_id)}
    assert files == {"compression.json", "int8_224x640.onnx"}


def test_model_of_another_split_is_refused(tmp_path, training, capsys):
    assert _main(tmp_path, training(split="other")) == 2
    assert "val split" in capsys.readouterr().err
    assert mlflow.search_runs(experiment_names=[cd.EXPERIMENT], output_format="list") == []


def test_calibration_uses_training_pictures_only(tmp_path, training):
    pictures = cd.calibration_images(tmp_path / "kitti")
    train = (tmp_path / "kitti" / "ImageSets" / "train.txt").read_text().split()
    assert [p.stem for p in pictures] == train and all(p.is_file() for p in pictures)
