"""scripts/measure_latency.py: what is measured and what the run records (no real data, no GPU)."""

import hashlib

import mlflow
import pytest

from scripts import measure_latency as ml
from scripts import smoke_train_detection as smoke
from scripts import train_detection as td


@pytest.fixture
def training(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    smoke.make_fixture(tmp_path / "kitti", n_train=6, n_val=3)
    _, val_hash, _ = td.split_hashes(tmp_path / "kitti", ml.PROFILE)
    (tmp_path / "best.pt").write_bytes(b"weights")
    for name in ("apcl/track-a/kitti-detection", ml.EXPERIMENT):
        mlflow.create_experiment(name, artifact_location=(tmp_path / name).as_uri())
    training_exp = mlflow.get_experiment_by_name("apcl/track-a/kitti-detection").experiment_id
    with mlflow.start_run(experiment_id=training_exp, tags={"source": "real"}) as run:
        mlflow.log_params({"model": "yolo11n", "seed": "43", "dataset_id": "kitti", "val_split_hash": val_hash,
                           "train_imgsz": "640", "model_config_hash": "c"})
        mlflow.log_artifact(str(tmp_path / "best.pt"))
    monkeypatch.setattr(ml, "describe_hardware", lambda cuda: "gpu")
    return run.info.run_id


def test_run_is_linked_to_the_training_and_uses_its_weights(tmp_path, training, monkeypatch):
    seen = {}

    def fake(weights, images, imgsz):
        seen.update(weights=weights.read_bytes(), images=images, imgsz=imgsz)
        return {"p99_ms": 12.0}

    monkeypatch.setattr(ml, "log_latency", fake)
    run_id, stats = ml.measure(training, tmp_path / "kitti")
    assert stats == {"p99_ms": 12.0} and seen["weights"] == b"weights" and seen["imgsz"] == 640
    val = (tmp_path / "kitti" / "ImageSets" / "val.txt").read_text().split()
    assert [p.stem for p in seen["images"]] == val and all(p.is_file() for p in seen["images"])
    run = mlflow.get_run(run_id)
    assert run.data.tags["evaluated_run"] == training and run.data.tags["split"] == "val"
    assert run.data.params["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert run.data.params["seed"] == "43" and run.data.params["model_config_hash"] == "c"


def test_without_a_gpu_no_run_is_created(tmp_path, training, monkeypatch, capsys):
    monkeypatch.setattr(ml.torch.cuda, "is_available", lambda: False)
    assert ml.main(["--run", training, "--kitti-root", str(tmp_path / "kitti")]) == 2
    assert "GPU" in capsys.readouterr().err
    assert mlflow.search_runs(experiment_names=[ml.EXPERIMENT], output_format="list") == []
