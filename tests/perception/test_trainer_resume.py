"""A training that loses its machine goes on from the last safe epoch, with the real Ultralytics on a few drawn pictures."""

import shutil

import cv2
import mlflow
import numpy as np
import pytest
import yaml
from mlflow.tracking import MlflowClient

from src.common import checkpoints as cp
from src.perception.detection import trainer as trainer_mod
from src.perception.detection.trainer import YOLOTrainer

pytest.importorskip("ultralytics")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv(cp.ENV, str(tmp_path / "keep"))
    monkeypatch.setattr(trainer_mod.torch.cuda, "is_available", lambda: False)
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (tmp_path / "data" / kind / split).mkdir(parents=True)
        for i in range(4):
            picture = rng.integers(0, 80, (64, 64, 3), np.uint8)
            picture[20:44, 20:44] = 255
            cv2.imwrite(str(tmp_path / f"data/images/{split}/{i}.png"), picture)
            (tmp_path / f"data/labels/{split}/{i}.txt").write_text("0 0.5 0.5 0.375 0.375\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(tmp_path / "data"), "train": "images/train", "val": "images/val", "names": {0: "Car"}}))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump({"model": "yolo11n", "optimizer": "SGD"}))
    yield tmp_path
    while mlflow.active_run():
        mlflow.end_run()


def _train(tmp_path, seed=42):
    return YOLOTrainer(model_name="yolo11n", profile="local-dev").train(
        dataset_yaml=tmp_path / "data.yaml", experiment_name="apcl/track-a/smoke-resume", run_name="r", split_hash="s",
        config_path=tmp_path / "cfg.yaml", source="fixture", pretrained=False, project_dir=tmp_path / "runs", seed=seed,
        extra_params={"epochs": 4, "imgsz": 64, "batch": 2, "workers": 0, "plots": False})


def test_lost_training_goes_on_with_the_next_epoch(env, monkeypatch):
    save, epochs = cp.Checkpoints.save, []

    def save_and_die(self, epoch, files):
        save(self, epoch, files)
        epochs.append(epoch)
        if epoch == 2:
            raise KeyboardInterrupt  # the machine is gone

    monkeypatch.setattr(cp.Checkpoints, "save", save_and_die)
    with pytest.raises(KeyboardInterrupt):
        _train(env)
    shutil.rmtree(env / "runs")  # nothing but the checkpoint reaches the new machine
    monkeypatch.setattr(cp.Checkpoints, "save", lambda self, epoch, files: epochs.append(epoch))
    result = _train(env)
    assert epochs == [1, 2, 3]  # not again from 1, and not the last one, from which Ultralytics could not go on
    rows = (result.save_dir / "results.csv").read_text().splitlines()
    assert [int(r.split(",")[0]) for r in rows[1:]] == [3, 4]
    run = MlflowClient().get_run(result.run_id)
    assert run.data.tags["resumed_from_epoch"] == "2" and run.data.params["weights"] == "yolo11n.yaml"

    with pytest.raises(ValueError, match="other settings"):
        _train(env, seed=43)


def test_full_disk_does_not_cost_the_training(env, monkeypatch):
    def full(self, epoch, files):
        raise OSError("No space left on device")

    monkeypatch.setattr(cp.Checkpoints, "save", full)
    run_id = _train(env).run_id
    run = MlflowClient().get_run(run_id)
    assert run.info.status == "FINISHED" and "resumed_from_epoch" not in run.data.tags
