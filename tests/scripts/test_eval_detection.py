"""scripts/eval_detection.py: the evaluation must use the settings of the training run (no real data, no GPU)."""

import json
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest

from scripts import eval_detection as ed
from scripts import smoke_train_detection as smoke
from scripts import train_detection as td
from src.perception.detection.trainer import describe_hardware

PARAMS = {
    "model": "yolo11n", "seed": "42", "dataset_id": "kitti", "split_hash": "trainhash0000000",
    "train_conf": "0.001", "train_iou": "0.7", "train_max_det": "50", "train_imgsz": "640", "train_batch": "16",
}
SETTINGS = {"conf": 0.001, "iou": 0.7, "max_det": 50, "imgsz": 640, "batch": 32}


def test_settings_come_from_the_training_run():
    assert ed.val_settings(PARAMS) == SETTINGS


def test_unknown_settings_are_refused():
    with pytest.raises(ed.UsageError, match="train_max_det"):
        ed.val_settings({k: v for k, v in PARAMS.items() if k != "train_max_det"})


@pytest.mark.parametrize("tags, params", [
    ({"source": "fixture"}, {}),
    ({"source": "real"}, {"dataset_id": "carla"}),
    ({"source": "real"}, {"val_split_hash": "other"}),
])
def test_run_of_other_data_is_refused(tags, params):
    data = SimpleNamespace(tags=tags, params=PARAMS | {"val_split_hash": "v"} | params)
    with pytest.raises(ed.UsageError):
        ed.check_source(SimpleNamespace(info=SimpleNamespace(run_id="r"), data=data), "v")


def test_evaluation_run_records_what_was_used(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    monkeypatch.setattr(ed.torch.cuda, "is_available", lambda: False)
    kitti, out = tmp_path / "kitti", tmp_path / "yolo"
    smoke.make_fixture(kitti, n_train=6, n_val=3)
    _, val_hash, _ = td.split_hashes(kitti, ed.PROFILE)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    exp = mlflow.create_experiment("apcl/track-a/kitti-detection", artifact_location=(tmp_path / "art").as_uri())
    (tmp_path / "best.pt").write_bytes(b"weights")
    (tmp_path / "my_tuning.yaml").write_text("max_det: 50\n")
    with mlflow.start_run(experiment_id=exp, tags={"source": "real"}) as src:
        mlflow.log_params(PARAMS | {"val_split_hash": val_hash})
        mlflow.log_artifact(str(tmp_path / "best.pt"))
        mlflow.log_artifact(str(tmp_path / "my_tuning.yaml"))
    mlflow.create_experiment(ed.EXPERIMENT, artifact_location=(tmp_path / "art2").as_uri())
    seen = {}

    def fake_validate(weights, dataset_yaml, settings, recorder):
        seen.update(settings, weights=weights.read_bytes(), yaml=dataset_yaml)
        box = SimpleNamespace(ap_class_index=np.array([0]), ap50=np.array([0.5]), ap=np.array([[0.3]]))
        return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.3}, box=box, names={0: "Car"})

    monkeypatch.setattr(ed, "validate", fake_validate)
    run_id, metrics = ed.evaluate(src.info.run_id, kitti, out)
    assert metrics == {"mAP50": 0.5, "mAP50_95": 0.3}
    assert seen == SETTINGS | {"weights": b"weights", "yaml": out / "dataset.yaml"}
    run = mlflow.get_run(run_id)
    p, t = run.data.params, run.data.tags
    assert p["val_max_det"] == "50" and p["val_batch"] == "32"
    assert p["split_hash"] == val_hash and p["val_labels_sha256"] == td.labels_sha256(out, "val")
    assert "CPU-only" in p["hardware"]
    assert (t["split"], t["source"], t["evaluated_run"]) == ("val", "real", src.info.run_id)
    saved = json.loads(mlflow.artifacts.load_text(f"{run.info.artifact_uri}/eval_results.json"))
    assert saved["train_split_hash"] == PARAMS["split_hash"]  # of the training run, not of today's split


def test_cpu_is_not_described_as_gpu(monkeypatch):
    monkeypatch.setenv("APCL_GPU_NAME", "RTX 4060 8GB VRAM")
    assert "RTX" not in describe_hardware(False)
