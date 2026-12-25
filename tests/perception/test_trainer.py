"""YOLOTrainer contract (task 1.2) — fake ultralytics, local MLflow file store, no GPU/network.

Covers the PROGRESS finding F4 and the mlflow-tracking rules:
- hyperparameters from the config file reach model.train() (only architecture differs between variants)
- the 6 required params + git_commit + eval_protocol are logged before training starts
- missing metrics are omitted, never fabricated as 0.0
- eval_results.json (per-class AP) and weights are logged as artifacts
- the hardware string reflects the device actually used (CPU when CUDA is unavailable)
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import mlflow
import pytest
import yaml
from mlflow.tracking import MlflowClient

from src.common.val_stats import ARTIFACT as VAL_STATS_ARTIFACT
from src.common.val_stats import ValStats
from src.perception.detection import trainer as trainer_mod
from src.perception.detection.trainer import YOLOTrainer
from tests.common.test_val_stats import _validator

RECIPE = {
    "lr0": 0.02, "lrf": 0.01, "momentum": 0.9, "weight_decay": 0.0005, "optimizer": "SGD",
    "mosaic": 1.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0,
}


class _FakeBox:
    ap50 = [0.6, 0.3, 0.2]
    ap = [0.4, 0.2, 0.1]
    ap_class_index = [0, 1, 2]


class _FakeResults:
    def __init__(self, save_dir: Path, results_dict: dict):
        self.save_dir = save_dir
        self.results_dict = results_dict
        self.names = {0: "Car", 1: "Pedestrian", 2: "Cyclist"}
        self.box = _FakeBox()


class _FakeYOLO:
    instances: list[_FakeYOLO] = []
    results_dict = {"metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.3}

    def __init__(self, weights):
        self.weights = str(weights)
        self.train_kwargs: dict | None = None
        self.active_params_at_train: dict | None = None
        _FakeYOLO.instances.append(self)

    def add_callback(self, event, callback):
        self.callbacks = {event: callback}

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        run = mlflow.active_run()
        self.active_params_at_train = dict(MlflowClient().get_run(run.info.run_id).data.params)
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"fake-weights")
        self.callbacks["on_val_batch_end"](_validator())
        return _FakeResults(save_dir, dict(self.results_dict))


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = types.ModuleType("ultralytics")
    fake.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    _FakeYOLO.instances.clear()
    _FakeYOLO.results_dict = {"metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.3}
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(trainer_mod.torch.cuda, "is_available", lambda: False)
    cfg = tmp_path / "yolo_kitti.yaml"
    cfg.write_text(yaml.safe_dump({"model": "yolov8n", **RECIPE}))
    (tmp_path / "dataset.yaml").write_text("path: x\ntrain: images/train\nval: images/val\nnames: {0: Car}\n")
    yield tmp_path, cfg
    while mlflow.active_run():
        mlflow.end_run()


def _train(tmp_path, cfg, **kw):
    t = YOLOTrainer(model_name=kw.pop("model_name", "yolov8n"), profile="local-dev")
    return t.train(
        dataset_yaml=tmp_path / "dataset.yaml",
        experiment_name=kw.pop("experiment_name", "apcl/track-a/kitti-detection"),
        run_name="r",
        split_hash="abc123",
        val_split_hash=kw.pop("val_split_hash", "abc123"),
        config_path=cfg,
        project_dir=tmp_path / "runs",
        **kw,
    )


def _run(result):
    return MlflowClient().get_run(result.run_id)


def test_config_hyperparameters_reach_model_train(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg)
    kwargs = _FakeYOLO.instances[-1].train_kwargs
    for k, v in RECIPE.items():
        assert kwargs[k] == v, k
    assert "model" not in kwargs  # architecture is chosen by weights, not passed as a train kwarg


def test_per_image_validation_results_are_logged(env):
    """The promotion gate cannot judge a run without them."""
    tmp_path, cfg = env
    run = _run(_train(tmp_path, cfg))
    path = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path=VAL_STATS_ARTIFACT)
    assert ValStats.load(Path(path)).images.tolist() == ["000003", "000007"]


@pytest.mark.parametrize("error", [None, RuntimeError("CUDA out of memory")])
def test_latency_of_the_best_weights_is_measured_and_cannot_lose_the_training(env, monkeypatch, error):
    tmp_path, cfg = env
    calls = []

    def fake(weights, images, imgsz):
        calls.append((weights.name, images, imgsz, mlflow.active_run().info.run_id))
        if error:
            raise error

    monkeypatch.setattr(trainer_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer_mod.torch.cuda, "get_device_name", lambda _i: "gpu")
    monkeypatch.setattr(trainer_mod, "log_latency", fake)
    images = [tmp_path / "a.png"]
    run = _run(_train(tmp_path, cfg, latency_images=images))
    assert run.info.status == "FINISHED"
    assert calls == [("best.pt", images, int(run.data.params["train_imgsz"]), run.info.run_id)]


def test_config_model_mismatch_rejected(env):
    tmp_path, cfg = env
    with pytest.raises(ValueError, match="yolo11n"):
        _train(tmp_path, cfg, model_name="yolo11n")


def test_unknown_config_key_rejected(env):
    tmp_path, cfg = env
    cfg.write_text(yaml.safe_dump({"model": "yolov8n", "lr00": 0.1}))
    with pytest.raises(ValueError, match="lr00"):
        _train(tmp_path, cfg)


def test_config_without_model_key_uses_model_name(env):
    tmp_path, cfg = env
    cfg.write_text(yaml.safe_dump(RECIPE))
    _train(tmp_path, cfg, model_name="yolo11n")
    assert _FakeYOLO.instances[-1].weights == "yolo11n.pt"


def test_scratch_weights_option(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg, pretrained=False)
    assert _FakeYOLO.instances[-1].weights == "yolov8n.yaml"


def test_required_params_logged_before_training(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg)
    params = _FakeYOLO.instances[-1].active_params_at_train
    for p in ("split_hash", "seed", "hardware", "dataset_id", "profile", "model_config_hash",
              "git_commit", "eval_protocol", "model", "weights"):
        assert p in params, p
    assert params["split_hash"] == "abc123"
    assert params["dataset_id"] == "kitti"
    assert params["profile"] == "local-dev"


def test_hardware_reflects_cpu_fallback(env):
    tmp_path, cfg = env
    res = _train(tmp_path, cfg)
    hw = _run(res).data.params["hardware"]
    assert "cpu" in hw.lower()
    assert "RTX" not in hw  # a CPU run must not be described as a GPU run
    assert res.cuda_used is False


def test_tags_on_main_experiment(env):
    tmp_path, cfg = env
    tags = _run(_train(tmp_path, cfg)).data.tags
    assert tags["track"] == "A" and tags["dataset"] == "kitti"
    assert tags["split"] == "train" and tags["source"] == "real"


def test_missing_metrics_are_omitted_not_zero(env):
    tmp_path, cfg = env
    _FakeYOLO.results_dict = {"metrics/mAP50(B)": 0.5}
    res = _train(tmp_path, cfg)
    assert res.metrics == {"mAP50": 0.5}
    logged = _run(res).data.metrics
    assert logged["mAP50"] == 0.5
    assert "precision" not in logged and "mAP50_95" not in logged


def test_eval_results_json_artifact_per_class(env, tmp_path):
    root, cfg = env
    res = _train(root, cfg)
    client = MlflowClient()
    names = {a.path for a in client.list_artifacts(res.run_id)}
    assert "eval_results.json" in names
    assert any(n.endswith("best.pt") or n == "weights" for n in names)
    assert cfg.name in names
    local = client.download_artifacts(res.run_id, "eval_results.json", str(tmp_path / "dl"))
    data = json.loads(Path(local).read_text())
    assert data["split"] == "val"
    assert data["split_hash"] == "abc123"
    assert data["protocol"]
    assert data["per_class"]["Car"]["ap50"] == pytest.approx(0.6)
    assert data["per_class"]["Cyclist"]["ap50_95"] == pytest.approx(0.1)


def test_seed_and_deterministic_passed(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg, seed=7)
    kwargs = _FakeYOLO.instances[-1].train_kwargs
    assert kwargs["seed"] == 7
    assert kwargs["deterministic"] is True


def test_smoke_runs_need_smoke_experiment_and_fixture_source(env):
    tmp_path, cfg = env
    with pytest.raises(ValueError, match="smoke"):
        _train(tmp_path, cfg, source="fixture")  # fixture data into the main experiment → refused
    res = _train(tmp_path, cfg, source="fixture", experiment_name="apcl/track-a/smoke-detection")
    assert _run(res).data.tags["source"] == "fixture"


def test_epochs_override(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg, extra_params={"epochs": 1, "imgsz": 64})
    kwargs = _FakeYOLO.instances[-1].train_kwargs
    assert kwargs["epochs"] == 1 and kwargs["imgsz"] == 64


def test_weights_override_loads_exact_file_and_logs_sha256(env):
    import hashlib

    tmp_path, cfg = env
    w = tmp_path / "custom" / "yolov8n.pt"
    w.parent.mkdir()
    w.write_bytes(b"pretend-weights")
    result = _train(tmp_path, cfg, weights=w)
    assert _FakeYOLO.instances[-1].weights == str(w)
    params = _run(result).data.params
    assert params["weights_sha256"] == hashlib.sha256(b"pretend-weights").hexdigest()


def test_weights_override_missing_file_fails_before_run(env):
    tmp_path, cfg = env
    with pytest.raises(FileNotFoundError):
        _train(tmp_path, cfg, weights=tmp_path / "nope.pt")
    assert not _FakeYOLO.instances
