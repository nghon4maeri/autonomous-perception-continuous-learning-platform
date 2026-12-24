"""Regression tests for the 1.2 code-review fixes (fake ultralytics, sqlite MLflow, no GPU)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import mlflow
import pytest
import yaml
from mlflow.tracking import MlflowClient

from src.perception.detection import trainer as trainer_mod
from src.perception.detection.trainer import YOLOTrainer


class _Box:
    ap50 = [0.6]
    ap = [0.4]
    ap_class_index = [0]


class _Results:
    names = {0: "Car"}
    box = _Box()
    results_dict = {"metrics/mAP50(B)": 0.5}

    def __init__(self, save_dir=None):
        if save_dir is not None:
            self.save_dir = save_dir


class _Trainer:
    def __init__(self, save_dir):
        self.save_dir = save_dir


class FakeYOLO:
    """Mimics Ultralytics: a relative project lands under a runs_dir, exposed via .trainer.save_dir."""

    runs_dir: Path
    instances: list[FakeYOLO] = []
    write_best = True
    expose_trainer = True

    def __init__(self, weights):
        self.train_kwargs: dict = {}
        self.trainer = None
        FakeYOLO.instances.append(self)

    def add_callback(self, event, callback):
        self.callbacks = {event: callback}

    def train(self, **kw):
        self.train_kwargs = kw
        project = Path(kw["project"])
        base = project if project.is_absolute() else FakeYOLO.runs_dir / project
        save_dir = base / kw["name"]
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        if FakeYOLO.write_best:
            (save_dir / "weights" / "best.pt").write_bytes(b"w")
        if FakeYOLO.expose_trainer:
            self.trainer = _Trainer(save_dir)
            return _Results()  # results without save_dir -> must use trainer.save_dir
        return _Results(save_dir)


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.delitem(sys.modules, "ultralytics.utils", raising=False)
    FakeYOLO.instances.clear()
    FakeYOLO.runs_dir = tmp_path / "ultra_runs"
    FakeYOLO.write_best = True
    FakeYOLO.expose_trainer = True
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(trainer_mod.torch.cuda, "is_available", lambda: False)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"model": "yolov8n", "lr0": 0.01}))
    (tmp_path / "dataset.yaml").write_text("path: x\n")
    monkeypatch.chdir(tmp_path)
    yield tmp_path, cfg
    while mlflow.active_run():
        mlflow.end_run()


def _train(tmp_path, cfg, profile="local-dev", **kw):
    kw.setdefault("val_split_hash", "valhash")
    return YOLOTrainer(model_name="yolov8n", profile=profile).train(
        dataset_yaml=tmp_path / "dataset.yaml",
        experiment_name=kw.pop("experiment_name", "apcl/track-a/kitti-detection"),
        run_name="r",
        split_hash="trainhash",
        config_path=cfg,
        **kw,
    )


# --- 1. save_dir / best.pt -------------------------------------------------------------

def test_relative_project_dir_is_resolved_and_best_pt_logged(env):
    tmp_path, cfg = env
    res = _train(tmp_path, cfg, project_dir="rel/runs")
    assert Path(FakeYOLO.instances[-1].train_kwargs["project"]).is_absolute()
    assert res.best_weights == res.save_dir / "weights" / "best.pt"
    names = {a.path for a in MlflowClient().list_artifacts(res.run_id)}
    assert "best.pt" in names


def test_trainer_save_dir_preferred_over_guess(env):
    tmp_path, cfg = env
    FakeYOLO.expose_trainer = False  # only results.save_dir available
    res = _train(tmp_path, cfg, project_dir=tmp_path / "runs")
    assert res.best_weights.exists()


def test_missing_best_pt_raises(env):
    tmp_path, cfg = env
    FakeYOLO.write_best = False
    with pytest.raises(RuntimeError, match="best.pt"):
        _train(tmp_path, cfg, project_dir=tmp_path / "runs")


# --- 2. Ultralytics settings never persisted -------------------------------------------

def test_mlflow_off_is_in_memory_only(tmp_path):
    utils = pytest.importorskip("ultralytics.utils")
    settings = utils.SETTINGS
    sfile = Path(settings.file)
    before = (sfile.read_bytes(), sfile.stat().st_mtime_ns) if sfile.exists() else None
    prev = dict.get(settings, "mlflow")
    with trainer_mod._ultralytics_mlflow_off():
        assert dict.get(settings, "mlflow") is False
    assert dict.get(settings, "mlflow") == prev
    after = (sfile.read_bytes(), sfile.stat().st_mtime_ns) if sfile.exists() else None
    assert before == after


# --- 3. split hashes --------------------------------------------------------------------

def test_real_run_requires_val_split_hash(env):
    tmp_path, cfg = env
    with pytest.raises(ValueError, match="val_split_hash"):
        _train(tmp_path, cfg, project_dir=tmp_path / "r", val_split_hash=None)


def test_val_and_train_hash_logged(env):
    tmp_path, cfg = env
    res = _train(tmp_path, cfg, project_dir=tmp_path / "r")
    run = MlflowClient().get_run(res.run_id)
    assert run.data.params["split_hash"] == "trainhash"
    assert run.data.params["val_split_hash"] == "valhash"
    local = MlflowClient().download_artifacts(res.run_id, "eval_results.json", str(tmp_path / "dl"))
    data = json.loads(Path(local).read_text())
    assert data["split_hash"] == "valhash" and data["train_split_hash"] == "trainhash"


def test_fixture_run_may_omit_val_split_hash(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg, project_dir=tmp_path / "r", val_split_hash=None,
           source="fixture", experiment_name="apcl/track-a/smoke-x/smoke-detection")


# --- 4. caps ---------------------------------------------------------------------------

def test_batch_workers_cache_capped_on_cpu_local_dev(env):
    tmp_path, cfg = env
    res = _train(tmp_path, cfg, project_dir=tmp_path / "r",
                 extra_params={"batch": 64, "workers": 16, "cache": "ram"})
    kw = FakeYOLO.instances[-1].train_kwargs
    assert kw["batch"] == 2 and kw["workers"] == 2 and kw["cache"] is False  # local-dev: 4//2 on CPU
    p = MlflowClient().get_run(res.run_id).data.params
    assert p["train_batch"] == "2" and p["train_workers"] == "2"


def test_values_below_caps_kept(env):
    tmp_path, cfg = env
    _train(tmp_path, cfg, project_dir=tmp_path / "r", extra_params={"batch": 1, "workers": 0})
    kw = FakeYOLO.instances[-1].train_kwargs
    assert kw["batch"] == 1 and kw["workers"] == 0


def test_config_cannot_exceed_caps_either(env):
    tmp_path, cfg = env
    cfg.write_text(yaml.safe_dump({"model": "yolov8n", "batch": 32, "cache": "disk"}))
    _train(tmp_path, cfg, project_dir=tmp_path / "r")
    kw = FakeYOLO.instances[-1].train_kwargs
    assert kw["batch"] == 2 and kw["cache"] is False


def test_cache_disabled_on_local_dev_even_with_cuda(env, monkeypatch):
    tmp_path, cfg = env
    monkeypatch.setattr(trainer_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer_mod.torch.cuda, "get_device_name", lambda i=0: "FakeGPU")
    _train(tmp_path, cfg, project_dir=tmp_path / "r", extra_params={"cache": "ram", "batch": 99})
    kw = FakeYOLO.instances[-1].train_kwargs
    assert kw["cache"] is False and kw["batch"] == 4


# --- 5. allow-list ----------------------------------------------------------------------

def test_resume_rejected(env):
    tmp_path, cfg = env
    with pytest.raises(ValueError, match="resume"):
        _train(tmp_path, cfg, project_dir=tmp_path / "r", extra_params={"resume": True})


def test_fraction_other_than_one_rejected(env):
    tmp_path, cfg = env
    with pytest.raises(ValueError, match="fraction"):
        _train(tmp_path, cfg, project_dir=tmp_path / "r", extra_params={"fraction": 0.5})
    cfg.write_text(yaml.safe_dump({"model": "yolov8n", "fraction": 0.1}))
    with pytest.raises(ValueError, match="fraction"):
        _train(tmp_path, cfg, project_dir=tmp_path / "r")


def test_commit_of_the_image_wins_over_the_checkout(monkeypatch):
    monkeypatch.setenv("APCL_GIT_COMMIT", "abc-dirty")
    assert trainer_mod._git_commit() == "abc-dirty"
    monkeypatch.delenv("APCL_GIT_COMMIT")
    assert len(trainer_mod._git_commit()) == 40
