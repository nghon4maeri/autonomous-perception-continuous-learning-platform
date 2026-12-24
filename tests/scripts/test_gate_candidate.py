"""scripts/gate_candidate.py on a local MLflow store with synthetic per-image results."""

import json

import mlflow
import pytest

from scripts import gate_candidate as gc
from src.common.val_stats import ARTIFACT
from src.platform.training import gate
from tests.platform.test_gate import DRIVES, _model


@pytest.fixture
def env(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    for name in (gc.EXPERIMENT, gc.EVAL_EXPERIMENT, "apcl/track-a/kitti-trainjob"):
        mlflow.create_experiment(name, artifact_location=(tmp_path / "art" / name.replace("/", "_")).as_uri())
    monkeypatch.setattr(gc, "load_object_drive_map", lambda *a: DRIVES)
    interval = gate.gain_interval
    monkeypatch.setattr(gate, "gain_interval", lambda pairs, drives: interval(pairs, drives, samples=50))
    return tmp_path


def _log(tmp_path, scored, experiment="apcl/track-a/kitti-trainjob", stats=True, map50=None, **tags):
    exp = mlflow.get_experiment_by_name(experiment)
    with mlflow.start_run(experiment_id=exp.experiment_id, tags={"source": "real"} | tags) as run:
        mlflow.log_params({**scored.params, "profile": "local-gpu"})
        mlflow.log_metric("mAP50", scored.map50 if map50 is None else map50)
        if stats:
            scored.stats.save(tmp_path / ARTIFACT)
            mlflow.log_artifact(str(tmp_path / ARTIFACT))
    return run.info.run_id


def _runs(tmp_path, base=0.5, cand=0.8):
    return ([_log(tmp_path, _model(base, s)) for s in (42, 43)],
            [_log(tmp_path, _model(cand, s, flywheel=True), label_source="human") for s in (43, 42)])


def test_better_model_is_still_rejected_without_latency_and_carla(env):
    result = gc.decide(*_runs(env), env)
    assert result["decision"] == "rejected"
    assert result["reasons"] == ["latency not measured", "CARLA scenario: not_run"]
    run = mlflow.get_run(result["run_id"])
    assert run.data.tags["decision"] == "rejected" and run.data.tags["split"] == "val"
    assert "promotion" not in run.data.tags
    assert run.data.metrics["gain_pp_ci_low"] > 0 and run.data.params["seeds"] == "42,43"
    saved = json.loads(mlflow.artifacts.load_text(f"{run.info.artifact_uri}/gate.json"))
    assert saved["reasons"] == result["reasons"] and [p["seed"] for p in saved["pairs"]] == ["42", "43"]


def test_equal_model_is_rejected_for_quality(env):
    reasons = gc.decide(*_runs(env, 0.5, 0.5), env)["reasons"]
    assert any("needs +0.5 pp" in r for r in reasons) and any("includes no gain" in r for r in reasons)


TRAIN = {"train_conf": "0.001", "train_iou": "0.7", "train_max_det": "50", "train_imgsz": "640"}
VAL = {"val_conf": "0.001", "val_iou": "0.7", "val_max_det": "50", "val_imgsz": "640", "split_hash": "x"}


def test_older_run_uses_its_latest_evaluation_that_fits(env):
    model = _model(0.5, 42, **TRAIN)
    old = _log(env, model, stats=False, map50=0.1)
    with pytest.raises(ValueError, match="eval_detection.py --run"):
        gc.load_scored(old)
    _log(env, _model(0.8, 42, **VAL), gc.EVAL_EXPERIMENT, evaluated_run=old)  # older
    good = _log(env, _model(0.5, 42, **VAL), gc.EVAL_EXPERIMENT, evaluated_run=old)
    _log(env, _model(0.9, 42, **VAL), gc.EVAL_EXPERIMENT, evaluated_run=old, archived="true")
    _log(env, _model(0.9, 42, **VAL), gc.EVAL_EXPERIMENT, evaluated_run="another run")
    _log(env, _model(0.9, 42, **(VAL | {"val_max_det": "300"})), gc.EVAL_EXPERIMENT, evaluated_run=old)
    _log(env, _model(0.9, 42, **(VAL | {"split_hash": "other"})), gc.EVAL_EXPERIMENT, evaluated_run=old)
    got = gc.load_scored(old)
    assert got.map50 == mlflow.get_run(good).data.metrics["mAP50"] and got.run_id == old
    assert got.scored_by == good


@pytest.mark.parametrize("tags", [{"source": "fixture"}, {"archived": "true"}])
def test_smoke_and_archived_runs_are_not_judged(env, tags):
    with pytest.raises(ValueError, match="cannot be judged"):
        gc.load_scored(_log(env, _model(0.5, 42), **tags))


def test_unfinished_run_is_not_judged(env):
    run_id = _log(env, _model(0.5, 42))
    mlflow.MlflowClient().set_terminated(run_id, "FAILED")
    with pytest.raises(ValueError, match="FAILED"):
        gc.load_scored(run_id)


@pytest.mark.parametrize("seeds", [([42, 42], [42, 43]), ([42], [42, 43]), ([42, 43], [42, 44])])
def test_runs_must_pair_up_by_seed(seeds):
    base, cand = ([_model(0.5, s) for s in side] for side in seeds)
    with pytest.raises(ValueError, match="seed"):
        gc.pair_by_seed(base, cand)
