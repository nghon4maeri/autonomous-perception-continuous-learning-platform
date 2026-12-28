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
    for name in (gc.EXPERIMENT, gc.EVAL_EXPERIMENT, gc.LATENCY_EXPERIMENT, gc.CARLA_EXPERIMENT, "apcl/track-a/kitti-trainjob"):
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
    assert result["reasons"] == [
        "seed 42: latency not measured", "seed 43: latency not measured", "CARLA scenario: not_run"]
    run = mlflow.get_run(result["run_id"])
    assert run.data.tags["decision"] == "rejected" and run.data.tags["split"] == "val"
    assert "promotion" not in run.data.tags
    assert run.data.metrics["gain_pp_ci_low"] > 0 and run.data.params["seeds"] == "42,43"
    saved = json.loads(mlflow.artifacts.load_text(f"{run.info.artifact_uri}/gate.json"))
    assert saved["reasons"] == result["reasons"] and [p["seed"] for p in saved["pairs"]] == ["42", "43"]
    assert saved["persons"]["seeds"]["43"]["found_before"] == run.data.metrics["persons_found_before_seed43"]


def _scenarios(run_id, failed, **changes):
    exp = mlflow.get_experiment_by_name(gc.CARLA_EXPERIMENT)
    tags = {"source": "carla", "evaluated_run": run_id} | changes.pop("tags", {})
    with mlflow.start_run(experiment_id=exp.experiment_id, tags=tags) as run:
        mlflow.log_params({
            "rules": gc.RULES, "scenarios": ",".join(gc.SCENARIOS), "profile": gc.RECORDING, "split_hash": "r",
            "model_config_hash": gc.hash_config_file(gc.REPO_ROOT / gc.RIG)} | changes)
        mlflow.log_metric("scenarios_failed", failed)
    return run.info.run_id


def test_every_seed_must_pass_the_scenarios(env):
    baseline, candidate = _runs(env)
    for c in candidate:
        _latency(12.0, tags={"evaluated_run": c})
    judged = _scenarios(candidate[1], 0)
    assert gc.decide(baseline, candidate, env)["reasons"] == ["CARLA scenario: not_run"]
    _scenarios(candidate[0], 1)
    result = gc.decide(baseline, candidate, env)
    assert result["reasons"] == ["CARLA scenario: failed"] and result["decision"] == "rejected"
    assert result["carla"]["seeds"]["42"] == {"run": judged, "passed": True, "recordings": "r"}
    _scenarios(candidate[0], 0, rules="older rules")  # these do not count
    _scenarios(candidate[0], 0, profile="another recording")
    _scenarios(candidate[0], 0, model_config_hash="another vehicle")
    _scenarios(candidate[0], 0, scenarios="clear_highway")
    _scenarios(candidate[0], 0, tags={"archived": "true"})
    assert gc.decide(baseline, candidate, env)["carla"]["result"] == "failed"
    _scenarios(candidate[0], 0, split_hash="other pictures")
    assert gc.decide(baseline, candidate, env)["reasons"] == [
        "CARLA scenario: not_run on the same recordings for every seed"]
    _scenarios(candidate[0], 0)
    result = gc.decide(baseline, candidate, env)
    assert result["reasons"] == [] and result["decision"] == "eligible"


def _latency(p99, experiment=gc.LATENCY_EXPERIMENT, tags=None, **params):
    """``_model`` gives every training run the value "x" for val_split_hash and train_imgsz."""
    exp = mlflow.get_experiment_by_name(experiment)
    usable = {"latency_protocol": gc.LATENCY_PROTOCOL, "latency_gpu": gc.LATENCY_GPU, "latency_imgsz": "x", "split_hash": "x"}
    with mlflow.start_run(experiment_id=exp.experiment_id, tags={"source": "real"} | (tags or {})) as run:
        mlflow.log_params(usable | params)
        mlflow.log_metric("latency_p99_ms", p99)
    return run.info.run_id


def test_measured_latency_is_judged_per_seed(env):
    baseline, candidate = _runs(env)  # candidates: seed 43, seed 42
    fast = _latency(12.0, tags={"evaluated_run": candidate[1]})
    _latency(20.5, tags={"evaluated_run": candidate[0]})
    result = gc.decide(baseline, candidate, env)
    assert result["reasons"] == [
        "seed 43: p99 latency 20.50 ms is not within the budget of 20.0 ms", "CARLA scenario: not_run"]
    assert result["latency"]["seeds"]["42"] == {"run": fast, "p99_ms": 12.0}
    metrics = mlflow.get_run(result["run_id"]).data.metrics
    assert (metrics["latency_p99_ms_seed42"], metrics["latency_p99_ms_seed43"]) == (12.0, 20.5)


def test_newest_usable_latency_counts(env):
    training = _latency(  # measured at the end of the training
        11.0, "apcl/track-a/kitti-trainjob", split_hash="train split", val_split_hash="x", train_imgsz="x")
    assert gc.latency_of(training) == (training, 11.0)
    link = {"evaluated_run": training}
    _latency(60.0, tags=link)
    newest = _latency(12.0, tags=link)
    _latency(1.0, tags=link | {"archived": "true"})
    _latency(1.0, tags=link, latency_protocol="forward pass only")
    _latency(1.0, tags=link, latency_gpu="A100")
    _latency(1.0, tags=link, latency_imgsz="320")
    _latency(1.0, tags=link, split_hash="other images")
    _latency(1.0, tags=link | {"source": "fixture"})
    _latency(1.0, tags={"evaluated_run": "another run"})
    failed = _latency(1.0, tags=link)
    mlflow.MlflowClient().set_terminated(failed, "FAILED")
    assert gc.latency_of(training) == (newest, 12.0)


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
