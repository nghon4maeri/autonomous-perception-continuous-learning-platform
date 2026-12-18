"""scripts/eval_tracking.py --smoke end-to-end (CPU, synthetic fixture, sqlite MLflow)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("boxmot")
pytest.importorskip("trackeval")
mlflow = pytest.importorskip("mlflow")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_tracking.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_tracking_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.integration
def test_smoke_logs_one_run_per_tracker(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)  # main() also sets it; this restores it after
    rc = _load().main(["--smoke", "--out-dir", str(tmp_path / "out"), "--mlflow-uri", uri])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("SMOKE ONLY") >= 2

    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name("apcl/track-a/smoke-tracking")
    assert exp is not None
    runs = mlflow.search_runs([exp.experiment_id], output_format="list")
    assert sorted(r.data.tags["tracker"] for r in runs) == ["bytetrack", "ocsort"]
    sha = {r.data.params["detections_sha256"] for r in runs}
    assert len(sha) == 1  # SAME detections fed both trackers
    for r in runs:
        p, t = r.data.params, r.data.tags
        assert {"split_hash", "seed", "hardware", "dataset_id", "profile", "model_config_hash",
                "detector_id", "detector_mlflow_run_id", "eval_protocol"} <= set(p)
        assert p["detector_mlflow_run_id"] == "fixture"
        assert "classes car+pedestrian, split val" in p["eval_protocol"]
        assert t["source"] == "fixture" and t["track"] == "A" and t["split"] == "val"
        assert "car_HOTA" in r.data.metrics and "pedestrian_IDF1" in r.data.metrics
        arts = {a.path for a in mlflow.MlflowClient().list_artifacts(r.info.run_id)}
        name = t["tracker"]
        assert {f"metrics_{name}.json", f"{name}.json"} <= arts
    assert mlflow.get_experiment_by_name("apcl/track-a/kitti-tracking") is None


def test_real_mode_requires_root(capsys):
    assert _load().main([]) == 2


def test_real_mode_requires_detector_run_id(tmp_path, capsys):
    """Task 3.0b: a real tracking run must point at the MLflow run that trained the detector."""
    assert _load().main(["--root", str(tmp_path)]) == 2
    assert "--detector-run-id" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["best", "9eac3889", "Z" * 32])
def test_detector_run_id_must_be_an_mlflow_run_id(tmp_path, capsys, bad):
    assert _load().main(["--root", str(tmp_path), "--detector-run-id", bad]) == 2
    assert "--detector-run-id" in capsys.readouterr().err


def test_default_tracker_configs_are_the_shipped_yamls():
    mod = _load()
    assert mod.DEFAULT_TRACKER_CONFIGS["bytetrack"].name == "bytetrack_kitti.yaml"
    assert mod.DEFAULT_TRACKER_CONFIGS["ocsort"].name == "ocsort_kitti.yaml"
    assert all(p.is_file() for p in mod.DEFAULT_TRACKER_CONFIGS.values())


def test_resolve_tracker_config_default_override_and_none(tmp_path):
    mod = _load()
    assert mod.resolve_tracker_config("bytetrack", None) == mod.DEFAULT_TRACKER_CONFIGS["bytetrack"]
    custom = tmp_path / "c.yaml"
    custom.write_text("track_thresh: 0.3\n")
    assert mod.resolve_tracker_config("bytetrack", [f"bytetrack={custom}"]) == custom
    # other trackers keep their default when only one is overridden
    assert mod.resolve_tracker_config("ocsort", [f"bytetrack={custom}"]) == mod.DEFAULT_TRACKER_CONFIGS["ocsort"]
    with pytest.raises(ValueError):
        mod.resolve_tracker_config("bytetrack", ["no-equals-sign"])


@pytest.mark.integration
def test_eval_tracking_passes_config_to_tracker(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    mod = _load()
    seen = {}
    real = mod.run_tracker_on_split

    def spy(name, adapter, cache, root, config_path=None, **kw):
        seen[name] = config_path
        return real(name, adapter, cache, root, config_path=config_path, **kw)

    monkeypatch.setattr(mod, "run_tracker_on_split", spy)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert mod.main(["--smoke", "--out-dir", str(tmp_path / "out"), "--mlflow-uri", uri]) == 0
    assert seen["bytetrack"] == mod.DEFAULT_TRACKER_CONFIGS["bytetrack"]
    assert seen["ocsort"] == mod.DEFAULT_TRACKER_CONFIGS["ocsort"]
