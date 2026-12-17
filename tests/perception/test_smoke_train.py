"""CPU smoke path for task 1.2: scripts/smoke_train_detection.py (needs real ultralytics)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

pytestmark = pytest.mark.integration

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_train_detection.py"


def test_smoke_script_main_runs_both_variants(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    spec = importlib.util.spec_from_file_location("smoke_train_detection", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "smoke_train_detection", mod)
    spec.loader.exec_module(mod)

    from ultralytics.utils import SETTINGS

    sfile = Path(SETTINGS.file)
    before = (sfile.read_bytes(), sfile.stat().st_mtime_ns) if sfile.exists() else None

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert mod.main(["--mlflow-uri", uri]) == 0

    after = (sfile.read_bytes(), sfile.stat().st_mtime_ns) if sfile.exists() else None
    assert before == after, "Ultralytics settings file must not be modified by training"

    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(mod.SMOKE_EXPERIMENT)
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 2
    for r in runs:
        assert r.data.tags["source"] == "fixture"
        assert r.data.params["weights"].endswith(".yaml")
