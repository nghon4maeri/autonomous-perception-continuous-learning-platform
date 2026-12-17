"""The smoke-train script must never default its MLflow store to the repo (Task 1.7)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_train_detection.py"
REPO = SCRIPT.parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("smoke_train_detection_default", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_uri_uses_env_when_set(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.invalid:5000")
    assert _load().default_mlflow_uri() == "http://example.invalid:5000"


def test_default_uri_is_temp_sqlite_outside_repo(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    uri = _load().default_mlflow_uri()
    assert uri.startswith("sqlite:///")
    db = Path(uri[len("sqlite:///"):]).resolve()
    assert REPO not in db.parents
    assert "mlruns" not in db.parts


def test_argparse_default_is_not_the_repo(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mod = _load()
    assert "mlruns" not in mod.parse_args([]).mlflow_uri
