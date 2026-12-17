"""Suite-wide isolation: no test may write MLflow runs or artifacts into the repo.

Every test gets a tmp sqlite tracking store and a tmp artifact root (tests that set their
own MLFLOW_TRACKING_URI still keep artifacts in tmp). A session guard fails the run if the
repo's ``mlruns/`` changed — runs are never deleted (mlflow-tracking rules), so leaks would
accumulate there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_MLRUNS = Path(__file__).resolve().parents[1] / "mlruns"


def _snapshot() -> set[str]:
    if not REPO_MLRUNS.exists():
        return set()
    return {str(p.relative_to(REPO_MLRUNS)) for p in REPO_MLRUNS.rglob("*")}


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow-default.db'}")
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlflow-artifacts"))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    yield
    try:
        import mlflow

        while mlflow.active_run():
            mlflow.end_run()
    except ImportError:  # pragma: no cover - base env without mlflow
        pass


@pytest.fixture(scope="session", autouse=True)
def _repo_mlruns_untouched():
    before = _snapshot()
    yield
    leaked = sorted(_snapshot() - before)
    if leaked:
        pytest.fail(f"tests wrote into repo mlruns/: {leaked[:5]} (+{max(0, len(leaked) - 5)} more)")
