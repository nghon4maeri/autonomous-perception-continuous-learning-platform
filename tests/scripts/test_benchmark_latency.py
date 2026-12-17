"""Unit tests for the latency statistics and timing loop (no model, no GPU)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_latency.py"
_spec = importlib.util.spec_from_file_location("benchmark_latency", _PATH)
bl = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_latency"] = bl
_spec.loader.exec_module(bl)  # type: ignore[union-attr]


def test_latency_stats_known_values() -> None:
    s = bl.latency_stats([float(i) for i in range(1, 101)])  # 1..100 ms
    assert s["mean_ms"] == pytest.approx(50.5)
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p99_ms"] == pytest.approx(99.01)
    assert s["min_ms"] == 1.0 and s["max_ms"] == 100.0


@pytest.mark.parametrize("bad", [[], [1.0], [1.0, float("nan")], [1.0, -2.0]])
def test_latency_stats_rejects_bad_samples(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        bl.latency_stats(bad)


def test_time_passes_counts_warmup_and_runs() -> None:
    calls: list[int] = []
    syncs: list[int] = []
    out = bl.time_passes(lambda: calls.append(1), warmup=10, runs=100, sync=lambda: syncs.append(1))
    assert len(calls) == 110
    assert len(out) == 100 and all(v >= 0 for v in out)
    assert len(syncs) == 101  # once after warmup, once per timed pass


def test_main_requires_mlflow_uri(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    rc = bl.main(["--weights", str(tmp_path / "w.pt"), "--model", "m", "--detector-run-id", "x",
                  "--image", str(tmp_path / "i.png"), "--mlflow-uri", ""])
    assert rc == 2
