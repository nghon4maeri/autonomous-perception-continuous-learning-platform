"""benchmarks/baseline.json integrity: no number without provenance (mlflow-tracking rules)."""

import json
import math
from pathlib import Path

import pytest

BASELINE = Path(__file__).resolve().parents[2] / "benchmarks" / "baseline.json"
REQUIRED = ("model_or_tracker", "metric", "value", "mlflow_run_id", "split_hash", "seed")


def _data():
    return json.loads(BASELINE.read_text())


def test_baseline_parses_and_declares_protocols():
    data = _data()
    for section in ("detection", "tracking", "latency"):
        assert data[section]["experiment"].startswith("apcl/")
        assert "smoke" not in data[section]["experiment"]
        assert data[section]["split"] and data[section]["protocol"]


@pytest.mark.parametrize("section", ["detection", "tracking", "latency"])
def test_every_entry_has_provenance(section):
    for entry in _data()[section]["entries"]:
        for key in REQUIRED:
            assert entry.get(key) not in (None, ""), f"{section} entry missing {key}: {entry}"
        assert isinstance(entry["value"], int | float) and math.isfinite(entry["value"])
        assert isinstance(entry["mlflow_run_id"], str) and len(entry["mlflow_run_id"]) >= 16


def test_blocked_baseline_has_no_numbers():
    data = _data()
    if data["status"] == "blocked":
        assert data["blockers"]
        assert data["detection"]["entries"] == [] and data["tracking"]["entries"] == []


def test_detection_names_the_labels_and_the_evaluated_run():
    """mAP values can only be compared when they were measured on the same val labels."""
    detection = _data()["detection"]
    assert len(detection["val_labels_sha256"]) == 64
    assert detection["entries"]
    assert all(e["evaluated_run"] != e["mlflow_run_id"] for e in detection["entries"])
    assert _data()["detection_superseded"]["superseded_reason"]
