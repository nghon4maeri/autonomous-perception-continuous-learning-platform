"""Task 3.5: drift with Evidently 0.7.23 — explicit method per column, direction-aware."""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("evidently")

from src.platform.monitoring.drift import (  # noqa: E402
    DEFAULT_LOG_COLUMNS,
    ColumnDrift,
    compute_drift,
    log_drift_to_mlflow,
)


def _frame(n=2000, brightness=100.0, blur=300.0, w=1242, h=375, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "brightness": rng.normal(brightness, 10.0, n),
        "blur_score": rng.normal(blur, 30.0, n),
        "width": [w] * n,
        "height": [h] * n,
        "status": ["ok"] * n,
    })


def test_default_columns_have_explicit_methods():
    assert DEFAULT_LOG_COLUMNS
    for c in DEFAULT_LOG_COLUMNS:
        assert c.method, c  # never rely on Evidently's size-dependent default


def test_no_drift_on_same_distribution():
    rep = compute_drift(_frame(seed=1), _frame(seed=2))
    assert not any(r.drifted for r in rep.columns)
    assert rep.drift_share == 0.0 and not rep.size_mismatch


def test_brightness_shift_detected_by_wasserstein():
    rep = compute_drift(_frame(seed=1), _frame(brightness=160.0, seed=2))
    by = {r.column: r for r in rep.columns}
    assert by["brightness"].drifted and by["brightness"].method == "wasserstein"
    assert by["brightness"].score > by["brightness"].threshold
    assert not by["blur_score"].drifted
    assert rep.drift_share == pytest.approx(0.5)


def test_p_value_method_direction():
    cols = (ColumnDrift("brightness", "ks", threshold=0.05),)
    same = compute_drift(_frame(seed=1), _frame(seed=2), columns=cols).columns[0]
    shifted = compute_drift(_frame(seed=1), _frame(brightness=130.0, seed=2), columns=cols).columns[0]
    assert not same.drifted and same.score > 0.05
    assert shifted.drifted and shifted.score < 0.05


def test_categorical_chisquare():
    ref = pd.DataFrame({"cls": ["car"] * 1500 + ["ped"] * 500})
    cur = pd.DataFrame({"cls": ["car"] * 500 + ["ped"] * 1500})
    rep = compute_drift(ref, cur, columns=(ColumnDrift("cls", "chisquare", kind="categorical"),))
    assert rep.columns[0].drifted


def test_image_size_rule_is_exact_match():
    rep = compute_drift(_frame(), _frame(w=1280, h=720))
    assert rep.size_mismatch
    assert rep.reference_sizes == ["1242x375"] and rep.current_sizes == ["1280x720"]


def test_error_rows_and_missing_values_ignored():
    cur = _frame(seed=2)
    cur.loc[:9, "status"] = "error"
    cur.loc[:9, "brightness"] = np.nan
    rep = compute_drift(_frame(seed=1), cur)
    assert rep.n_current == 1990


def test_too_few_rows_rejected():
    """Small windows false-alarm with wasserstein@0.1 (see MIN_ROWS); they are refused."""
    with pytest.raises(ValueError, match="at least 1000"):
        compute_drift(_frame(n=400), _frame(n=2000))
    compute_drift(_frame(n=400, seed=1), _frame(n=400, seed=2), min_rows=100)  # explicit opt-in


def test_unknown_method_and_missing_column_rejected():
    with pytest.raises(ValueError):
        ColumnDrift("brightness", "magic")
    with pytest.raises(ValueError, match="nope"):
        compute_drift(_frame(), _frame(), columns=(ColumnDrift("nope", "wasserstein"),))


def test_log_drift_to_mlflow(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
    rep = compute_drift(_frame(seed=1), _frame(brightness=160.0, seed=2))
    run_id = log_drift_to_mlflow(rep, dataset="kitti", split="val",
                                 reference_desc="dt=2026-12-17", current_desc="dt=2026-12-18")
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(run_id)
    assert run.data.metrics["brightness_drift_score"] > 0.1
    assert run.data.metrics["brightness_drifted"] == 1.0
    assert run.data.metrics["drift_share"] == pytest.approx(0.5)
    assert run.data.params["brightness_method"] == "wasserstein"
    assert run.data.params["reference"] == "dt=2026-12-17"
    assert run.data.tags["track"] == "C"
    arts = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}
    assert "drift_report.json" in arts


# ---------------------------------------------------------------- window selection (S2 E2E)


def _logs():
    rows = []
    for dt, seq, loop, n in [("2026-12-19", "0019", 0, 3), ("2026-12-19", "0020", 0, 2),
                             ("2026-12-19", "0019", 1, 4), ("2026-12-18", "0019", 0, 5)]:
        rows += [{"dt": dt, "sequence_id": seq, "loop_index": loop, "brightness": 1.0,
                  "blur_score": 1.0, "status": "ok"}] * n
    return pd.DataFrame(rows)


def test_select_window_by_dt_drops_replay_loops():
    from src.platform.monitoring.drift import select_window

    rows, desc = select_window(_logs(), "2026-12-19")
    assert len(rows) == 5 and desc == "dt=2026-12-19"
    rows, _ = select_window(_logs(), "2026-12-19", include_replay_loops=True)
    assert len(rows) == 9


def test_select_window_by_sequences():
    from src.platform.monitoring.drift import select_window

    rows, desc = select_window(_logs(), "2026-12-19", ["0020", "0017"])
    assert len(rows) == 2 and set(rows["sequence_id"]) == {"0020"}
    assert desc == "dt=2026-12-19,seq=0020+0017"


@pytest.mark.parametrize("extra", [
    [],  # same dt, no sequence filter: windows identical
    ["--reference-sequences", "0019"],  # one side unfiltered
    ["--reference-sequences", "0019,0020", "--current-sequences", "0020"],  # overlap
    ["--reference-sequences", " , ", "--current-sequences", "0020"],  # empty list
])
def test_cli_rejects_overlapping_windows(extra, tmp_path, capsys):
    from src.platform.monitoring.drift import main

    rc = main(["--store", f"local:{tmp_path}", "--reference-dt", "2026-12-19",
               "--current-dt", "2026-12-19", "--dataset", "kitti", "--split", "val",
               "--mlflow-uri", f"sqlite:///{tmp_path / 'm.db'}", *extra])
    assert rc == 2 and "error" in capsys.readouterr().out
