"""Continuous drift monitor (Phase 3 exit demo): frame-paired windows, explicit
unknown state, Prometheus gauges, debounced MLflow runs, incremental Silver reads."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from prometheus_client import CollectorRegistry

from src.platform.monitoring import drift_monitor as dm


def _rows(run_id, n, brightness=100.0, t0=1000.0, seqs=("0019", "0020"), seed=0, status="ok"):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        seq = seqs[i % len(seqs)]
        frame = f"{i // len(seqs):06d}"
        out.append(
            {
                "request_id": f"{run_id}/{seq}/{frame}/cam2",
                "timestamp": t0 + i * 0.05,
                "status": status,
                "brightness": float(brightness + rng.normal(0, 5)),
                "blur_score": float(300 + rng.normal(0, 20)),
                "width": 1242,
                "height": 375,
                "sequence_id": seq,
                "frame_id": frame,
                "loop_index": 0,
            }
        )
    return pd.DataFrame(out)


def _paired(run_id, ref, factor=1.0, t0=2000.0):
    """Same frames as ``ref`` replayed under ``run_id`` with brightness x factor (stats per frame
    are deterministic, as with real replays)."""
    cur = ref.copy()
    cur["request_id"] = cur["request_id"].str.replace(r"^[^/]+", run_id, regex=True)
    cur["timestamp"] = t0 + np.arange(len(cur)) * 0.05
    cur["brightness"] = cur["brightness"] * factor
    return cur


def test_frame_key_strips_run_id_and_loop_suffix():
    assert dm.frame_key("R1/0019/000004__L2/cam2") == ("0019", "000004", "cam2")
    assert dm.frame_key("R1/0019/000004/cam2") == ("0019", "000004", "cam2")
    with pytest.raises(ValueError):
        dm.frame_key("no-slashes")


def test_windows_pair_reference_by_frame_and_exclude_the_reference_run():
    ref = _rows("BASE", 400)
    cur = _paired("CTRL", ref.iloc[:150])  # only part of the frames
    w = dm.select_windows(pd.concat([ref, cur]), "BASE", window_rows=100, max_age_s=1e9, now=3000)
    assert len(w.current) == 100 and not w.current["request_id"].str.startswith("BASE/").any()
    # latest 100 current rows, and the reference holds exactly their frames
    assert set(map(dm.frame_key, w.current["request_id"])) == set(
        map(dm.frame_key, w.reference["request_id"])
    )
    assert w.current_runs == ["CTRL"]


def test_windows_drop_old_and_error_rows():
    ref = _rows("BASE", 50)
    cur = pd.concat([_paired("OLD", ref, t0=100.0), _paired("ERR", ref, t0=2000.0)])
    cur.loc[cur["request_id"].str.startswith("ERR/"), "status"] = "error"
    w = dm.select_windows(pd.concat([ref, cur]), "BASE", window_rows=50, max_age_s=60, now=2100)
    assert w.current.empty


def test_windows_keep_only_current_runs_with_the_prefix():
    """Rows of an earlier demo (another prefix) are still recent and pair with the same frames;
    with current_run_prefix they never enter the current window or the coverage denominator."""
    ref = _rows("p3-B-ref", 200)
    stale = _paired("p3-A-inj", ref, factor=0.3, t0=2000.0)
    ctrl = _paired("p3-B-con", ref.iloc[:50], t0=1500.0)  # older than the stale rows
    df = pd.concat([ref, stale, ctrl])
    w = dm.select_windows(
        df, "p3-B-ref", window_rows=100, max_age_s=1e9, now=3000, current_run_prefix="p3-B-"
    )
    assert w.current_runs == ["p3-B-con"] and len(w.current) == 50
    assert w.pairing_coverage == 1.0
    w = dm.select_windows(df, "p3-B-ref", window_rows=100, max_age_s=1e9, now=3000)
    assert w.current_runs == ["p3-A-inj"]  # default: every non-reference run


def test_parse_args_current_run_prefix():
    base = ["--reference-run-id", "p3-B-ref", "--dataset", "kitti", "--split", "val",
            "--mlflow-uri", "http://127.0.0.1:5000"]  # fmt: skip
    assert dm._parse_args(base).current_run_prefix is None
    args = dm._parse_args([*base, "--current-run-prefix", "p3-B-"])
    assert args.current_run_prefix == "p3-B-"
    for bad in ("p3-B-/x", "", "a b"):  # must be a replay_run_id prefix (no '/')
        with pytest.raises(SystemExit):
            dm._parse_args([*base, "--current-run-prefix", bad])


def test_evaluate_unknown_when_window_too_small():
    ref = _rows("BASE", 300)
    ev = dm.evaluate(
        pd.concat([ref, _paired("C", ref.iloc[:50])]),
        "BASE",
        window_rows=200,
        max_age_s=1e9,
        now=3000,
        min_rows=200,
    )
    assert ev.state == "unknown" and ev.report is None and ev.n_current == 50


def test_evaluate_no_drift_for_same_frames_and_drift_for_darkened():
    ref = _rows("BASE", 600)
    same = dm.evaluate(
        pd.concat([ref, _paired("CTRL", ref)]),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    assert same.state == "no_drift"
    assert all(c.score == pytest.approx(0.0, abs=1e-9) for c in same.report.columns)
    dark = dm.evaluate(
        pd.concat([ref, _paired("INJ", ref, factor=0.3)]),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    assert dark.state == "drift"
    assert {c.column: c.drifted for c in dark.report.columns}["brightness"] is True


def test_metrics_reflect_state_and_reset_detected_when_unknown():
    reg = CollectorRegistry()
    m = dm.DriftMetrics(reg)
    ref = _rows("BASE", 600)
    m.update(
        dm.evaluate(
            pd.concat([ref, _paired("INJ", ref, factor=0.3)]),
            "BASE",
            window_rows=400,
            max_age_s=1e9,
            now=3000,
            min_rows=400,
        ),
        now=3000,
    )
    assert reg.get_sample_value("apcl_drift_detected", {"column": "brightness"}) == 1.0
    assert reg.get_sample_value("apcl_drift_state", {"state": "drift"}) == 1.0
    assert reg.get_sample_value("apcl_drift_window_rows") == 400
    m.update(dm.Evaluation(state="unknown", report=None, n_current=3), now=3100)
    assert reg.get_sample_value("apcl_drift_detected", {"column": "brightness"}) == 0.0
    assert reg.get_sample_value("apcl_drift_state", {"state": "unknown"}) == 1.0
    assert reg.get_sample_value("apcl_drift_state", {"state": "drift"}) == 0.0
    assert reg.get_sample_value("apcl_drift_last_eval_timestamp_seconds") == 3100


def test_state_tracker_debounces_and_ignores_unknown():
    tr = dm.StateTracker(confirm_evals=2)
    assert tr.observe("unknown") is False
    assert tr.observe("no_drift") is False  # first sighting, not confirmed yet
    assert tr.observe("no_drift") is True  # confirmed initial state -> log once
    tr.mark_logged("no_drift")
    assert tr.observe("no_drift") is False
    assert tr.observe("drift") is False
    assert tr.observe("unknown") is False  # unknown neither confirms nor resets
    assert tr.observe("drift") is True  # second consecutive known "drift"
    tr.mark_logged("drift")
    assert tr.observe("no_drift") is False and tr.observe("drift") is False  # flapping


def test_state_tracker_retries_a_transition_whose_logging_failed():
    tr = dm.StateTracker(confirm_evals=1)
    assert tr.observe("drift") is True
    # MLflow failed: mark_logged not called -> the next evaluation asks again
    assert tr.observe("drift") is True
    tr.mark_logged("drift")
    assert tr.observe("drift") is False


class _CountingStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.gets = 0

    def put(self, key, data):
        self.objects[key] = data

    def get(self, key):
        self.gets += 1
        return self.objects[key]

    def list(self, prefix):
        return sorted(k for k in self.objects if k.startswith(prefix))


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def test_silver_cache_fetches_each_object_once_and_reads_only_given_dts():
    store = _CountingStore()
    a, b = _rows("A", 10), _rows("B", 10)
    for df in (a, b):
        df["kafka_partition"], df["kafka_offset"] = 0, range(len(df))
    store.put("inference-logs/dt=2026-12-20/part-p000-a.parquet", _parquet(a))
    store.put("inference-logs/dt=2026-12-01/part-p000-old.parquet", _parquet(b))
    cache = dm.SilverCache(store)
    assert len(cache.rows(["2026-12-20"])) == 10 and store.gets == 1
    assert len(cache.rows(["2026-12-20"])) == 10 and store.gets == 1  # cached
    store.put("inference-logs/dt=2026-12-20/part-p001-b.parquet", _parquet(b))
    assert len(cache.rows(["2026-12-20"])) == 20 and store.gets == 2  # only the new key


def test_silver_cache_keeps_what_it_read_before_a_failure():
    store = _CountingStore()
    for name in "abc":
        store.put(f"inference-logs/dt=2026-12-20/part-{name}.parquet", _parquet(_rows(name, 3)))
    cache, get = dm.SilverCache(store), store.get
    store.get = lambda k: get(k) if not k.endswith("c.parquet") else (_ for _ in ()).throw(OSError("away"))
    with pytest.raises(OSError):
        cache.rows(["2026-12-20"])
    store.get = get
    assert len(cache.rows(["2026-12-20"])) == 9 and store.gets == 3


def test_an_id_sent_again_does_not_replace_the_first_row():
    store, day = _CountingStore(), 86400.0
    first, again = _rows("BASE", 5, t0=day), _rows("BASE", 5, t0=5 * day)
    first["kafka_partition"], first["kafka_offset"] = 3, range(100, 105)
    again["kafka_partition"], again["kafka_offset"] = 0, range(5)  # another partition, or a new Kafka
    store.put("inference-logs/dt=1970-01-02/part-p003.parquet", _parquet(first))
    store.put("inference-logs/dt=1970-01-06/part-p000.parquet", _parquet(again))
    rows = dm.SilverCache(store).rows(["1970-01-02", "1970-01-06"])
    assert len(rows) == 5 and rows["timestamp"].max() < 2 * day


def test_random_request_ids_are_not_a_run_each():
    import uuid

    assert {dm.run_of(uuid.uuid4().hex) for _ in range(5)} | {dm.run_of(str(uuid.uuid4()))} == {"requests"}
    assert dm.run_of("a;b/x") == dm.run_of("x" * 65 + "/1") == "requests"  # MLflow would refuse these names
    assert (dm.run_of("stream-0a"), dm.run_of("p3-2026-ref/0001/cam2")) == ("stream", "p3-2026-ref")


def test_a_client_cannot_add_rows_to_the_reference():
    day = 86400.0
    ref, forged = _rows("BASE", 50, t0=day), _rows("BASE", 30, seqs=("9999",), t0=5 * day)
    w = dm.select_windows(pd.concat([ref, forged]), "BASE", window_rows=100, max_age_s=600, now=5 * day + 60, unpaired=True,
                          reference_dt=["1970-01-02"])
    assert len(w.reference) == 50 and len(w.current) == 30  # and they are watched like all others


def test_utc_dts_cover_today_and_yesterday_in_utc():
    # 2026-12-20 00:30 UTC is 07:30 local (UTC+7); partitions are UTC dates
    assert dm.utc_dts(1797726600.0) == ["2026-12-19", "2026-12-20"]


def test_log_transition_records_traceability_params(monkeypatch):
    import mlflow

    ref = _rows("BASE", 600)
    ev = dm.evaluate(
        pd.concat([ref, _paired("INJ", ref, factor=0.3)]),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    run_id = dm.log_transition(
        ev,
        reference_run_id="BASE",
        dataset="kitti",
        split="val",
        experiment="apcl/track-c/smoke-drift-monitor",
        source="fixture",
    )
    run = mlflow.get_run(run_id)
    assert run.data.params["reference_run_id"] == "BASE"
    assert run.data.params["current_replay_runs"] == "INJ"
    assert run.data.params["state"] == "drift"
    assert run.data.tags["drift_monitor"] == "true"
    assert float(run.data.metrics["brightness_drifted"]) == 1.0
    assert run.data.params["alert_columns"] == "blur_score,brightness"
    assert not [p for p in run.data.params if p.startswith("threshold_run_id")]  # paired mode


def test_windows_pair_before_taking_the_tail():
    # 300 unpaired recent rows (frames absent from the reference) must not use up window slots
    ref = _rows("BASE", 400)
    cur = _paired("CUR", ref, t0=2000)
    extra = _rows("CUR", 300, seqs=("9999",), t0=5000)
    w = dm.select_windows(
        pd.concat([ref, cur, extra]), "BASE", window_rows=400, max_age_s=1e9, now=6000
    )
    assert len(w.current) == 400 and len(w.reference) == 400
    assert w.pairing_coverage == pytest.approx(400 / 700)


def test_windows_skip_malformed_and_null_request_ids():
    ref = _rows("BASE", 100)
    cur = _paired("CUR", ref)
    bad = cur.head(3).copy()
    bad["request_id"] = ["no-slashes", None, "a/b/c"]
    w = dm.select_windows(
        pd.concat([ref, cur, bad]), "BASE", window_rows=500, max_age_s=1e9, now=3000
    )
    assert len(w.current) == 100


def test_evaluation_reports_run_shares_and_newest_row_age():
    ref = _rows("BASE", 600)
    base = _paired("CTRL", ref, t0=2000)
    dark = _paired("INJ", ref, factor=0.3, t0=2100)
    ev = dm.evaluate(
        pd.concat([ref, base, dark.head(150)]),
        "BASE",
        window_rows=600,
        max_age_s=1e9,
        now=2200,
        min_rows=400,
    )
    assert ev.run_shares == {"CTRL": pytest.approx(450 / 600), "INJ": pytest.approx(150 / 600)}
    assert ev.newest_row_age_s == pytest.approx(2200 - (2100 + 149 * 0.05))


def test_metrics_score_is_nan_and_errors_counted_when_unknown():
    import math

    reg = CollectorRegistry()
    m = dm.DriftMetrics(registry=reg)
    ref = _rows("BASE", 500)
    ev = dm.evaluate(
        pd.concat([ref, _paired("INJ", ref, factor=0.3)]),
        "BASE",
        window_rows=500,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    m.update(ev, now=3000)
    assert reg.get_sample_value("apcl_drift_score", {"column": "brightness"}) > 0.1
    m.update(dm.Evaluation(state="unknown", report=None, n_current=0), now=3100)
    assert math.isnan(reg.get_sample_value("apcl_drift_score", {"column": "brightness"}))
    m.record_error(now=3200)
    assert reg.get_sample_value("apcl_drift_eval_errors_total") == 1
    assert reg.get_sample_value("apcl_drift_state", {"state": "unknown"}) == 1


def test_silver_cache_evicts_keys_no_longer_listed():
    store = _CountingStore()
    a = _rows("A", 10)
    store.put("inference-logs/dt=2026-12-19/part-p000-a.parquet", _parquet(a))
    store.put("inference-logs/dt=2026-12-20/part-p000-b.parquet", _parquet(_rows("B", 10)))
    cache = dm.SilverCache(store)
    assert len(cache.rows(["2026-12-19", "2026-12-20"])) == 20
    assert len(cache.rows(["2026-12-20"])) == 10
    assert list(cache._frames) == ["inference-logs/dt=2026-12-20/part-p000-b.parquet"]


def test_log_transition_records_window_bounds_shares_and_reference_snapshot(monkeypatch):
    import mlflow

    ref = _rows("BASE", 600)
    ev = dm.evaluate(
        pd.concat([ref, _paired("INJ", ref, factor=0.3)]),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    run_id = dm.log_transition(
        ev,
        reference_run_id="BASE",
        dataset="kitti",
        split="val",
        experiment="apcl/track-c/smoke-drift-monitor",
        source="fixture",
        demo_run_id="d" * 32,
    )
    run = mlflow.get_run(run_id)
    assert run.data.tags["demo_run_id"] == "d" * 32
    assert run.data.metrics["window_share.INJ"] == 1.0
    assert run.data.metrics["window_end_ts"] >= run.data.metrics["window_start_ts"]
    assert int(run.data.params["reference_rows"]) == 400
    assert len(run.data.params["reference_request_ids_sha256"]) == 64
    assert run.data.params["evidently_version"]


def test_drift_extra_params_may_not_override_computed_params():
    from src.platform.monitoring.drift import log_drift_to_mlflow

    ref = _rows("BASE", 500)
    ev = dm.evaluate(
        pd.concat([ref, _paired("INJ", ref)]),
        "BASE",
        window_rows=500,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
    )
    with pytest.raises(ValueError, match="collide"):
        log_drift_to_mlflow(
            ev.report,
            dataset="kitti",
            split="val",
            reference_desc="r",
            current_desc="c",
            experiment="apcl/track-c/smoke-drift-monitor",
            source="fixture",
            extra_params={"brightness_method": "x"},
        )


def _args(**kw):
    import argparse

    base = dict(
        reference_dt=None,
        reference_run_id="BASE",
        window_rows=400,
        max_age_s=1e9,
        dataset="kitti",
        split="val",
        experiment="apcl/track-c/smoke-drift-monitor",
        demo_run_id=None,
        source="fixture",
    )
    base.update(kw)
    return argparse.Namespace(**base)


class _BrokenCache:
    def rows(self, dts, keep=None):
        raise OSError("s3 down")


class _FrameCache:
    def __init__(self, df):
        self.df = df

    def rows(self, dts, keep=None):
        return self.df


def test_tick_survives_a_read_error_and_reports_unknown():
    reg = CollectorRegistry()
    m = dm.DriftMetrics(registry=reg)
    assert dm.tick(_BrokenCache(), m, dm.StateTracker(), _args(), now=3000) is None
    assert reg.get_sample_value("apcl_drift_eval_errors_total") == 1
    assert reg.get_sample_value("apcl_drift_state", {"state": "unknown"}) == 1


def test_tick_keeps_drift_gauges_when_mlflow_fails_and_retries(monkeypatch):
    reg = CollectorRegistry()
    m, tr = dm.DriftMetrics(registry=reg), dm.StateTracker(confirm_evals=1)
    ref = _rows("BASE", 1000)
    cache = _FrameCache(pd.concat([ref, _paired("INJ", ref, factor=0.3)]))
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("mlflow down")

    monkeypatch.setattr(dm, "log_transition", boom)
    ev = dm.tick(cache, m, tr, _args(window_rows=1000), now=3000)
    assert ev is not None and ev.state == "drift"
    assert reg.get_sample_value("apcl_drift_detected", {"column": "brightness"}) == 1
    assert reg.get_sample_value("apcl_drift_mlflow_log_errors_total") == 1
    assert reg.get_sample_value("apcl_drift_eval_errors_total") == 0
    dm.tick(cache, m, tr, _args(window_rows=1000), now=3010)
    assert len(calls) == 1  # backoff: 30 s after the first failure
    dm.tick(cache, m, tr, _args(window_rows=1000), now=3030)
    assert len(calls) == 2  # retried because the first log failed; next backoff 60 s
    monkeypatch.setattr(dm, "log_transition", lambda *a, **k: "r" * 32)
    dm.tick(cache, m, tr, _args(window_rows=1000), now=3060)
    assert tr.logged is None
    dm.tick(cache, m, tr, _args(window_rows=1000), now=3090)
    assert tr.logged == "drift" and tr.retry_at == 0.0


def test_drift_alert_rules_reference_only_exported_series():
    import re
    from pathlib import Path

    import yaml

    from src.platform.monitoring.log_monitor_service import KNOWN_FLAGS
    from src.platform.observability.metrics import LogMonitorMetrics

    root = Path(__file__).resolve().parents[2]
    rules = yaml.safe_load((root / "configs/observability/alerts/apcl-drift.rules.yml").read_text())
    exprs = " ".join(r["expr"] for g in rules["groups"] for r in g["rules"])
    used = set(re.findall(r"\bapcl_[a-z_]+", exprs))
    reg = CollectorRegistry()
    dm.DriftMetrics(registry=reg)
    LogMonitorMetrics(reg, flags=KNOWN_FLAGS)
    exported = {s.name for fam in reg.collect() for s in fam.samples}
    assert used and used <= exported, used - exported
    for g in rules["groups"]:
        for r in g["rules"]:
            assert r["labels"]["severity"] in {"warning", "critical"}  # alertmanager.yml routes


def test_rows_missing_a_monitored_column_are_dropped_before_the_window():
    ref = _rows("BASE", 1000)
    cur = _paired("INJ", ref, factor=0.3)
    cur.loc[cur.index[5], "brightness"] = np.nan
    ref.loc[ref.index[7], "blur_score"] = np.nan
    ev = dm.evaluate(
        pd.concat([ref, cur]), "BASE", window_rows=998, max_age_s=1e9, now=9100, min_rows=998
    )
    # frames 5 and 7 lack a value on one side, so they never pair: 998 usable rows
    assert ev.state == "drift" and ev.n_current == 998
    assert ev.missing_values == 1  # the current row; the reference row only unpairs frame 7
    assert ev.pairing_coverage == pytest.approx(998 / 1000)


def test_a_window_of_rows_without_values_is_unknown_and_visible():
    reg = CollectorRegistry()
    ref = _rows("BASE", 1000)
    cur = _paired("INJ", ref)
    cur["brightness"] = np.nan
    ev = dm.evaluate(pd.concat([ref, cur]), "BASE", max_age_s=1e9, now=3000)
    assert ev.state == "unknown" and ev.missing_values == 1000 and ev.pairing_coverage == 0.0
    m = dm.DriftMetrics(registry=reg)
    m.update(ev, now=3000)
    assert reg.get_sample_value("apcl_drift_rows_missing_values") == 1000


def test_silver_cache_keeps_image_size_columns():
    store = _CountingStore()
    store.put("inference-logs/dt=2026-12-20/part-p000-a.parquet", _parquet(_rows("A", 5)))
    df = dm.SilverCache(store).rows(["2026-12-20"])
    assert {"width", "height"} <= set(df.columns)


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--experiment", "drift-demo"], "apcl/"),
        (["--mlflow-uri", "sqlite:///mlruns/mlflow.db"], "single writer"),
        (["--source", "fixture"], "smoke-"),
    ],
)
def test_cli_validates_mlflow_settings_at_startup(extra, message, capsys, monkeypatch):
    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    base = [
        "--reference-run-id",
        "BASE",
        "--dataset",
        "kitti",
        "--split",
        "val",
        "--mlflow-uri",
        "http://localhost:5000",
    ]
    with pytest.raises(SystemExit) as exc:
        dm._parse_args(base + extra)
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_cli_passes_source_to_log_transition(monkeypatch):
    args = dm._parse_args(
        [
            "--reference-run-id",
            "BASE",
            "--dataset",
            "kitti",
            "--split",
            "val",
            "--mlflow-uri",
            "http://localhost:5000",
            "--source",
            "fixture",
            "--experiment",
            "apcl/track-c/smoke-drift-monitor",
        ]
    )
    seen = {}
    monkeypatch.setattr(dm, "log_transition", lambda ev, **k: seen.update(k) or "r" * 32)
    ref = _rows("BASE", 1000)
    cache = _FrameCache(pd.concat([ref, _paired("INJ", ref, factor=0.3)]))
    args.window_rows, args.max_age_s = 1000, 1e9
    dm.tick(
        cache, dm.DriftMetrics(registry=CollectorRegistry()), dm.StateTracker(1), args, now=3000
    )
    assert seen["source"] == "fixture"


def test_unpaired_windows_compare_disjoint_sequences_without_frame_pairing():
    ref = _rows("BASE", 250, seqs=("0000", "0002"), t0=1000.0)
    # Disjoint sequences (never share a frame_key with ref) + one stale + one error + one null
    cur = _rows("CUR", 150, seqs=("0009", "0010"), t0=2000.0)
    other = _rows("OTHER", 80, seqs=("0011",), t0=2500.0)
    stale = _rows("CUR", 10, seqs=("0012",), t0=100.0)
    err = _rows("CUR", 5, seqs=("0013",), t0=2050.0, status="error")
    cur_with_null = cur.copy()
    cur_with_null.loc[cur_with_null.index[0], "brightness"] = np.nan
    df = pd.concat([ref, cur_with_null, other, stale, err], ignore_index=True)

    # Paired mode (default) must stay unchanged: disjoint sequences -> 0 paired rows
    w_paired = dm.select_windows(
        df, "BASE", window_rows=100, max_age_s=600, now=2200, current_run_prefix="CUR"
    )
    assert w_paired.current.empty and w_paired.pairing_coverage == 0.0

    # Unpaired mode: keeps full deduped reference + latest window_rows usable current rows
    w = dm.select_windows(
        df,
        "BASE",
        window_rows=100,
        max_age_s=600,
        now=2200,
        current_run_prefix="CUR",
        unpaired=True,
    )
    assert len(w.reference) == 250
    assert len(w.current) == 100
    assert w.current_runs == ["CUR"]
    assert w.pairing_coverage is None
    assert w.missing_values == 1
    assert not w.current["request_id"].str.startswith("BASE/").any()


def test_unpaired_evaluate_allows_unequal_windows_and_detects_drift():
    ref = _rows("BASE", 550, brightness=100.0, seqs=("0000", "0002"), seed=1, t0=1000.0)
    same_cur = _rows("CTRL", 450, brightness=100.0, seqs=("0009", "0010"), seed=2, t0=2000.0)
    dark_cur = _rows("INJ", 450, brightness=30.0, seqs=("0009", "0010"), seed=3, t0=2000.0)

    ev_same = dm.evaluate(
        pd.concat([ref, same_cur], ignore_index=True),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
        unpaired=True,
    )
    assert ev_same.mode == "unpaired"
    assert ev_same.state == "no_drift"
    assert ev_same.reference_rows == 550
    assert ev_same.n_current == 400
    assert ev_same.pairing_coverage is None

    ev_dark = dm.evaluate(
        pd.concat([ref, dark_cur], ignore_index=True),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
        unpaired=True,
    )
    assert ev_dark.mode == "unpaired"
    assert ev_dark.state == "drift"
    assert {c.column: c.drifted for c in ev_dark.report.columns}["brightness"] is True


def test_unpaired_evaluate_unknown_when_reference_below_min_rows():
    ref = _rows("BASE", 200, seqs=("0000",), t0=1000.0)
    cur = _rows("CUR", 500, seqs=("0009",), t0=2000.0)
    ev = dm.evaluate(
        pd.concat([ref, cur], ignore_index=True),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
        unpaired=True,
    )
    assert ev.state == "unknown"
    assert ev.report is None
    assert ev.reference_rows == 200
    assert ev.n_current == 400
    assert ev.mode == "unpaired"


def test_unpaired_metrics_export_nan_pairing_coverage():
    import math

    reg = CollectorRegistry()
    m = dm.DriftMetrics(registry=reg)
    ref = _rows("BASE", 500, brightness=100.0, seqs=("0000",), seed=1, t0=1000.0)
    cur = _rows("INJ", 500, brightness=30.0, seqs=("0009",), seed=2, t0=2000.0)
    ev = dm.evaluate(
        pd.concat([ref, cur], ignore_index=True),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
        unpaired=True,
    )
    m.update(ev, now=3000)
    assert math.isnan(reg.get_sample_value("apcl_drift_pairing_coverage"))
    assert reg.get_sample_value("apcl_drift_detected", {"column": "brightness"}) == 1.0
    assert reg.get_sample_value("apcl_drift_state", {"state": "drift"}) == 1.0
    assert reg.get_sample_value("apcl_drift_window_rows") == 400


def test_unpaired_log_transition_records_mode_and_omits_pairing_coverage():
    import mlflow

    ref = _rows("BASE", 500, brightness=100.0, seqs=("0000",), seed=1, t0=1000.0)
    cur = _rows("INJ", 500, brightness=30.0, seqs=("0009",), seed=2, t0=2000.0)
    ev = dm.evaluate(
        pd.concat([ref, cur], ignore_index=True),
        "BASE",
        window_rows=400,
        max_age_s=1e9,
        now=3000,
        min_rows=400,
        unpaired=True,
    )
    run_id = dm.log_transition(
        ev,
        reference_run_id="BASE",
        dataset="kitti",
        split="train",
        experiment="apcl/track-c/smoke-drift-monitor",
        source="fixture",
    )
    run = mlflow.get_run(run_id)
    assert run.data.params["reference"] == "run=BASE,unpaired"
    assert run.data.params["comparison_mode"] == "unpaired"
    assert "pairing_coverage" not in run.data.metrics
    assert float(run.data.metrics["brightness_drifted"]) == 1.0


def test_parse_args_and_tick_unpaired_flag(monkeypatch):
    base = [
        "--reference-run-id",
        "BASE",
        "--dataset",
        "kitti",
        "--split",
        "train",
        "--mlflow-uri",
        "http://localhost:5000",
        "--source",
        "fixture",
        "--experiment",
        "apcl/track-c/smoke-drift-monitor",
    ]
    assert dm._parse_args(base).unpaired is False
    args = dm._parse_args([*base, "--unpaired"])
    assert args.unpaired is True

    ref = _rows("BASE", 1050, brightness=100.0, seqs=("0000", "0002"), seed=1, t0=1000.0)
    cur = _rows("INJ", 1050, brightness=30.0, seqs=("0009", "0010"), seed=2, t0=2000.0)
    cache = _FrameCache(pd.concat([ref, cur], ignore_index=True))
    args.window_rows, args.max_age_s = 1000, 1e9

    seen = {}
    monkeypatch.setattr(dm, "log_transition", lambda ev, **k: seen.update(ev=ev, **k) or "r" * 32)
    reg = CollectorRegistry()
    ev = dm.tick(cache, dm.DriftMetrics(registry=reg), dm.StateTracker(1), args, now=3000)
    assert ev is not None and ev.state == "drift" and ev.mode == "unpaired"
    assert seen["ev"].mode == "unpaired"
    assert reg.get_sample_value("apcl_drift_detected", {"column": "brightness"}) == 1.0


def test_tick_unpaired_empty_current_logs_cleanly_and_reports_unknown():
    import math

    reg = CollectorRegistry()
    m = dm.DriftMetrics(registry=reg)
    cache = _FrameCache(_rows("BASE", 1000, seqs=("0000",), t0=1000.0))
    ev = dm.tick(cache, m, dm.StateTracker(), _args(unpaired=True, window_rows=1000), now=3000)
    assert ev is not None and ev.state == "unknown" and ev.n_current == 0 and ev.mode == "unpaired"
    assert math.isnan(reg.get_sample_value("apcl_drift_pairing_coverage"))
    assert reg.get_sample_value("apcl_drift_eval_errors_total") == 0
    assert reg.get_sample_value("apcl_drift_state", {"state": "unknown"}) == 1.0


def _unpaired(brightness, blur=300.0):
    """Reference (brightness ~ N(100, 5), blur ~ N(300, 20)) vs another scene."""
    ref = _rows("BASE", 1000, seqs=("0000", "0009"))
    cur = _rows("CUR", 1000, brightness=brightness, t0=2000.0, seqs=("0005", "0011"), seed=1)
    cur["blur_score"] += blur - 300.0
    return dm.evaluate(
        pd.concat([ref, cur]), "BASE", window_rows=1000, max_age_s=1e9, now=3000, unpaired=True
    )


def test_unpaired_brightness_uses_the_approved_threshold():
    # shifts of 1 and 2 reference std: both above Evidently's 0.1, only the second above 1.632
    below, above = _unpaired(105.0), _unpaired(110.0)
    b = below.report.columns[0]
    assert (b.column, b.threshold) == ("brightness", 1.632) and 0.1 < b.score < 1.632
    assert below.state == "no_drift" and below.drifted_columns == []
    assert above.report.columns[0].score > 1.632
    assert above.state == "drift" and above.drifted_columns == ["brightness"]


def test_unpaired_blur_score_alerts_above_its_own_threshold():
    # shifts of 0.75 and 1.5 reference std around 1.104, brightness unchanged
    below, above = _unpaired(100.0, blur=315.0), _unpaired(100.0, blur=330.0)
    b = below.report.columns[1]
    assert (b.column, b.threshold) == ("blur_score", 1.104) and 0.1 < b.score < 1.104
    assert below.state == "no_drift" and below.drifted_columns == []
    assert above.state == "drift" and above.drifted_columns == ["blur_score"]
    reg = CollectorRegistry()
    dm.DriftMetrics(reg).update(above, now=3000)
    get = reg.get_sample_value
    assert get("apcl_drift_detected", {"column": "blur_score"}) == 1.0
    assert get("apcl_drift_detected", {"column": "brightness"}) == 0.0
    assert get("apcl_drift_threshold", {"column": "blur_score"}) == 1.104
    assert get("apcl_drift_threshold", {"column": "brightness"}) == 1.632
    assert get("apcl_drift_share") == 0.5


@pytest.mark.parametrize("alerting", [frozenset({"brightness"}), frozenset()])
def test_a_column_outside_the_alert_set_is_report_only(monkeypatch, alerting):
    import math

    monkeypatch.setattr(dm, "UNPAIRED_ALERT_COLUMNS", alerting)
    ev = _unpaired(100.0, blur=600.0)
    blur = ev.report.columns[1]
    assert blur.drifted and ev.state == "no_drift"
    reg = CollectorRegistry()
    dm.DriftMetrics(reg).update(ev, now=3000)
    get = reg.get_sample_value
    assert get("apcl_drift_detected", {"column": "blur_score"}) == 0.0
    assert get("apcl_drift_score", {"column": "blur_score"}) == pytest.approx(blur.score)
    assert math.isnan(get("apcl_drift_threshold", {"column": "blur_score"}))
    assert get("apcl_drift_share") == 0.0


def test_paired_mode_keeps_default_thresholds_and_blur_alert():
    ref = _rows("BASE", 1000)
    cur = _paired("CUR", ref)
    cur["blur_score"] *= 0.5
    ev = dm.evaluate(pd.concat([ref, cur]), "BASE", window_rows=1000, max_age_s=1e9, now=3000)
    assert [c.threshold for c in ev.report.columns] == [0.1, 0.1]
    assert ev.state == "drift" and ev.drifted_columns == ["blur_score"]
    reg = CollectorRegistry()
    dm.DriftMetrics(reg).update(ev, now=3000)
    assert reg.get_sample_value("apcl_drift_detected", {"column": "blur_score"}) == 1.0


def test_unpaired_transition_logs_alert_columns_and_threshold_source(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "src.platform.monitoring.drift.log_drift_to_mlflow",
        lambda report, **kw: seen.update(kw) or "run",
    )
    dm.log_transition(_unpaired(110.0, blur=600.0), reference_run_id="BASE", dataset="kitti",
                      split="train")
    params = seen["extra_params"]
    assert params["alert_columns"] == "blur_score,brightness"
    assert params["drifted_columns"] == "brightness,blur_score"
    for col, rid in dm.UNPAIRED_THRESHOLD_RUN_IDS.items():
        assert params[f"threshold_run_id.{col}"] == rid
    assert set(dm.UNPAIRED_THRESHOLD_RUN_IDS) == dm.UNPAIRED_ALERT_COLUMNS  # each has a source


def test_cli_unpaired_rejects_a_window_size_the_threshold_was_not_measured_at(capsys):
    base = ["--reference-run-id", "B", "--dataset", "kitti", "--split", "train",
            "--mlflow-uri", "http://127.0.0.1:5000", "--window-rows", "2000"]
    assert dm._parse_args(base).window_rows == 2000  # paired: allowed
    with pytest.raises(SystemExit):
        dm._parse_args([*base, "--unpaired"])
    assert "--window-rows 1000" in capsys.readouterr().err


def test_pictures_of_the_camera_stream_are_compared_and_count_as_one_run():
    ref = _rows("BASE", 1100, brightness=100.0, t0=1000.0)
    stream = _rows("CUR", 1100, brightness=30.0, t0=2000.0)
    stream["request_id"] = [f"stream-{i:032x}" for i in range(len(stream))]
    df = pd.concat([ref, stream], ignore_index=True)
    ev = dm.evaluate(df, "BASE", window_rows=1000, now=3000, max_age_s=1000, unpaired=True)
    assert ev.state == "drift" and ev.n_current == 1000 and ev.run_shares == {"stream": 1.0}
    assert dm.evaluate(df, "BASE", window_rows=1000, now=3000, max_age_s=1000).n_current == 0  # no frames to pair


def test_silver_cache_forgets_old_rows_but_not_the_reference():
    store = _CountingStore()
    a, b = _rows("BASE", 10, t0=1000.0), _rows("OLD", 10, t0=1000.0)
    store.put("inference-logs/dt=2026-12-20/part-p000-a.parquet", _parquet(pd.concat([a, b], ignore_index=True)))
    cache = dm.SilverCache(store)
    df = cache.rows(["2026-12-20"], lambda f: (f["timestamp"] >= 5000) | f["request_id"].str.startswith("BASE/", na=False))
    assert set(df["request_id"]) == set(a["request_id"])
    assert sum(map(len, cache._frames.values())) == len(a)
    assert len(cache.rows(["2026-12-20"], lambda f: f["timestamp"] >= 5000)) == 0
