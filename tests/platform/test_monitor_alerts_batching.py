"""latency_spike floor + calibrated k, rate-based Slack alerts, flush batching, dt compaction."""

from __future__ import annotations

import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from src.platform.monitoring.compaction import compact_dt  # noqa: E402
from src.platform.monitoring.compaction import main as compact_main  # noqa: E402
from src.platform.monitoring.log_monitor_service import (  # noqa: E402
    DEFAULT_LATENCY_FLOOR_MS,
    DEFAULT_MAD_K,
    AnomalyConfig,
    AnomalyDetector,
    LocalObjectStore,
    LogMonitor,
    read_logs,
    run_consumer,
)
from src.platform.monitoring.rate_alert import RateAlertConfig, RateAlerter  # noqa: E402
from tests.platform.test_log_monitor import DAY, FakeConsumer, _KMsg, _log, _rec  # noqa: E402

DT = "2026-12-18"  # DAY


# ------------------------------------------------------------------ latency_spike


def _row(latency, model="m"):
    return {"model": model, "latency_ms": latency, "status": "ok"}


def test_defaults_are_the_calibrated_values():
    c = AnomalyConfig()
    assert c.mad_k == DEFAULT_MAD_K == 40.0
    assert c.latency_floor_ms == DEFAULT_LATENCY_FLOOR_MS == 100.0


def test_floor_suppresses_spikes_within_budget():
    det = AnomalyDetector(AnomalyConfig(mad_k=5.0, mad_min_samples=20, latency_floor_ms=100.0))
    for _ in range(30):
        det.flags(_row(30.0))
    assert det.flags(_row(90.0)) == []  # far above median + k*MAD, but within the floor
    assert det.flags(_row(150.0)) == ["latency_spike"]


def test_floor_can_be_disabled():
    det = AnomalyDetector(AnomalyConfig(mad_k=5.0, mad_min_samples=20, latency_floor_ms=None))
    for _ in range(30):
        det.flags(_row(30.0))
    assert det.flags(_row(90.0)) == ["latency_spike"]


def test_negative_floor_rejected():
    with pytest.raises(ValueError):
        AnomalyConfig(latency_floor_ms=-1.0)


# ------------------------------------------------------------------ rate alerts


class FakeNotifier:
    def __init__(self, fail=False):
        self.sent: list[tuple[str, str, dict]] = []
        self.fail = fail

    def send(self, title, *, severity="info", details=None, link=None):
        if self.fail:
            raise RuntimeError("slack down")
        self.sent.append((title, severity, details))
        return True


def _feed(alerter, start, n, flagged_every=None, step=0.1):
    for i in range(n):
        flags = ["latency_spike"] if flagged_every and i % flagged_every == 0 else []
        alerter.observe(start + i * step, flags)


def test_alert_fires_at_rate_threshold_with_enough_requests():
    n = FakeNotifier()
    a = RateAlerter(n, RateAlertConfig(window_s=300, max_rate=0.05, min_requests=200))
    _feed(a, DAY, 400, flagged_every=10)  # 10%
    assert a.check() == "alert"
    assert n.sent[0][1] == "warning" and n.sent[0][2]["requests"] == 400


def test_no_alert_below_rate_or_below_min_requests():
    n = FakeNotifier()
    a = RateAlerter(n, RateAlertConfig(min_requests=200))
    _feed(a, DAY, 100, flagged_every=2)  # 50% but only 100 requests
    assert a.check() is None
    b = RateAlerter(n, RateAlertConfig(min_requests=200))
    _feed(b, DAY, 1000, flagged_every=50)  # 2%
    assert b.check() is None and n.sent == []


def test_single_flag_never_alerts():
    n = FakeNotifier()
    a = RateAlerter(n, RateAlertConfig(min_requests=1, max_rate=0.05))
    _feed(a, DAY, 1000)
    a.observe(DAY + 101, ["latency_spike"])
    assert a.check() is None and n.sent == []


def test_cooldown_then_resolved():
    n = FakeNotifier()
    a = RateAlerter(n, RateAlertConfig(window_s=60, min_requests=50, cooldown_s=900))
    _feed(a, DAY, 100, flagged_every=5)
    assert a.check() == "alert"
    _feed(a, DAY + 20, 100, flagged_every=5)
    assert a.check() is None  # still breaching, in cooldown
    _feed(a, DAY + 200, 1000, step=0.05)  # clean traffic; old events leave the window
    assert a.check() == "resolved"
    assert [s for _, s, _ in n.sent] == ["warning", "info"]


def test_window_evicts_old_events():
    a = RateAlerter(None, RateAlertConfig(window_s=10))
    _feed(a, DAY, 100, flagged_every=1, step=0.1)
    _feed(a, DAY + 100, 5)
    assert a.window() == (5, 0)


def test_notifier_failure_does_not_raise():
    a = RateAlerter(FakeNotifier(fail=True), RateAlertConfig(min_requests=10))
    _feed(a, DAY, 20, flagged_every=1)
    assert a.check() == "alert"


def test_monitor_feeds_alerter(tmp_path):
    n = FakeNotifier()
    det = AnomalyDetector(AnomalyConfig(mad_min_samples=10_000))
    msgs = [_log(f"r{i}", status="error", image_stats=None) for i in range(3)]
    spike = RateAlerter(n, RateAlertConfig(min_requests=3))
    LogMonitor(LocalObjectStore(tmp_path / "a"), det, alerter=spike).process_batch(
        [_rec(i, m) for i, m in enumerate(msgs)])
    assert spike.window() == (3, 0) and n.sent == []  # status_error is not this alert's flag
    err = RateAlerter(n, RateAlertConfig(flag="status_error", min_requests=3))
    LogMonitor(LocalObjectStore(tmp_path / "b"), det, alerter=err).process_batch(
        [_rec(i, m) for i, m in enumerate(msgs)])
    assert err.alerts_sent == 1 and len(n.sent) == 1


@pytest.mark.parametrize("kw", [{"window_s": 0}, {"max_rate": 0}, {"max_rate": 1.5},
                                {"min_requests": 0}, {"cooldown_s": -1}])
def test_bad_alert_config(kw):
    with pytest.raises(ValueError):
        RateAlertConfig(**kw)


# ------------------------------------------------------------------ flush batching


def _msgs(start, n):
    return [_KMsg(0, start + i, json.dumps(_log(f"r{start + i}")).encode()) for i in range(n)]


def _mon(tmp_path):
    store = LocalObjectStore(tmp_path / "silver")
    return LogMonitor(store, AnomalyDetector(AnomalyConfig())), store


def test_flush_by_row_count(tmp_path):
    mon, store = _mon(tmp_path)
    consumer = FakeConsumer([_msgs(0, 3), _msgs(3, 3), _msgs(6, 3)])
    stats = run_consumer(consumer, mon, flush_rows=5, flush_age_s=1e9, max_polls=3,
                         clock=lambda: 0.0)
    assert consumer.commits == 2  # after poll 2 (6 pending), then the final flush (3)
    assert stats.rows == 9 and len(read_logs(store)) == 9


def test_flush_by_age(tmp_path):
    mon, _store = _mon(tmp_path)
    times = iter([0.0, 10.0, 30.0, 61.0, 61.0, 61.0])
    consumer = FakeConsumer([_msgs(0, 1), _msgs(1, 1), [], []])
    run_consumer(consumer, mon, flush_rows=10_000, flush_age_s=60.0, max_polls=4,
                 clock=lambda: next(times))
    assert consumer.commits == 1


def test_pending_not_committed_when_write_fails(tmp_path):
    class Failing(LocalObjectStore):
        def put(self, key, data):
            raise OSError("down")

    mon = LogMonitor(Failing(tmp_path / "s"), AnomalyDetector(AnomalyConfig()))
    consumer = FakeConsumer([_msgs(0, 3)])
    with pytest.raises(OSError):
        run_consumer(consumer, mon, flush_rows=2, max_polls=1)
    assert consumer.commits == 0


def test_bad_flush_args(tmp_path):
    mon, _ = _mon(tmp_path)
    with pytest.raises(ValueError):
        run_consumer(FakeConsumer([]), mon, flush_rows=0, max_polls=1)


# ------------------------------------------------------------------ compaction


def _small_files(tmp_path, n_batches=4, per=5, dup_last=True):
    mon, store = _mon(tmp_path)
    off = 0
    for b in range(n_batches):
        mon.process_batch([_rec(off + i, _log(f"r{off + i}"), partition=b % 2) for i in range(per)])
        off += per
    if dup_last:  # a re-delivered record written again later with a higher offset
        mon.process_batch([_rec(999, _log("r0"), partition=0)])
    return store


def test_compaction_merges_dedups_and_deletes_inputs(tmp_path):
    store = _small_files(tmp_path)
    before = read_logs(store)
    assert len(store.list(f"inference-logs/dt={DT}/")) == 5
    res = compact_dt(store, DT, today="2026-12-19")
    assert res.rows_in == 21 and res.rows_out == 20 and res.duplicates_dropped == 1
    assert store.list(f"inference-logs/dt={DT}/") == res.outputs and len(res.outputs) == 1
    after = read_logs(store)
    cols = ["request_id", "kafka_partition", "kafka_offset"]
    pd.testing.assert_frame_equal(
        before[cols].sort_values("request_id").reset_index(drop=True),
        after[cols].sort_values("request_id").reset_index(drop=True),
    )
    assert after.loc[after.request_id == "r0", "kafka_offset"].item() == 0  # lowest kept


def test_compaction_is_rerunnable_and_chunks(tmp_path):
    store = _small_files(tmp_path, dup_last=False)
    res = compact_dt(store, DT, today="2026-12-19", max_rows_per_file=6)
    assert len(res.outputs) == 4 and res.rows_out == 20
    assert compact_dt(store, DT, today="2026-12-19", max_rows_per_file=6).rows_out == 20
    assert len(read_logs(store)) == 20
    one = compact_dt(store, DT, today="2026-12-19")
    assert len(one.outputs) == 1
    assert compact_dt(store, DT, today="2026-12-19").outputs == []  # single file: no-op


def test_compaction_refuses_open_partition(tmp_path):
    store = _small_files(tmp_path)
    with pytest.raises(ValueError, match="today"):
        compact_dt(store, DT, today=DT)
    assert compact_dt(store, DT, today=DT, force=True).rows_out == 20


def test_compaction_keeps_inputs_when_verification_fails(tmp_path):
    store = _small_files(tmp_path)
    first = store.list(f"inference-logs/dt={DT}/")[0]
    wrong = store.get(first)  # 5 rows instead of 20

    class Corrupting(LocalObjectStore):
        def put(self, key, data):
            super().put(key, wrong if "compacted-" in key else data)

    with pytest.raises(RuntimeError, match="verification"):
        compact_dt(Corrupting(store.root), DT, today="2026-12-19")
    assert first in store.list(f"inference-logs/dt={DT}/")
    assert len(read_logs(store)) == 20  # nothing lost


def test_compaction_cli(tmp_path, capsys):
    _small_files(tmp_path)
    assert compact_main(["--store", f"local:{tmp_path / 'silver'}", "--dt", DT]) == 0
    assert "inputs=5 outputs=1 rows_in=21 rows_out=20" in capsys.readouterr().out
    assert compact_main(["--store", f"local:{tmp_path}", "--dt", "2026-13-01"]) == 2
    assert compact_main(["--store", f"local:{tmp_path}", "--dt", "2999-01-01"]) == 2
