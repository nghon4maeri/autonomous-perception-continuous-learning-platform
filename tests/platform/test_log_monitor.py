"""Task 3.4: log monitor — Parquet in Silver, idempotent by request_id/offsets, anomaly rules."""

from __future__ import annotations

import copy
import json

import pytest
from confluent_kafka import KafkaError, KafkaException

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from src.platform.monitoring.log_monitor_service import (  # noqa: E402
    AnomalyConfig,
    AnomalyDetector,
    LocalObjectStore,
    LogMonitor,
    LogRecord,
    object_key,
    read_logs,
    run_consumer,
)
from tests.contracts.test_kafka_schemas import GOOD  # noqa: E402

BASE = GOOD["apcl.inference.logs"]
DAY = 1797552000.0  # 2026-12-18T00:00:00Z


def _log(rid: str, *, ts: float = DAY + 60, **over) -> dict:
    msg = copy.deepcopy(BASE)
    msg.update(request_id=rid, timestamp=ts, **over)
    return msg


def _rec(offset: int, msg, partition: int = 0) -> LogRecord:
    value = msg if isinstance(msg, bytes) else json.dumps(msg).encode()
    return LogRecord(partition=partition, offset=offset, value=value)


def _monitor(tmp_path, **cfg):
    store = LocalObjectStore(tmp_path / "silver")
    return LogMonitor(store, AnomalyDetector(AnomalyConfig(**cfg))), store


# ------------------------------------------------------------------ keys / layout


def test_object_key_is_deterministic():
    assert object_key("inference-logs", "2026-12-18", 3, 10, 42) == (
        "inference-logs/dt=2026-12-18/part-p003-000000000010-000000000042.parquet"
    )


def test_batch_written_under_dt_partition(tmp_path):
    mon, store = _monitor(tmp_path)
    res = mon.process_batch([_rec(0, _log("a")), _rec(1, _log("b"))])
    assert res.written_keys == [object_key("inference-logs", "2026-12-18", 0, 0, 1)]
    assert res.rows == 2 and res.invalid == 0
    df = read_logs(store)
    assert sorted(df["request_id"]) == ["a", "b"]
    assert set(df["dt"]) == {"2026-12-18"}


def test_batch_spanning_midnight_splits_by_dt(tmp_path):
    mon, _ = _monitor(tmp_path)
    res = mon.process_batch([_rec(5, _log("late", ts=DAY - 1)), _rec(6, _log("early", ts=DAY + 1))])
    assert sorted(res.written_keys) == [
        "inference-logs/dt=2026-12-17/part-p000-000000000005-000000000005.parquet",
        "inference-logs/dt=2026-12-18/part-p000-000000000006-000000000006.parquet",
    ]


def test_separate_files_per_kafka_partition(tmp_path):
    mon, _ = _monitor(tmp_path)
    res = mon.process_batch([_rec(0, _log("a"), partition=0), _rec(0, _log("b"), partition=1)])
    assert len(res.written_keys) == 2


# ------------------------------------------------------------------ idempotency


def test_replayed_batch_overwrites_same_object(tmp_path):
    mon, store = _monitor(tmp_path)
    batch = [_rec(0, _log("a")), _rec(1, _log("b"))]
    k1 = mon.process_batch(batch).written_keys
    k2 = mon.process_batch(batch).written_keys  # rebalance: same offsets delivered again
    assert k1 == k2
    assert len(store.list("inference-logs/")) == 1
    assert len(read_logs(store)) == 2


def test_duplicate_request_id_dropped_in_batch_and_on_read(tmp_path):
    mon, store = _monitor(tmp_path)
    res = mon.process_batch([_rec(0, _log("a")), _rec(1, _log("a"))])
    assert res.rows == 1 and res.duplicates == 1
    # overlapping batch with different boundaries (other offsets) -> second file, read dedups
    mon.process_batch([_rec(1, _log("a")), _rec(2, _log("c"))])
    df = read_logs(store)
    assert sorted(df["request_id"]) == ["a", "c"]


def test_invalid_messages_counted_not_written(tmp_path):
    mon, store = _monitor(tmp_path)
    bad_schema = _log("x", status="weird")
    res = mon.process_batch([_rec(0, b"not json"), _rec(1, bad_schema), _rec(2, _log("ok"))])
    assert res.invalid == 2 and res.rows == 1
    assert list(read_logs(store)["request_id"]) == ["ok"]


def test_all_invalid_batch_writes_nothing(tmp_path):
    mon, store = _monitor(tmp_path)
    res = mon.process_batch([_rec(0, b"{}")])
    assert res.written_keys == [] and store.list("inference-logs/") == []


def test_read_logs_empty_store(tmp_path):
    assert read_logs(LocalObjectStore(tmp_path / "none")).empty


# ------------------------------------------------------------------ flattened columns


def test_row_columns_flatten_message(tmp_path):
    mon, store = _monitor(tmp_path)
    msg = _log("r", vlm_analysis={"model": "vlm", "scene_tags": ["night"], "hazard": True,
                                  "ood": False})
    msg["result_ref"] = {"sequence_id": "0017", "frame_id": "000003__L2"}
    mon.process_batch([_rec(7, msg, partition=2)])
    row = read_logs(store).iloc[0]
    assert row["brightness"] == pytest.approx(BASE["image_stats"]["brightness"])
    assert row["sequence_id"] == "0017" and row["frame_id"] == "000003__L2"
    assert row["loop_index"] == 2  # replay --loop data is identifiable for exclusion
    assert row["kafka_partition"] == 2 and row["kafka_offset"] == 7
    assert bool(row["vlm_hazard"]) is True and list(row["vlm_scene_tags"]) == ["night"]
    assert "vlm_hazard" in list(row["anomalies"])


def test_error_row_has_null_image_stats(tmp_path):
    mon, store = _monitor(tmp_path)
    mon.process_batch([_rec(0, _log("e", status="error", image_stats=None))])
    row = read_logs(store).iloc[0]
    assert pd.isna(row["brightness"]) and "status_error" in list(row["anomalies"])


# ------------------------------------------------------------------ anomaly rules


def _row(latency=10.0, status="ok", brightness=100.0, blur=300.0, model="m", hazard=None, ood=None):
    return {"model": model, "latency_ms": latency, "status": status, "brightness": brightness,
            "blur_score": blur, "vlm_hazard": hazard, "vlm_ood": ood}


def test_threshold_rules_off_by_default():
    det = AnomalyDetector(AnomalyConfig())
    assert det.flags(_row(latency=9999.0, brightness=1.0, blur=0.0)) == []


def test_threshold_rules_when_configured():
    det = AnomalyDetector(AnomalyConfig(latency_budget_ms=50.0, brightness_range=(20.0, 235.0),
                                        blur_min=50.0, mad_min_samples=10_000))
    assert det.flags(_row(latency=60.0, brightness=5.0, blur=10.0)) == [
        "latency_budget", "brightness", "blur"
    ]


def test_latency_spike_rolling_mad_per_model():
    det = AnomalyDetector(AnomalyConfig(mad_k=5.0, mad_window=50, mad_min_samples=20))
    for i in range(30):
        assert det.flags(_row(latency=40.0 + (i % 5))) == []
    assert "latency_spike" in det.flags(_row(latency=200.0))
    assert det.flags(_row(latency=200.0, model="other")) == []  # other model has no history


def test_vlm_flags():
    det = AnomalyDetector(AnomalyConfig())
    assert det.flags(_row(hazard=True, ood=True)) == ["vlm_hazard", "vlm_ood"]


@pytest.mark.parametrize("kw", [{"mad_k": 0}, {"mad_window": 1}, {"mad_min_samples": 1},
                                {"brightness_range": (200.0, 100.0)}])
def test_bad_config_rejected(kw):
    with pytest.raises(ValueError):
        AnomalyConfig(**kw)


# ------------------------------------------------------------------ consumer loop


class _KMsg:
    def __init__(self, partition, offset, value, err=None):
        self._p, self._o, self._v, self._e = partition, offset, value, err

    def partition(self):
        return self._p

    def offset(self):
        return self._o

    def value(self):
        return self._v

    def error(self):
        return self._e


class FakeConsumer:
    def __init__(self, batches):
        self.batches = list(batches)
        self.commits = 0

    def consume(self, num_messages, timeout):
        return self.batches.pop(0) if self.batches else []

    def commit(self, asynchronous=True):
        self.commits += 1


def test_run_consumer_commits_after_each_written_batch(tmp_path):
    mon, store = _monitor(tmp_path)
    batches = [
        [_KMsg(0, 0, json.dumps(_log("a")).encode()), _KMsg(0, 1, None, err=KafkaError(KafkaError._TRANSPORT))],
        [],
        [_KMsg(0, 2, json.dumps(_log("b")).encode())],
    ]
    consumer = FakeConsumer(batches)
    stats = run_consumer(consumer, mon, batch_size=10, batch_timeout_s=0.01, flush_rows=1,
                         max_polls=3)
    assert consumer.commits == 2
    assert stats.rows == 2 and stats.consumer_errors == 1
    assert sorted(read_logs(store)["request_id"]) == ["a", "b"]


def test_run_consumer_ends_without_the_right_to_read(tmp_path):
    """It would wait for ever otherwise. What it has not written is not committed."""
    refused = _KMsg(0, 1, None, err=KafkaError(KafkaError.TOPIC_AUTHORIZATION_FAILED))
    consumer = FakeConsumer([[_KMsg(0, 0, json.dumps(_log("a")).encode())], [refused]])
    with pytest.raises(KafkaException):
        run_consumer(consumer, _monitor(tmp_path)[0], batch_size=10, batch_timeout_s=0.01, max_polls=3)
    assert consumer.commits == 0


def test_run_consumer_does_not_commit_when_write_fails(tmp_path):
    class FailingStore(LocalObjectStore):
        def put(self, key, data):
            raise OSError("minio down")

    mon = LogMonitor(FailingStore(tmp_path / "s"), AnomalyDetector(AnomalyConfig()))
    consumer = FakeConsumer([[_KMsg(0, 0, json.dumps(_log("a")).encode())]])
    with pytest.raises(OSError):
        run_consumer(consumer, mon, batch_size=10, batch_timeout_s=0.01, max_polls=1)
    assert consumer.commits == 0  # at-least-once: the batch is re-delivered later


class _FakeS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket, Key, Body):  # noqa: N803 (boto3 names)
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):  # noqa: N803
        import io

        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def delete_object(self, Bucket, Key):  # noqa: N803
        self.objects.pop((Bucket, Key), None)

    def get_paginator(self, name):
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix):  # noqa: N803
                keys = [k for b, k in fake.objects if b == Bucket and k.startswith(Prefix)]
                yield {"Contents": [{"Key": k} for k in keys]}

        return _P()


def test_s3_store_round_trip_in_silver_bucket():
    from src.platform.monitoring.log_monitor_service import S3ObjectStore

    s3 = _FakeS3()
    store = S3ObjectStore(client=s3)
    mon = LogMonitor(store, AnomalyDetector(AnomalyConfig()))
    mon.process_batch([_rec(0, _log("a"))])
    assert {b for b, _ in s3.objects} == {"apcl-silver"}
    assert list(read_logs(store)["request_id"]) == ["a"]


def test_s3_store_compaction_deletes_inputs():
    from src.platform.monitoring.compaction import compact_dt
    from src.platform.monitoring.log_monitor_service import S3ObjectStore

    s3 = _FakeS3()
    store = S3ObjectStore(client=s3)
    mon = LogMonitor(store, AnomalyDetector(AnomalyConfig()))
    mon.process_batch([_rec(0, _log("a"))])
    mon.process_batch([_rec(1, _log("b"))])
    res = compact_dt(store, "2026-12-18", today="2026-12-19")
    assert [k for _, k in s3.objects] == res.outputs
    assert sorted(read_logs(store)["request_id"]) == ["a", "b"]


# ------------------------------------------------------------------ Prometheus metrics


def test_run_consumer_exports_metrics_only_after_commit(tmp_path):
    from prometheus_client import CollectorRegistry

    from src.platform.observability.metrics import LogMonitorMetrics

    reg = CollectorRegistry()
    metrics = LogMonitorMetrics(reg)
    mon, _ = _monitor(tmp_path, latency_budget_ms=1.0)  # every GOOD row (12.5 ms) is flagged
    batches = [[
        _KMsg(0, 0, json.dumps(_log("a")).encode()),
        _KMsg(0, 1, json.dumps(_log("a")).encode()),  # duplicate
        _KMsg(0, 2, b"not json"),
        _KMsg(0, 3, json.dumps(_log("b")).encode()),
    ]]
    run_consumer(FakeConsumer(batches), mon, batch_size=10, batch_timeout_s=0.01, flush_rows=1,
                 max_polls=1, metrics=metrics, wall_clock=lambda: 1234.0)
    get = reg.get_sample_value
    assert get("apcl_log_monitor_rows_total") == 2
    assert get("apcl_log_monitor_flags_total", {"flag": "latency_budget"}) == 2
    assert get("apcl_log_monitor_flagged_rows_total") == 2
    assert get("apcl_log_monitor_invalid_total") == 1
    assert get("apcl_log_monitor_duplicates_total") == 1
    assert get("apcl_log_monitor_flushes_total") == 1
    assert get("apcl_log_monitor_last_flush_timestamp_seconds") == 1234.0


def test_contact_to_kafka_is_exported_also_without_messages(tmp_path):
    from prometheus_client import CollectorRegistry

    from src.platform.ingestion.kafka_consumer import Contact
    from src.platform.observability.metrics import LogMonitorMetrics

    reg, contact = CollectorRegistry(), Contact()
    metrics, seen = LogMonitorMetrics(reg), []
    for state in ("INIT", "UP"):
        contact.settings["stats_cb"](json.dumps({"brokers": {"1": {"state": state}}}))
        run_consumer(FakeConsumer([]), _monitor(tmp_path)[0], batch_timeout_s=0.01, max_polls=1, metrics=metrics,
                     wall_clock=lambda: 1234.0, contact=contact)
        seen.append(reg.get_sample_value("apcl_log_monitor_kafka_contact_timestamp_seconds"))
    assert seen == [0, 1234.0]


def test_failed_write_does_not_count_metrics(tmp_path):
    from prometheus_client import CollectorRegistry

    from src.platform.observability.metrics import LogMonitorMetrics

    class FailingStore(LocalObjectStore):
        def put(self, key, data):
            raise OSError("minio down")

    reg = CollectorRegistry()
    mon = LogMonitor(FailingStore(tmp_path / "s"), AnomalyDetector(AnomalyConfig()))
    consumer = FakeConsumer([[_KMsg(0, 0, json.dumps(_log("a")).encode())]])
    with pytest.raises(OSError):
        run_consumer(consumer, mon, batch_size=10, batch_timeout_s=0.01, max_polls=1,
                     metrics=LogMonitorMetrics(reg))
    assert reg.get_sample_value("apcl_log_monitor_rows_total") == 0
    assert reg.get_sample_value("apcl_log_monitor_flushes_total") == 0


def test_failed_commit_does_not_count_metrics(tmp_path):
    from prometheus_client import CollectorRegistry

    from src.platform.observability.metrics import LogMonitorMetrics

    class CommitFails(FakeConsumer):
        def commit(self, asynchronous=True):
            raise RuntimeError("broker gone")

    reg = CollectorRegistry()
    mon, _ = _monitor(tmp_path)
    with pytest.raises(RuntimeError):
        run_consumer(CommitFails([[_KMsg(0, 0, json.dumps(_log("a")).encode())]]), mon,
                     batch_size=10, batch_timeout_s=0.01, max_polls=1,
                     metrics=LogMonitorMetrics(reg))
    assert reg.get_sample_value("apcl_log_monitor_rows_total") == 0


@pytest.mark.parametrize("code, goes_on", [(KafkaError._NO_OFFSET, True), (KafkaError.ILLEGAL_GENERATION, True), (KafkaError._TRANSPORT, False)])
def test_a_commit_after_another_copy_took_over_does_not_end_the_program(tmp_path, code, goes_on):
    from confluent_kafka import KafkaException

    class Moved(FakeConsumer):
        def commit(self, asynchronous=True):
            super().commit()
            if self.commits == 1:
                raise KafkaException(KafkaError(code))

    mon, store = _monitor(tmp_path)
    consumer = Moved([[_KMsg(0, i, json.dumps(_log(name)).encode())] for i, name in enumerate("ab")])
    run = lambda: run_consumer(consumer, mon, batch_size=10, batch_timeout_s=0.01, flush_rows=1, max_polls=2)  # noqa: E731
    if goes_on:
        assert run().rows == 1  # the first one is counted by the other copy
        assert sorted(read_logs(store)["request_id"]) == ["a", "b"]
    else:
        with pytest.raises(KafkaException):
            run()


def test_metrics_count_every_flag_of_a_row_and_precreate_known_flags(tmp_path):
    from prometheus_client import CollectorRegistry

    from src.platform.monitoring.log_monitor_service import KNOWN_FLAGS
    from src.platform.observability.metrics import LogMonitorMetrics

    reg = CollectorRegistry()
    metrics = LogMonitorMetrics(reg, flags=KNOWN_FLAGS)
    assert reg.get_sample_value("apcl_log_monitor_flags_total", {"flag": "latency_spike"}) == 0
    mon, _ = _monitor(tmp_path, latency_budget_ms=1.0)
    bad = _log("a", status="error")
    run_consumer(FakeConsumer([[_KMsg(0, 0, json.dumps(bad).encode())]]), mon, batch_size=10,
                 batch_timeout_s=0.01, max_polls=1, metrics=metrics)
    get = reg.get_sample_value
    flags = {f: get("apcl_log_monitor_flags_total", {"flag": f}) for f in KNOWN_FLAGS}
    assert sum(flags.values()) >= 2 and flags["status_error"] == 1
    assert get("apcl_log_monitor_flagged_rows_total") == 1


def test_a_broken_metrics_object_does_not_break_the_consumer(tmp_path):
    class Broken:
        def observe_flush(self, result, now):
            raise ValueError("bad label")

    mon, store = _monitor(tmp_path)
    consumer = FakeConsumer([[_KMsg(0, 0, json.dumps(_log("a")).encode())]])
    stats = run_consumer(consumer, mon, batch_size=10, batch_timeout_s=0.01, max_polls=1,
                         metrics=Broken())
    assert consumer.commits == 1 and stats.rows == 1


def test_log_monitor_metrics_are_served_over_http():
    import urllib.request

    from prometheus_client import start_http_server

    from src.platform.observability.metrics import LogMonitorMetrics

    metrics = LogMonitorMetrics(flags=("latency_spike",))
    server, thread = start_http_server(0, addr="127.0.0.1", registry=metrics.registry)
    try:
        port = server.server_address[1]
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    text = body.decode()
    assert 'apcl_log_monitor_flags_total{flag="latency_spike"} 0.0' in text
    assert "apcl_log_monitor_rows_total 0.0" in text


def test_unread_logs_are_exported():
    from src.platform.ingestion.kafka_consumer import Contact

    contact = Contact()
    partitions = {
        "0": {"fetch_state": "active", "hi_offset": 100, "app_offset": 40, "committed_offset": 10, "lo_offset": 0},
        "1": {"fetch_state": "active", "hi_offset": 100, "app_offset": -1001, "committed_offset": 90, "lo_offset": 0},
        "2": {"fetch_state": "active", "hi_offset": 50, "app_offset": -1001, "committed_offset": -1001, "lo_offset": 20},  # new group
        "3": {"fetch_state": "none", "hi_offset": 1000, "app_offset": 1},  # read by another copy
        "-1": {"fetch_state": "none", "hi_offset": -1001},
        "4": {"fetch_state": "active", "hi_offset": -1001},
    }
    contact.settings["stats_cb"](json.dumps({"brokers": {"1": {"state": "UP"}}, "topics": {"t": {"partitions": partitions}}}))
    assert contact.unread == 60 + 10 + 30


def test_a_stop_stores_what_was_read(tmp_path):
    mon, store = _monitor(tmp_path)[:2]
    asked = iter([False, True])
    stats = run_consumer(FakeConsumer([[_KMsg(0, 0, json.dumps(_log("a")).encode())]]), mon, batch_timeout_s=0.01, flush_age_s=1e9, stopping=lambda: next(asked))
    assert stats.rows == 1 and stats.batches == 1
