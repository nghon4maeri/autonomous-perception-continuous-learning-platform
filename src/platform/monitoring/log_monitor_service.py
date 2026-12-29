"""Log monitor (task 3.4): apcl.inference.logs -> Parquet in Silver, plus anomaly flags.

Flow per micro-batch (consumer group ``apcl-log-monitor``, at-least-once):

1. Parse + validate every record against ``apcl.inference.logs`` (invalid -> counted, skipped).
2. Drop duplicate ``request_id`` inside the batch (first occurrence wins).
3. Flatten to rows, add anomaly flags (``AnomalyDetector``), ``loop_index`` (from the replay
   ``__L<k>`` frame suffix) and the Kafka partition/offset.
   Micro-batches are accumulated across polls and flushed when ``flush_rows`` rows are pending
   or the oldest pending record is ``flush_age_s`` old (defaults 10 000 rows / 60 s, reasons
   at ``FLUSH_ROWS``); ``compaction.py`` later merges a finished dt into few large files.
4. Write one Parquet object per ``(dt, kafka partition)``:
   ``<prefix>/dt=YYYY-MM-DD/part-p<partition>-<first offset>-<last offset>.parquet``
   (``dt`` = UTC date of the message timestamp). The name depends only on the offsets, so a
   batch re-delivered after a rebalance overwrites the SAME object (idempotency layer 1).
5. Commit offsets only after the write succeeded.

Batches re-delivered with different boundaries can still overlap; ``read_logs`` drops
duplicate ``request_id`` on read (layer 2). Log rows are not ``SensorFrame``s:
``validate_sensor_frame`` applies later, before anything reaches Gold. Bronze is not touched.

CLI::

    python -m src.platform.monitoring.log_monitor_service --store local:/tmp/silver
    python -m src.platform.monitoring.log_monitor_service --store s3   # apcl-silver on MinIO
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import signal
import statistics
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.platform.ingestion.kafka_consumer import Contact
from src.platform.ingestion.kafka_login import kafka_login, stop_if_refused
from src.platform.ingestion.kafka_producer import TOPICS
from src.platform.ingestion.replay_producer import parse_loop_frame_id
from src.platform.ingestion.schemas import MessageSchemaError, validate_message

logger = logging.getLogger(__name__)

PREFIX = "inference-logs"
GROUP_ID = "apcl-log-monitor"
_MAD_SCALE = 1.4826  # MAD -> standard deviation for normal data

# latency_spike k, calibrated on the S2 E2E run (2026-12-19, 4760 requests, two identical
# replay passes, nothing injected): k=5 flagged 13.45%, k=35 0.99% (pass 0: 1.01%), k=40 0.84%
# (pass 0 0.88%, pass 1 0.80%). 40 is the smallest tested k with both passes <= 1%. The
# latency is tight (1.4826*MAD = 0.78 ms around a 29.2 ms median) with a long CPU-contention
# tail, which is why k is large. Re-calibrate when the serving path changes (GPU, KServe).
DEFAULT_MAD_K = 40.0
# Absolute floor for latency_spike: a request is never a "spike" while within budget.
# There is no budget yet for yolo11n or for gateway latency on CPU, so the floor is the
# CPU-fallback inference hard limit (100 ms), which is also the
# p99 alert and the GatewayP99LatencyHigh rule. These two constants are only the dataclass
# defaults; the CLI takes k and floor per deployment from configs/monitoring/latency_spike.yaml
# (latency_profile.py), default deployment gateway-cpu = the same values.
DEFAULT_LATENCY_FLOOR_MS = 100.0
# Flush policy: 60 s bounds Silver staleness and the rate-alert delay to one minute while
# keeping files at hundreds of rows per partition at the measured ~28 req/s (vs ~6 rows with
# the old 1 s polls: 820 files for 4760 rows). 10 000 rows caps memory (~10 MB of decoded
# rows) and the re-delivery after a crash. Files per dt are merged later by compaction.
FLUSH_ROWS = 10_000
FLUSH_AGE_S = 60.0
# every flag AnomalyDetector.flags can emit (pre-created as Prometheus series)
KNOWN_FLAGS = (
    "status_error",
    "latency_budget",
    "latency_spike",
    "brightness",
    "blur",
    "vlm_hazard",
    "vlm_ood",
)

COLUMNS = [
    "request_id",
    "timestamp",
    "dt",
    "model",
    "model_version",
    "latency_ms",
    "status",
    "object_uri",
    "width",
    "height",
    "brightness",
    "blur_score",
    "sequence_id",
    "frame_id",
    "loop_index",
    "vlm_model",
    "vlm_scene_tags",
    "vlm_hazard",
    "vlm_ood",
    "kafka_partition",
    "kafka_offset",
    "anomalies",
]


# --------------------------------------------------------------------------- object stores


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def list(self, prefix: str) -> list[str]: ...
    def delete(self, key: str) -> None: ...  # used only by compaction, after a verified merge


class LocalObjectStore:
    """Directory-backed store (dev, tests). ``put`` overwrites."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"key escapes the store root: {key!r}")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)  # atomic: readers never see a half-written file

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        if not self.root.is_dir():
            return []
        keys = (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix) and not k.endswith(".tmp"))


class S3ObjectStore:
    """S3 bucket ``apcl-silver``, signed as the ``silver`` identity (``minio_client``)."""

    def __init__(self, bucket: str = "apcl-silver", client: Any = None) -> None:
        if client is None:
            from src.platform.storage.minio_client import get_client

            client = get_client("silver")
        self.bucket = bucket
        self.client = client

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        for page in self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return sorted(keys)


# --------------------------------------------------------------------------- anomaly rules


@dataclass(frozen=True)
class AnomalyConfig:
    """Rule parameters. Threshold rules are OFF (None) until reference data exists.

    - ``latency_budget_ms``: flag ``latency_budget`` above it.
    - rolling ``latency_spike`` per model: flag when latency > median + k * 1.4826 * MAD of the
      previous ``mad_window`` values (needs ``mad_min_samples`` first) AND latency >
      ``latency_floor_ms`` (None = no floor). Defaults: ``DEFAULT_MAD_K``,
      ``DEFAULT_LATENCY_FLOOR_MS``.
    - ``brightness_range`` (lo, hi) and ``blur_min``: image-quality rules.
    """

    latency_budget_ms: float | None = None
    mad_k: float = DEFAULT_MAD_K
    latency_floor_ms: float | None = DEFAULT_LATENCY_FLOOR_MS
    mad_window: int = 200
    mad_min_samples: int = 30
    brightness_range: tuple[float, float] | None = None
    blur_min: float | None = None

    def __post_init__(self) -> None:
        if not self.mad_k > 0:
            raise ValueError("mad_k must be > 0")
        if self.latency_floor_ms is not None and not self.latency_floor_ms >= 0:
            raise ValueError("latency_floor_ms must be >= 0")
        if self.mad_window < 2 or self.mad_min_samples < 2:
            raise ValueError("mad_window and mad_min_samples must be >= 2")
        if self.brightness_range is not None and not (
            self.brightness_range[0] < self.brightness_range[1]
        ):
            raise ValueError("brightness_range must be (lo, hi) with lo < hi")


class AnomalyDetector:
    """Unlabelled per-row flags; used to pick samples for human review, never as labels."""

    def __init__(self, config: AnomalyConfig) -> None:
        self.config = config
        self._latency: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=config.mad_window)
        )

    def flags(self, row: dict[str, Any]) -> list[str]:
        c, out = self.config, []
        if row.get("status") != "ok":
            out.append("status_error")
        latency = row.get("latency_ms")
        if latency is not None:
            if c.latency_budget_ms is not None and latency > c.latency_budget_ms:
                out.append("latency_budget")
            hist = self._latency[str(row.get("model"))]
            if len(hist) >= c.mad_min_samples:
                med = statistics.median(hist)
                mad = statistics.median(abs(x - med) for x in hist)
                threshold = med + c.mad_k * max(_MAD_SCALE * mad, 1e-6)
                if c.latency_floor_ms is not None:
                    threshold = max(threshold, c.latency_floor_ms)
                if latency > threshold:
                    out.append("latency_spike")
            hist.append(float(latency))
        b = row.get("brightness")
        if (
            c.brightness_range is not None
            and b is not None
            and not (c.brightness_range[0] <= b <= c.brightness_range[1])
        ):
            out.append("brightness")
        blur = row.get("blur_score")
        if c.blur_min is not None and blur is not None and blur < c.blur_min:
            out.append("blur")
        if row.get("vlm_hazard"):
            out.append("vlm_hazard")
        if row.get("vlm_ood"):
            out.append("vlm_ood")
        return out


# --------------------------------------------------------------------------- monitor


@dataclass(frozen=True)
class LogRecord:
    partition: int
    offset: int
    value: bytes


@dataclass
class BatchResult:
    written_keys: list[str] = field(default_factory=list)
    rows: int = 0
    invalid: int = 0
    duplicates: int = 0
    anomalies: int = 0
    flag_counts: dict[str, int] = field(default_factory=dict)


def object_key(prefix: str, dt: str, partition: int, first: int, last: int) -> str:
    return f"{prefix}/dt={dt}/part-p{partition:03d}-{first:012d}-{last:012d}.parquet"


def _flatten(msg: dict[str, Any], rec: LogRecord) -> dict[str, Any]:
    stats = msg.get("image_stats") or {}
    vlm = msg.get("vlm_analysis") or {}
    ref = msg["result_ref"]
    return {
        "request_id": msg["request_id"],
        "timestamp": float(msg["timestamp"]),
        "dt": datetime.fromtimestamp(float(msg["timestamp"]), UTC).strftime("%Y-%m-%d"),
        "model": msg["model"],
        "model_version": msg["model_version"],
        "latency_ms": float(msg["latency_ms"]),
        "status": msg["status"],
        "object_uri": msg.get("object_uri"),
        "width": stats.get("width"),
        "height": stats.get("height"),
        "brightness": stats.get("brightness"),
        "blur_score": stats.get("blur_score"),
        "sequence_id": ref["sequence_id"],
        "frame_id": ref["frame_id"],
        "loop_index": parse_loop_frame_id(ref["frame_id"])[1],
        "vlm_model": vlm.get("model"),
        "vlm_scene_tags": list(vlm.get("scene_tags", [])) if vlm else None,
        "vlm_hazard": vlm.get("hazard"),
        "vlm_ood": vlm.get("ood"),
        "kafka_partition": rec.partition,
        "kafka_offset": rec.offset,
    }


def _to_parquet(rows: list[dict[str, Any]]) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("request_id", pa.string()),
            ("timestamp", pa.float64()),
            ("dt", pa.string()),
            ("model", pa.string()),
            ("model_version", pa.string()),
            ("latency_ms", pa.float64()),
            ("status", pa.string()),
            ("object_uri", pa.string()),
            ("width", pa.int32()),
            ("height", pa.int32()),
            ("brightness", pa.float64()),
            ("blur_score", pa.float64()),
            ("sequence_id", pa.string()),
            ("frame_id", pa.string()),
            ("loop_index", pa.int32()),
            ("vlm_model", pa.string()),
            ("vlm_scene_tags", pa.list_(pa.string())),
            ("vlm_hazard", pa.bool_()),
            ("vlm_ood", pa.bool_()),
            ("kafka_partition", pa.int32()),
            ("kafka_offset", pa.int64()),
            ("anomalies", pa.list_(pa.string())),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


class LogMonitor:
    """``alerter`` (optional ``RateAlerter``) sees every row's flags; per-request flags are only
    stored and logged at DEBUG, Slack is driven by the flag RATE (``rate_alert.py``)."""

    def __init__(
        self,
        store: ObjectStore,
        anomaly: AnomalyDetector,
        prefix: str = PREFIX,
        alerter: Any = None,
    ) -> None:
        self.store = store
        self.anomaly = anomaly
        self.prefix = prefix
        self.alerter = alerter

    def process_batch(self, records: Sequence[LogRecord]) -> BatchResult:
        """Validate, dedup, flag and write one micro-batch. Raises if a write fails."""
        res = BatchResult()
        seen: set[str] = set()
        groups: dict[tuple[str, int], list[tuple[LogRecord, dict[str, Any]]]] = defaultdict(list)
        for rec in records:
            try:
                msg = json.loads(rec.value)
                if not isinstance(msg, dict):
                    raise MessageSchemaError("not a JSON object")
                validate_message(TOPICS["logs"], msg)
            except (ValueError, TypeError) as exc:  # JSONDecodeError and MessageSchemaError
                res.invalid += 1
                logger.warning("invalid log record p%d@%d: %s", rec.partition, rec.offset, exc)
                continue
            if msg["request_id"] in seen:
                res.duplicates += 1
                continue
            seen.add(msg["request_id"])
            row = _flatten(msg, rec)
            row["anomalies"] = self.anomaly.flags(row)
            res.anomalies += bool(row["anomalies"])
            for flag in row["anomalies"]:
                res.flag_counts[flag] = res.flag_counts.get(flag, 0) + 1
            if row["anomalies"]:
                logger.debug("flags %s for %s", row["anomalies"], row["request_id"])
            if self.alerter is not None:
                self.alerter.observe(row["timestamp"], row["anomalies"], row["object_uri"])
            groups[(row["dt"], rec.partition)].append((rec, row))

        for (dt, partition), items in sorted(groups.items()):
            offsets = [r.offset for r, _ in items]
            key = object_key(self.prefix, dt, partition, min(offsets), max(offsets))
            self.store.put(key, _to_parquet([row for _, row in items]))
            res.written_keys.append(key)
            res.rows += len(items)
        if self.alerter is not None:
            self.alerter.check()  # after the write: an alert never precedes the stored evidence
        return res


def read_logs(store: ObjectStore, prefix: str = PREFIX):
    """All stored rows as a DataFrame, duplicate ``request_id`` dropped (lowest offset kept)."""
    import pandas as pd
    import pyarrow.parquet as pq

    frames = [
        pq.read_table(io.BytesIO(store.get(k))).to_pandas()
        for k in store.list(prefix + "/")
        if k.endswith(".parquet")
    ]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["kafka_partition", "kafka_offset"], kind="stable")
    return df.drop_duplicates("request_id", keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------- consumer loop


@dataclass
class RunStats:
    batches: int = 0
    rows: int = 0
    invalid: int = 0
    duplicates: int = 0
    anomalies: int = 0
    consumer_errors: int = 0


def _partitions_moved(exc: Exception) -> bool:
    """Whether a commit failed only because another copy of the program has taken over the partitions."""
    from confluent_kafka import KafkaError, KafkaException

    moved = (KafkaError._NO_OFFSET, KafkaError.ILLEGAL_GENERATION, KafkaError.REBALANCE_IN_PROGRESS, KafkaError.UNKNOWN_MEMBER_ID)
    return isinstance(exc, KafkaException) and bool(exc.args) and isinstance(exc.args[0], KafkaError) and exc.args[0].code() in moved


def run_consumer(
    consumer: Any,
    monitor: LogMonitor,
    *,
    batch_size: int = 500,
    batch_timeout_s: float = 1.0,
    flush_rows: int = FLUSH_ROWS,
    flush_age_s: float = FLUSH_AGE_S,
    max_polls: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    metrics: Any = None,
    wall_clock: Callable[[], float] = time.time,
    contact: Contact | None = None,
    stopping: Callable[[], bool] = lambda: False,
) -> RunStats:
    """Poll ``consumer`` (confluent_kafka.Consumer-like: consume/commit), accumulate records and
    flush (write + commit) when ``flush_rows`` are pending or the oldest pending record is
    ``flush_age_s`` old; pending records are flushed when ``max_polls`` or ``stopping`` ends the loop.
    ``batch_size``/``batch_timeout_s`` are per poll. A failing write propagates without
    committing, so the pending records are re-delivered (at-least-once). ``metrics``
    (``LogMonitorMetrics``) counts a batch only after its commit. ``contact`` tells whether Kafka is
    reachable, for the metrics."""
    if flush_rows < 1 or flush_age_s < 0:
        raise ValueError("flush_rows must be >= 1 and flush_age_s >= 0")
    stats = RunStats()
    pending: list[LogRecord] = []
    first_at: float | None = None

    def flush() -> None:
        nonlocal pending, first_at
        res = monitor.process_batch(pending)
        try:
            consumer.commit(asynchronous=False)
        except Exception as exc:
            if not _partitions_moved(exc):
                raise
            # The other copy reads, stores and counts these records again; read_logs drops the second ones.
            logger.warning("not committed, another copy has taken over: %s", exc)
            pending, first_at = [], None
            return
        if metrics is not None:
            try:  # telemetry never breaks the write/commit flow
                metrics.observe_flush(res, wall_clock())
            except Exception:
                logger.exception("metrics update failed")
        stats.batches += 1
        stats.rows += res.rows
        stats.invalid += res.invalid
        stats.duplicates += res.duplicates
        stats.anomalies += res.anomalies
        logger.info(
            "flushed %d records -> %d rows, %d objects, %d flagged",
            len(pending),
            res.rows,
            len(res.written_keys),
            res.anomalies,
        )
        pending, first_at = [], None

    polls = 0
    while (max_polls is None or polls < max_polls) and not stopping():
        polls += 1
        msgs = consumer.consume(num_messages=batch_size, timeout=batch_timeout_s)
        if metrics is not None and contact is not None and contact.connected:
            metrics.kafka_contact.set(wall_clock())
            metrics.unread.set(contact.unread)
        for m in msgs:
            if m.error():
                stop_if_refused(m.error())
                stats.consumer_errors += 1
                logger.error("kafka consumer error: %s", m.error())
                continue
            if first_at is None:
                first_at = clock()
            pending.append(LogRecord(m.partition(), m.offset(), m.value()))
        if pending and (len(pending) >= flush_rows or clock() - first_at >= flush_age_s):
            flush()
    if pending:
        flush()
    return stats


def resolve_latency_spike(
    deployment: str | None,
    config: str | None,
    mad_k: float | None = None,
    floor_ms: float | None = None,
) -> tuple[float, float | None]:
    """(k, floor) for latency_spike: explicit values win, the rest comes from the deployment
    profile (``latency_profile.py``). A negative explicit floor disables it (None)."""
    from src.platform.monitoring.latency_profile import load_latency_profile

    prof = load_latency_profile(deployment, config)
    k = prof.mad_k if mad_k is None else mad_k
    floor = prof.latency_floor_ms if floor_ms is None else (None if floor_ms < 0 else floor_ms)
    logger.info(
        "latency_spike: deployment=%s k=%s floor_ms=%s (%s%s)",
        prof.deployment,
        k,
        floor,
        prof.source,
        ", CLI override" if mad_k is not None or floor_ms is not None else "",
    )
    return k, floor


def _alert_pictures() -> Callable[[str, Sequence[str]], bytes | None] | None:
    try:
        from src.platform.observability.alert_images import AlertImages

        return AlertImages.from_env().for_sample
    except Exception as exc:  # e.g. no secret for the pictures: alerts then go out as text
        logger.warning("rate alerts go out without pictures: %s", exc)
        return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="apcl.inference.logs -> Parquet (Silver) + anomalies")
    p.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    p.add_argument("--group", default=GROUP_ID)
    p.add_argument("--store", default="s3", help="'s3' (apcl-silver on MinIO) or 'local:<dir>'")
    p.add_argument("--batch-size", type=int, default=500, help="max records per poll")
    p.add_argument("--batch-timeout", type=float, default=1.0, help="poll timeout (s)")
    p.add_argument("--flush-rows", type=int, default=FLUSH_ROWS)
    p.add_argument("--flush-age", type=float, default=FLUSH_AGE_S, help="seconds")
    p.add_argument("--latency-budget-ms", type=float, default=None)
    p.add_argument(
        "--deployment",
        default=None,
        help="latency_spike profile (configs/monitoring/latency_spike.yaml); "
        "default $APCL_DEPLOYMENT or the file's default (gateway-cpu)",
    )
    p.add_argument(
        "--latency-config",
        default=None,
        help="profile file; default $APCL_LATENCY_SPIKE_CONFIG or the repo file",
    )
    p.add_argument("--mad-k", type=float, default=None, help="override the profile's k")
    p.add_argument(
        "--latency-floor-ms",
        type=float,
        default=None,
        help="override the profile's floor; latency_spike never fires at or below "
        "it; < 0 disables the floor",
    )
    p.add_argument("--alert-window", type=float, default=300.0, help="seconds")
    p.add_argument("--alert-rate", type=float, default=0.05)
    p.add_argument("--alert-min-requests", type=int, default=200)
    p.add_argument(
        "--metrics-port",
        type=int,
        default=None,
        help="serve Prometheus /metrics on this port (default: off)",
    )
    p.add_argument("--metrics-host", default="127.0.0.1")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import yaml

    try:
        mad_k, floor = resolve_latency_spike(
            args.deployment, args.latency_config, args.mad_k, args.latency_floor_ms
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        p.error(str(exc))

    store: ObjectStore = (
        LocalObjectStore(args.store.split(":", 1)[1])
        if args.store.startswith("local:")
        else S3ObjectStore()
    )
    metrics = None
    if args.metrics_port is not None:
        from prometheus_client import start_http_server

        from src.platform.observability.metrics import LogMonitorMetrics

        metrics = LogMonitorMetrics(flags=KNOWN_FLAGS)
        start_http_server(args.metrics_port, addr=args.metrics_host, registry=metrics.registry)
        logger.info("metrics on http://%s:%d/metrics", args.metrics_host, args.metrics_port)
    from confluent_kafka import Consumer

    contact = Contact()
    consumer = Consumer(
        {
            "bootstrap.servers": args.bootstrap,
            "group.id": args.group,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "queued.max.messages.kbytes": 8192,  # read ahead per partition; the default of 64 MB needs more memory than the program
        }
        | contact.settings
        | kafka_login("monitor", args.bootstrap)
    )
    consumer.subscribe([TOPICS["logs"]])
    from src.platform.monitoring.rate_alert import RateAlertConfig, RateAlerter
    from src.platform.observability.notifier import SlackImageNotifier

    notifier = SlackImageNotifier.from_env()  # disabled (logs only) when no webhook is configured
    if not notifier.fallback.enabled:
        logger.warning("Slack webhook not configured: rate alerts are logged only")
    alerter = RateAlerter(
        notifier,
        RateAlertConfig(
            window_s=args.alert_window,
            max_rate=args.alert_rate,
            min_requests=args.alert_min_requests,
        ),
        pictures=_alert_pictures() if notifier.images_enabled else None,
    )
    anomaly = AnomalyDetector(
        AnomalyConfig(
            latency_budget_ms=args.latency_budget_ms,
            mad_k=mad_k,
            latency_floor_ms=floor,
        )
    )
    monitor = LogMonitor(store, anomaly, alerter=alerter)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):  # store what was read and leave the group, so that another copy goes on at once
        signal.signal(sig, lambda *_: stop.set())
    try:
        run_consumer(
            consumer,
            monitor,
            batch_size=args.batch_size,
            batch_timeout_s=args.batch_timeout,
            flush_rows=args.flush_rows,
            flush_age_s=args.flush_age,
            metrics=metrics,
            contact=contact,
            stopping=stop.is_set,
        )
    finally:
        consumer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
