"""Prometheus metrics shared by serving components (names are a contract with the dashboards and alerts).

- ``apcl_inference_total{model, status}``: requests, ``status`` = ``success`` | ``error``.
- ``apcl_inference_latency_seconds{model}``: end-to-end gateway latency histogram (p99 via
  ``histogram_quantile(0.99, sum by (le) (rate(apcl_inference_latency_seconds_bucket[5m])))``).
- ``apcl_gateway_log_dropped_total{reason}``: log/result messages not sent to Kafka
  (``queue_full`` | ``kafka_error`` | ``invalid`` | ``kafka_delivery``).
- ``apcl_gateway_refused_total{reason}``: images turned away before the model (``busy`` | ``image too large`` |
  ``upload too slow``). They are not in the two metrics above and not in the logs.
- ``apcl_gateway_log_queue_depth``: messages waiting in the gateway's bounded log queue.

Log monitor (``LogMonitorMetrics``, counted only after a batch is written and committed, so a
re-delivered batch is not counted twice):

- ``apcl_log_monitor_rows_total``, ``apcl_log_monitor_flagged_rows_total``: stored rows, and
  stored rows with at least one anomaly flag.
- ``apcl_log_monitor_flags_total{flag}``: per-flag counts (a row may carry several flags); the
  ``latency_spike`` share is ``rate(..{flag="latency_spike"}[5m]) / rate(rows_total[5m])``.
- ``apcl_log_monitor_{invalid,duplicates,flushes}_total``,
  ``apcl_log_monitor_last_flush_timestamp_seconds``.

Each ``InferenceMetrics`` owns a registry (default: a fresh one), so tests never share state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

if TYPE_CHECKING:
    from src.platform.monitoring.log_monitor_service import BatchResult

# 1 ms .. 2.5 s: covers GPU (~2 ms forward) to CPU (~20-30 ms) plus decode/network overhead.
LATENCY_BUCKETS_S = (
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
)


class InferenceMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self.inference_total = Counter(
            "apcl_inference_total",
            "Inference requests by outcome.",
            ["model", "status"],
            registry=self.registry,
        )
        self.inference_latency = Histogram(
            "apcl_inference_latency_seconds",
            "End-to-end gateway latency.",
            ["model"],
            buckets=LATENCY_BUCKETS_S,
            registry=self.registry,
        )
        self.log_dropped = Counter(
            "apcl_gateway_log_dropped_total",
            "Log/result messages dropped instead of sent.",
            ["reason"],
            registry=self.registry,
        )
        self.refused = Counter(
            "apcl_gateway_refused_total",
            "Images turned away before the model.",
            ["reason"],
            registry=self.registry,
        )
        self.log_queue_depth = Gauge(
            "apcl_gateway_log_queue_depth",
            "Messages waiting in the gateway log queue.",
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        """Prometheus text exposition and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


def _kafka_contact(program: str, registry: CollectorRegistry) -> Gauge:
    """Set in the message loop, so it also stops when the loop hangs. 0 until the first contact."""
    return Gauge(f"apcl_{program}_kafka_contact_timestamp_seconds", "When it last read from a reachable Kafka.", registry=registry)


class LiveFusionMetrics:
    """Live fusion: scenes sent, measurements that could not be used, and how long a message takes through the service."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = reg = registry if registry is not None else CollectorRegistry()
        self.scenes = Counter("apcl_fusion_scenes", "Scenes sent, by their highest risk.", ["level"], registry=reg)
        for level in ("none", "warning", "danger"):
            self.scenes.labels(level=level).inc(0)
        self.dropped = Counter("apcl_fusion_dropped", "Measurements not used.", ["reason"], registry=reg)
        self.unchecked = Counter(
            "apcl_fusion_scans_unchecked", "LiDAR scans whose persons were judged without a picture of the same moment.", registry=reg)
        for reason in ("late", "duplicate", "no_state", "wrong_time", "failed", "invalid", "too_many_drives"):
            self.dropped.labels(reason=reason).inc(0)
        self.silent = Gauge("apcl_fusion_silent_drives", "Drives in which a source has stopped.", ["source"], registry=reg)
        # The gauge can be back at 0 before anybody has read it.
        self.silences = Counter("apcl_fusion_silences", "Times that a source has stopped.", ["source"], registry=reg)
        for source in ("lidar", "camera", "vehicle"):
            self.silent.labels(source=source).set(0)
            self.silences.labels(source=source).inc(0)
        self.compute = Histogram(
            "apcl_fusion_compute_seconds", "Time to handle one message, without waiting for others.",
            buckets=LATENCY_BUCKETS_S, registry=reg,
        )
        self.kafka_contact = _kafka_contact("fusion", reg)


class LidarDetectorMetrics:
    """3D detector: scans, objects found, and the time from a message to its result, with loading the scan."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = reg = registry if registry is not None else CollectorRegistry()
        self.scans = Counter("apcl_lidar_scans", "Scans: ok, failed, or skipped because they were old.", ["status"], registry=reg)
        for status in ("ok", "failed", "skipped"):
            self.scans.labels(status=status).inc(0)
        self.objects = Counter("apcl_lidar_objects", "Objects found.", registry=reg)
        self.compute = Histogram(
            "apcl_lidar_compute_seconds", "Time to load a scan and to find its objects.", buckets=LATENCY_BUCKETS_S, registry=reg,
        )
        self.kafka_contact = _kafka_contact("lidar", reg)


class CameraStreamMetrics:
    """Camera detector on the stream: pictures, objects found, and the time from a message to its result, with loading the picture."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = reg = registry if registry is not None else CollectorRegistry()
        self.pictures = Counter(
            "apcl_camera_pictures", "Pictures: ok, failed, unavailable (each try without the model, the store or Kafka), or skipped because they were old or a newer one came.",
            ["status"], registry=reg,
        )
        for status in ("ok", "failed", "unavailable", "skipped"):
            self.pictures.labels(status=status).inc(0)
        self.objects = Counter("apcl_camera_objects", "Objects found.", registry=reg)
        self.undelivered = Counter("apcl_camera_undelivered", "Messages that Kafka did not take after all.", registry=reg)
        self.compute = Histogram(
            "apcl_camera_compute_seconds", "Time to load a picture and to find its objects.", buckets=LATENCY_BUCKETS_S, registry=reg,
        )
        self.kafka_contact = _kafka_contact("camera", reg)


class SignalCollectorMetrics:
    """scripts/collect_sensor_signals.py: whether it still reads, and what it has of today (UTC)."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = reg = registry if registry is not None else CollectorRegistry()
        self.rounds = Counter("apcl_signals_rounds", "Readings of Kafka; failed: at least one day could not be read.", ["status"], registry=reg)
        for status in ("ok", "failed"):
            self.rounds.labels(status=status).inc(0)
        self.last_success = Gauge("apcl_signals_last_success_timestamp_seconds", "Unix time of the last reading without a failure, 0 before the first.", registry=reg)
        self.interval = Gauge("apcl_signals_interval_seconds", "Time between two readings.", registry=reg)
        self.today = Gauge("apcl_signals_today", "Stored rows of today by what is known about them.", ["kind"], registry=reg)
        self.show({})

    def show(self, result: Mapping[str, Any]) -> None:
        for kind in ("pictures", "with_scan", "unseen", "broken"):
            self.today.labels(kind=kind).set(result.get(kind, 0))


class LogMonitorMetrics:
    """Log monitor counters (see the module docstring). ``flags`` are pre-created at 0 so
    ``rate()`` sees the first increment and dashboards show 0 instead of "no data"."""

    def __init__(
        self, registry: CollectorRegistry | None = None, flags: Sequence[str] = ()
    ) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        reg = self.registry
        self.rows = Counter("apcl_log_monitor_rows", "Rows written to Silver.", registry=reg)
        self.flagged_rows = Counter(
            "apcl_log_monitor_flagged_rows", "Stored rows with >= 1 anomaly flag.", registry=reg
        )
        self.flags = Counter(
            "apcl_log_monitor_flags", "Anomaly flags on stored rows.", ["flag"], registry=reg
        )
        for flag in flags:
            self.flags.labels(flag=flag).inc(0)
        self.invalid = Counter("apcl_log_monitor_invalid", "Invalid log records.", registry=reg)
        self.duplicates = Counter(
            "apcl_log_monitor_duplicates", "Duplicate request ids in a batch.", registry=reg
        )
        self.flushes = Counter(
            "apcl_log_monitor_flushes", "Batches written and committed.", registry=reg
        )
        self.last_flush = Gauge(
            "apcl_log_monitor_last_flush_timestamp_seconds",
            "Unix time of the last flush.",
            registry=reg,
        )
        self.kafka_contact = _kafka_contact("log_monitor", reg)
        self.unread = Gauge("apcl_log_monitor_unread", "Logs in Kafka that this copy still has to read.", registry=reg)

    def observe_flush(self, result: BatchResult, now: float) -> None:
        """Count one committed ``BatchResult`` (log_monitor_service)."""
        self.rows.inc(result.rows)
        self.flagged_rows.inc(result.anomalies)
        for flag, n in result.flag_counts.items():
            self.flags.labels(flag=flag).inc(n)
        self.invalid.inc(result.invalid)
        self.duplicates.inc(result.duplicates)
        self.flushes.inc()
        self.last_flush.set(now)
