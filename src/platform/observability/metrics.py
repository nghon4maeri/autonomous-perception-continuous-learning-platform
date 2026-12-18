"""Prometheus metrics shared by serving components (names fixed by the design notes).

- ``apcl_inference_total{model, status}``: requests, ``status`` = ``success`` | ``error``.
- ``apcl_inference_latency_seconds{model}``: end-to-end gateway latency histogram (p99 via
  ``histogram_quantile(0.99, sum by (le) (rate(apcl_inference_latency_seconds_bucket[5m])))``).
- ``apcl_gateway_log_dropped_total{reason}``: log/result messages not sent to Kafka
  (``queue_full`` | ``kafka_error`` | ``invalid`` | ``kafka_delivery``).
- ``apcl_gateway_log_queue_depth``: messages waiting in the gateway's bounded log queue.

Each ``InferenceMetrics`` owns a registry (default: a fresh one), so tests never share state.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# 1 ms .. 2.5 s: covers GPU (~2 ms forward) to CPU (~20-30 ms) plus decode/network overhead.
LATENCY_BUCKETS_S = (
    0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5,
)


class InferenceMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self.inference_total = Counter(
            "apcl_inference_total", "Inference requests by outcome.",
            ["model", "status"], registry=self.registry,
        )
        self.inference_latency = Histogram(
            "apcl_inference_latency_seconds", "End-to-end gateway latency.",
            ["model"], buckets=LATENCY_BUCKETS_S, registry=self.registry,
        )
        self.log_dropped = Counter(
            "apcl_gateway_log_dropped_total", "Log/result messages dropped instead of sent.",
            ["reason"], registry=self.registry,
        )
        self.log_queue_depth = Gauge(
            "apcl_gateway_log_queue_depth", "Messages waiting in the gateway log queue.",
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        """Prometheus text exposition and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
