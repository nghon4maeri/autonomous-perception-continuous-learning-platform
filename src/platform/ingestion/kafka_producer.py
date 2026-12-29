"""Kafka sensor data producer for APCL topics."""

import json
import logging
import os
import time
from typing import Any

from .kafka_login import kafka_login
from .schemas import SCHEMA_VERSION, sanitize_non_finite, validate_message

logger = logging.getLogger(__name__)

TOPICS = {
    "camera": "apcl.sensor.camera",
    "lidar": "apcl.sensor.lidar",
    "inference": "apcl.inference.results",
    "logs": "apcl.inference.logs",
    "vehicle": "apcl.vehicle.state",
    "lidar_objects": "apcl.lidar.objects",
    "fusion": "apcl.fusion.objects",
    "events": "apcl.pipeline.events",
    "dlq": "apcl.pipeline.dlq",
}

MAX_DLQ_PAYLOAD, MAX_DLQ_ERROR, MAX_DLQ_KEY = 100_000, 2_000, 500  # characters

_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


class SensorProducer:
    """Publishes schema-validated messages to Kafka.

    Every ``publish_*`` call validates the payload against the JSON Schema of its topic
    (``schemas/kafka``) BEFORE producing; an invalid payload raises
    ``MessageSchemaError`` and nothing is sent. ``validate=False`` disables this (tests only).

    Args:
        bootstrap_servers: Kafka bootstrap servers.
        client: A ``confluent_kafka.Producer``-compatible object (produce/poll/flush). When
            given, ``confluent_kafka`` is never imported (offline tests).
        validate: Validate payloads before producing (default True).
        role: Kafka user, see ``kafka_login.py``. Needed without ``client``.

    Usage::

        producer = SensorProducer(role="replay")
        producer.publish_camera(sequence_id="seq_001", frame_id="000000", payload={...})
    """

    def __init__(
        self,
        bootstrap_servers: str = _BOOTSTRAP,
        client: Any = None,
        validate: bool = True,
        role: str = "",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.validate = validate
        self.delivery_errors = 0  # since the last flush() (reset there)
        self.delivery_errors_total = 0  # monotonic, never reset (metrics read deltas)
        if client is not None:
            self._producer = client
            return
        try:
            from confluent_kafka import Producer
        except ImportError as exc:
            raise ImportError("confluent-kafka is required — pip install confluent-kafka") from exc
        self._producer = Producer(
            {
                "bootstrap.servers": self.bootstrap_servers,
                "acks": "1",
                "linger.ms": 5,
                "batch.size": 65536,
                "compression.type": "lz4",
                "queue.buffering.max.kbytes": 65536,  # while Kafka is away; the default is 1 GiB
            }
            | kafka_login(role, bootstrap_servers)
        )

    def _publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.validate:
            validate_message(topic, value)
        self._producer.produce(
            topic=topic,
            key=key.encode(),
            value=json.dumps(value, allow_nan=False).encode(),
            on_delivery=self._on_delivery,
        )
        self._producer.poll(0)

    def _on_delivery(self, err: Any, msg: Any) -> None:
        if err:
            self.delivery_errors += 1
            self.delivery_errors_total += 1
            logger.error("Kafka delivery failed: %s", err)
        else:
            logger.debug("Kafka delivered to %s [%d] @ %d", msg.topic(), msg.partition(), msg.offset())

    def publish_camera(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        """Keyed by drive: its pictures stay in their order, also when several detectors share the work."""
        self._publish(TOPICS["camera"], sequence_id, payload)

    def publish_lidar(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        """Keyed by drive: live fusion needs the scans of a drive in their order."""
        self._publish(TOPICS["lidar"], sequence_id, payload)

    def publish_inference_result(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        """Keyed by drive: live fusion needs the pictures of a drive in their order and in one place."""
        self._publish(TOPICS["inference"], sequence_id, payload)

    def publish_inference_log(self, payload: dict[str, Any]) -> None:
        """apcl.inference.logs, keyed by ``request_id`` (the consumers' idempotency key)."""
        self._publish(TOPICS["logs"], str(payload.get("request_id", "")), payload)

    def publish_vehicle_state(self, payload: dict[str, Any]) -> None:
        self._publish(TOPICS["vehicle"], payload["sequence_id"], payload)

    def publish_lidar_objects(self, payload: dict[str, Any]) -> None:
        self._publish(TOPICS["lidar_objects"], payload["sequence_id"], payload)

    def publish_fusion_objects(self, payload: dict[str, Any]) -> None:
        """Keyed by drive, so that a reader gets the scenes of a drive in their order."""
        self._publish(TOPICS["fusion"], payload["sequence_id"], payload)

    def publish_dlq(
        self,
        original_topic: str,
        original_payload: dict[str, Any],
        error: str,
        retry_count: int = 0,
    ) -> None:
        """Dead-letter a payload. The DLQ message is validated; ``original_payload`` is not
        (it is a dead letter precisely because it may violate its own topic schema)."""
        key = "dlq"
        seq, frame = original_payload.get("sequence_id"), original_payload.get("frame_id")
        if seq and frame:
            key = f"{seq}/{frame}"[:MAX_DLQ_KEY].encode(errors="replace").decode()
        # Kafka refuses messages above about 1 MB, and a dead letter must always get through
        packed = json.dumps(sanitize_non_finite(original_payload))
        if len(packed) > MAX_DLQ_PAYLOAD:
            original_payload = {"cut_to_first_characters": packed[:MAX_DLQ_PAYLOAD]}
        message = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": time.time(),
            "original_topic": original_topic,
            "original_payload": sanitize_non_finite(original_payload),
            "error": error[:MAX_DLQ_ERROR],
            "retry_count": retry_count,
        }
        self._publish(TOPICS["dlq"], key, message)

    def poll(self, timeout: float = 0.0) -> int:
        """Serve delivery callbacks (also done after every produce)."""
        return int(self._producer.poll(timeout) or 0)

    def flush(self, timeout: float = 10.0) -> int:
        """Flush and return the number of undelivered messages: still pending after
        ``timeout`` plus delivery errors reported since the previous flush."""
        remaining = int(self._producer.flush(timeout) or 0)
        undelivered = remaining + self.delivery_errors
        self.delivery_errors = 0
        if undelivered > 0:
            logger.warning("%d Kafka messages not delivered (pending or failed)", undelivered)
        return undelivered
