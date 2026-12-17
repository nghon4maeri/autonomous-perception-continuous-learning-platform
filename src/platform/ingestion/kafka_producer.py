"""Kafka sensor data producer for APCL topics."""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

TOPICS = {
    "camera": "apcl.sensor.camera",
    "lidar": "apcl.sensor.lidar",
    "inference": "apcl.inference.results",
    "events": "apcl.pipeline.events",
    "dlq": "apcl.pipeline.dlq",
}

_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


@dataclass
class SensorProducer:
    """Publishes sensor frames to Kafka.

    Usage::

        producer = SensorProducer()
        producer.publish_camera(sequence_id="seq_001", frame_id="000000", payload={...})
    """

    bootstrap_servers: str = _BOOTSTRAP
    _producer: Any = None  # confluent_kafka.Producer, imported lazily

    def __post_init__(self) -> None:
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
            }
        )

    def _publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        assert self._producer is not None
        self._producer.produce(
            topic=topic,
            key=key.encode(),
            value=json.dumps(value).encode(),
            on_delivery=self._on_delivery,
        )
        self._producer.poll(0)

    @staticmethod
    def _on_delivery(err: Any, msg: Any) -> None:
        if err:
            logger.error("Kafka delivery failed: %s", err)
        else:
            logger.debug("Kafka delivered to %s [%d] @ %d", msg.topic(), msg.partition(), msg.offset())

    def publish_camera(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        self._publish(TOPICS["camera"], f"{sequence_id}/{frame_id}", payload)

    def publish_lidar(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        self._publish(TOPICS["lidar"], f"{sequence_id}/{frame_id}", payload)

    def publish_inference_result(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        self._publish(TOPICS["inference"], f"{sequence_id}/{frame_id}", payload)

    def flush(self, timeout: float = 10.0) -> None:
        if self._producer:
            remaining = self._producer.flush(timeout)
            if remaining > 0:
                logger.warning("%d Kafka messages not delivered within timeout", remaining)
