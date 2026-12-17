"""Kafka consumer for APCL sensor topics."""

import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


@dataclass
class SensorConsumer:
    """Subscribes to one or more APCL topics and yields deserialized messages.

    Usage::

        consumer = SensorConsumer(group_id="silver-processor", topics=["apcl.sensor.camera"])
        for msg in consumer.stream():
            process(msg)
    """

    group_id: str
    topics: list[str]
    bootstrap_servers: str = _BOOTSTRAP
    auto_offset_reset: str = "latest"
    _consumer: Any = field(init=False, default=None)  # confluent_kafka.Consumer, imported lazily

    def __post_init__(self) -> None:
        try:
            from confluent_kafka import Consumer
        except ImportError as exc:
            raise ImportError("confluent-kafka is required — pip install confluent-kafka") from exc
        self._consumer = Consumer(
            {
                "bootstrap.servers": self.bootstrap_servers,
                "group.id": self.group_id,
                "auto.offset.reset": self.auto_offset_reset,
                "enable.auto.commit": True,
                "max.poll.interval.ms": 300000,
            }
        )
        self._consumer.subscribe(self.topics)
        logger.info("Subscribed to Kafka topics: %s", self.topics)

    def stream(self, poll_timeout: float = 1.0) -> Iterator[dict]:
        """Yield decoded message values indefinitely."""
        from confluent_kafka import KafkaError
        assert self._consumer is not None
        try:
            while True:
                msg = self._consumer.poll(poll_timeout)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    logger.error("Kafka consumer error: %s", msg.error())
                    continue
                try:
                    yield json.loads(msg.value())
                except json.JSONDecodeError as exc:
                    logger.warning("Failed to decode Kafka message: %s", exc)
        finally:
            self.close()

    def close(self) -> None:
        if self._consumer:
            self._consumer.close()
            logger.info("Kafka consumer closed.")
