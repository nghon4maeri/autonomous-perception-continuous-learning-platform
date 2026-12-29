"""Kafka consumer for APCL sensor topics."""

import json
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .kafka_login import kafka_login, stop_if_refused

logger = logging.getLogger(__name__)

_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


class Contact:
    """Whether a consumer reaches Kafka. Without a broker, poll() only returns nothing, just as on a quiet topic.

    Give ``settings`` to the consumer.
    """

    def __init__(self) -> None:
        self.connected = False  # to at least one broker, as of the last few seconds
        self.unread = 0  # messages in the partitions of this consumer that the program has not got yet
        self.settings = {"statistics.interval.ms": 2000, "stats_cb": self._on_statistics}

    def _on_statistics(self, statistics: str) -> None:
        """Called from poll()."""
        numbers = json.loads(statistics)
        connected = any(broker.get("state") in ("UP", "UPDATE") for broker in numbers.get("brokers", {}).values())
        self.unread = sum(
            _unread(partition) for topic in numbers.get("topics", {}).values() for partition in topic.get("partitions", {}).values()
        )
        if connected != self.connected:
            logger.log(logging.INFO if connected else logging.ERROR, "Kafka is %s", "connected" if connected else "not reachable")
        self.connected = connected


def _unread(partition: dict[str, Any]) -> int:
    """From one partition in the statistics of librdkafka, where a negative offset means unknown."""
    if partition.get("fetch_state") != "active" or partition.get("hi_offset", -1) < 0:
        return 0  # read by another consumer of the group, or not known yet
    read = next((partition[k] for k in ("app_offset", "committed_offset", "lo_offset") if partition.get(k, -1) >= 0), 0)
    return max(0, partition["hi_offset"] - read)


@dataclass
class SensorConsumer:
    """Subscribes to one or more APCL topics and yields deserialized messages.

    Usage::

        consumer = SensorConsumer(group_id="apcl-live-fusion", topics=["apcl.vehicle.state"], role="fusion")
        for msg in consumer.stream():
            process(msg)
    """

    group_id: str
    topics: list[str]
    role: str  # Kafka user, see kafka_login.py
    bootstrap_servers: str = _BOOTSTRAP
    auto_offset_reset: str = "latest"
    max_age_s: float | None = None  # older messages are skipped; for a reader that needs the present and must not catch up
    # Normally a message counts as read once it is handed out. With this it does when the next one is asked for: a program that stops
    # in the middle of its work gets the message again, so some may be done twice, but none is lost.
    keep_until_done: bool = False
    skipped: int = field(init=False, default=0)
    _contact: Contact = field(init=False, default_factory=Contact)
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
                "enable.auto.offset.store": not self.keep_until_done,
                "max.poll.interval.ms": 300000,
            }
            | self._contact.settings
            | kafka_login(self.role, self.bootstrap_servers)
        )
        self._consumer.subscribe(self.topics)
        logger.info("Subscribed to Kafka topics: %s", self.topics)

    @property
    def connected(self) -> bool:
        return self._contact.connected

    def stream(self, poll_timeout: float = 1.0) -> Iterator[dict]:
        """Yield decoded message values indefinitely."""
        for item in self.messages(poll_timeout):
            if item is not None:
                yield item[1]

    def messages(self, poll_timeout: float = 1.0) -> Iterator[tuple[str, dict] | None]:
        """Yield (topic, decoded value), or None after ``poll_timeout`` seconds without a message and for a skipped one."""
        from confluent_kafka import KafkaError
        assert self._consumer is not None
        try:
            while True:
                msg = self._consumer.poll(poll_timeout)
                if msg is None:
                    yield None
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    stop_if_refused(msg.error())
                    logger.error("Kafka consumer error: %s", msg.error())
                    continue
                if self.max_age_s is not None and time.time() - msg.timestamp()[1] / 1000 > self.max_age_s:
                    self.skipped += 1
                    yield None
                    self._done(msg)
                    continue
                try:
                    value = json.loads(msg.value())
                except (ValueError, TypeError, RecursionError) as exc:  # not JSON, not UTF-8, empty, or nested too deep
                    logger.warning("Failed to decode Kafka message: %.300s", exc)
                    self._done(msg)
                    continue
                yield msg.topic(), value
                self._done(msg)
        finally:
            self.close()

    def _done(self, msg: Any) -> None:
        if not self.keep_until_done:
            return
        from confluent_kafka import KafkaException
        try:
            self._consumer.store_offsets(message=msg)
        except KafkaException as exc:  # its partition went to another reader meanwhile, who gets the message again
            logger.warning("a message will be read again: %s", exc)

    def close(self) -> None:
        if self._consumer:
            self._consumer.close()
            logger.info("Kafka consumer closed.")
