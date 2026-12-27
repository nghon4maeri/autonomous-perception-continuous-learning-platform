"""Which messages the Kafka consumer hands out."""

import json
import time

import confluent_kafka

from src.platform.ingestion.kafka_consumer import SensorConsumer


class Message:
    def __init__(self, age_s, value):
        self.sent, self.content = time.time() - age_s, value

    def error(self):
        return None

    def topic(self):
        return "t"

    def value(self):
        return self.content

    def timestamp(self):
        return confluent_kafka.TIMESTAMP_CREATE_TIME, int(self.sent * 1000)


class Client:
    def __init__(self, config):
        self.tell = config["stats_cb"]
        self.waiting = [Message(600, b"1"), Message(5, b"2"), Message(0, b"not json"), Message(0, b"3")]

    def subscribe(self, _):
        pass

    def poll(self, _):
        return self.waiting.pop(0) if self.waiting else None

    def close(self):
        pass


def test_reader_that_needs_the_present_skips_what_has_waited(monkeypatch):
    monkeypatch.setattr(confluent_kafka, "Consumer", Client)
    reader = SensorConsumer("g", ["t"], max_age_s=1)
    items = reader.messages()
    assert [next(items) for _ in range(4)] == [None, None, ("t", 3), None] and reader.skipped == 2


def test_other_readers_get_everything(monkeypatch):
    monkeypatch.setattr(confluent_kafka, "Consumer", Client)
    items = SensorConsumer("g", ["t"]).messages()
    assert [next(items) for _ in range(3)] == [("t", 1), ("t", 2), ("t", 3)]


def test_a_broker_that_is_gone_shows(monkeypatch):
    """Without it poll() returns nothing, as on a quiet topic."""
    monkeypatch.setattr(confluent_kafka, "Consumer", Client)
    reader = SensorConsumer("g", ["t"])
    assert not reader.connected
    seen = []
    for states in (["INIT"], ["DOWN", "UP"], ["DOWN", "DOWN"], ["UPDATE"], []):
        reader._consumer.tell(json.dumps({"brokers": {str(i): {"state": s} for i, s in enumerate(states)}}))
        seen.append(reader.connected)
    assert seen == [False, True, False, True, False]
