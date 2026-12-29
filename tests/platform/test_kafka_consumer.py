"""Which messages the Kafka consumer hands out."""

import json
import time

import confluent_kafka
import pytest

from src.platform.ingestion.kafka_consumer import SensorConsumer


@pytest.fixture(autouse=True)
def client(monkeypatch):
    monkeypatch.setenv("APCL_KAFKA_FUSION_PASSWORD", "secret")
    monkeypatch.setattr(confluent_kafka, "Consumer", Client)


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
        self.tell, self.user = config["stats_cb"], config["sasl.username"]
        self.stores_itself, self.stored = config["enable.auto.offset.store"], []
        self.waiting = [Message(600, b"1"), Message(5, b"2"), Message(0, b"not json"), Message(0, b"3")]

    def subscribe(self, _):
        pass

    def poll(self, _):
        return self.waiting.pop(0) if self.waiting else None

    def store_offsets(self, message):
        self.stored.append(message.content)

    def close(self):
        pass


def test_reader_that_needs_the_present_skips_what_has_waited():
    reader = SensorConsumer("g", ["t"], "fusion", max_age_s=1)
    items = reader.messages()
    assert [next(items) for _ in range(4)] == [None, None, ("t", 3), None] and reader.skipped == 2


def test_other_readers_get_everything():
    items = SensorConsumer("g", ["t"], "fusion").messages()
    assert [next(items) for _ in range(3)] == [("t", 1), ("t", 2), ("t", 3)]


def test_message_counts_as_read_only_when_its_work_is_done():
    reader = SensorConsumer("g", ["t"], "fusion", keep_until_done=True)
    client, items = reader._consumer, reader.messages()
    assert not client.stores_itself and next(items) == ("t", 1) and client.stored == []
    assert [next(items), next(items)] == [("t", 2), ("t", 3)] and client.stored == [b"1", b"2", b"not json"]
    items.close()  # the program stops during the last one
    assert client.stored == [b"1", b"2", b"not json"]
    other = SensorConsumer("g", ["t"], "fusion")
    list(zip(range(4), other.messages(), strict=False))
    assert other._consumer.stores_itself and other._consumer.stored == []


def test_a_broker_that_is_gone_shows():
    """Without it poll() returns nothing, as on a quiet topic."""
    reader = SensorConsumer("g", ["t"], "fusion")
    assert not reader.connected
    seen = []
    for states in (["INIT"], ["DOWN", "UP"], ["DOWN", "DOWN"], ["UPDATE"], []):
        reader._consumer.tell(json.dumps({"brokers": {str(i): {"state": s} for i, s in enumerate(states)}}))
        seen.append(reader.connected)
    assert seen == [False, True, False, True, False]


@pytest.mark.parametrize("code", ["TOPIC_AUTHORIZATION_FAILED", "GROUP_AUTHORIZATION_FAILED"])
def test_a_missing_right_ends_the_program(code):
    """The connection is healthy, but no message would ever come."""
    refused = Message(0, b"")
    refused.error = lambda: confluent_kafka.KafkaError(getattr(confluent_kafka.KafkaError, code))
    reader = SensorConsumer("g", ["t"], "fusion")
    assert reader._consumer.user == "fusion"
    reader._consumer.waiting = [refused]
    with pytest.raises(confluent_kafka.KafkaException):
        next(reader.messages())
