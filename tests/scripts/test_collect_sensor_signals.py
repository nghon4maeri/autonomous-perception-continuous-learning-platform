"""Reading one day of a topic, with a fake consumer."""

import json
from types import SimpleNamespace

import pytest

from scripts import collect_sensor_signals as cs
from src.platform.monitoring.log_monitor_service import LocalObjectStore
from src.platform.training import sensor_signals
from tests.platform.test_sensor_signals import CFG, RIG, person, picture, scan

DAY, START = "2026-12-28", 1798416000.0  # 00:00 UTC


class Kafka:
    """``topics``: topic -> one list of (seconds, value) for each partition."""

    def __init__(self, topics, silent=False):
        self.topics, self.silent, self.closed = topics, silent, 0

    def list_topics(self, topic, timeout):
        return SimpleNamespace(topics={topic: SimpleNamespace(error=None, partitions=dict(enumerate(self.topics[topic])))})

    def offsets_for_times(self, wanted, timeout):
        w = wanted[0]
        found = [i for i, (at, _) in enumerate(self.topics[w.topic][w.partition]) if at * 1000 >= w.offset]
        return [SimpleNamespace(offset=found[0] if found else -1)]

    def get_watermark_offsets(self, tp, timeout):
        return 0, len(self.topics[tp.topic][tp.partition])

    def assign(self, tps):
        self.at = tps[0]
        self.next = tps[0].offset

    def poll(self, timeout):
        if self.silent:
            return None
        at, value = self.topics[self.at.topic][self.at.partition][self.next]
        self.next += 1
        return SimpleNamespace(error=lambda: None, offset=lambda o=self.next - 1: o, timestamp=lambda: (1, at * 1000), value=lambda: value)

    def close(self):
        self.closed += 1


def sent(received, at):
    return at, json.dumps(received.message).encode()


def kafka(**kw):
    results = [[sent(picture(0, []), START - 5), sent(picture(1, []), START + 5), (START + 6, b"{broken"), sent(picture(2, []), START + 86400)],
               [], [sent(picture(1, [], drive="other"), START + 9)]]
    return Kafka({"apcl.inference.results": results, "apcl.lidar.objects": [[sent(scan(1, [person()]), START + 5)]]}, **kw)


def test_only_valid_messages_of_the_day_are_read():
    k = kafka()
    got = cs.read_day("apcl.inference.results", DAY, lambda: k)
    assert [(r.message["sequence_id"], r.message["frame_id"], r.at) for r in got] == [("d", "000001", START + 5), ("other", "000001", START + 9)]
    assert k.closed == 1


def test_day_is_stored_once(tmp_path):
    store = LocalObjectStore(tmp_path)
    result = cs.collect(DAY, RIG, CFG, store, kafka)
    assert result["pictures"] == 2 and result["scans"] == 1 and result["with_scan"] == 1 and result["unseen"] == 1
    assert len(sensor_signals.load(store, DAY)) == 2
    with pytest.raises(ValueError, match="--again"):
        cs.collect(DAY, RIG, CFG, store, kafka)
    assert cs.collect(DAY, RIG, CFG, store, kafka, again=True)["pictures"] == 2


def test_kafka_that_stops_sending_is_an_error_and_not_a_short_day(tmp_path):
    k = kafka(silent=True)
    with pytest.raises(TimeoutError):
        cs.read_day("apcl.inference.results", DAY, lambda: k)
    assert k.closed == 1


def test_day_without_pictures_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no camera boxes"):
        cs.collect("2026-12-01", RIG, CFG, LocalObjectStore(tmp_path), lambda: Kafka({"apcl.inference.results": [[]], "apcl.lidar.objects": [[]]}))
