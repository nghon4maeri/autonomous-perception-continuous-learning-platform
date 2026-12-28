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


def test_second_reading_keeps_what_kafka_has_deleted(tmp_path):
    store = LocalObjectStore(tmp_path)
    result = cs.collect(DAY, RIG, CFG, store, kafka)
    assert result["pictures"] == 2 and result["scans"] == 1 and result["with_scan"] == 1 and result["unseen"] == 1
    assert len(sensor_signals.load(store, DAY)) == 2
    later = Kafka({"apcl.inference.results": [[], [sent(picture(1, []), START + 5), sent(picture(7, []), START + 7)]], "apcl.lidar.objects": [[]]})
    result = cs.collect(DAY, RIG, CFG, store, lambda: later)
    assert result["pictures"] == 3 and result["scans"] == 0 and result["unseen"] == 1
    assert sorted(sensor_signals.load(store, DAY)["frame_id"]) == ["000001", "000001", "000007"]


class Stop(Exception):
    pass


def _rounds(days, collect_day):
    """keep_collecting for one round per entry of ``days``."""
    clock = iter(days)

    def sleep(seconds):
        assert seconds == 900
        if not left:
            raise Stop

    left = list(days)

    def now():
        left.pop()
        return cs.datetime.fromisoformat(next(clock))

    with pytest.raises(Stop):
        cs.keep_collecting(900, collect_day, now, sleep)


def test_days_before_are_read_once_at_the_start_and_after_midnight():
    read = []
    _rounds(["2026-12-28T23:40", "2026-12-28T23:55", "2026-12-29T00:10", "2026-12-29T00:25"], lambda day: read.append(day) or {})
    assert read == ["2026-12-26", "2026-12-27", "2026-12-28", "2026-12-28", "2026-12-28", "2026-12-29", "2026-12-29"]


def test_a_day_that_failed_until_the_next_midnight_is_not_given_up():
    read, away = [], True

    def collect_day(day):
        read.append(day)
        if away:
            raise TimeoutError("Kafka is away")
        return {}

    clock = iter(["2026-12-29T12:00", "2026-12-30T00:10", "2026-12-30T00:25"])

    def now_and_back():
        nonlocal away
        at = next(clock)
        away = at < "2026-12-30"
        return cs.datetime.fromisoformat(at)

    rounds = iter([None, None])

    def sleep(_):
        if next(rounds, Stop) is Stop:
            raise Stop

    with pytest.raises(Stop):
        cs.keep_collecting(900, collect_day, now_and_back, sleep)
    assert read == ["2026-12-27", "2026-12-28", "2026-12-29", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-30"]


@pytest.mark.parametrize("when", [["--every", "0"], ["--every", "nan"], ["--every", "2880"], [], ["--every", "15", "--dt", DAY]])
def test_bad_times_are_refused(when):
    with pytest.raises(SystemExit):
        cs.main(["--rig", "x.yaml", *when])


def test_running_mode_is_started_with_seconds(tmp_path, monkeypatch):
    def started(every_s, collect_day, metrics):
        assert every_s == 900
        raise RuntimeError("stop here")

    monkeypatch.setattr(cs, "keep_collecting", started)
    assert cs.main(["--every", "15", "--rig", str(cs.REPO_ROOT / "configs/fusion/carla_ego.yaml"), "--store", f"local:{tmp_path}"]) == 1


def test_a_failed_round_is_tried_again():
    read = []

    def collect_day(day):
        read.append(day)
        if len(read) == 1:
            raise TimeoutError("Kafka is away")
        if day == "2026-12-28":
            raise cs.NoPictures("none")
        return {}

    _rounds(["2026-12-28T10:00", "2026-12-28T10:15", "2026-12-28T10:30"], collect_day)
    assert read == ["2026-12-26", "2026-12-27", "2026-12-28", "2026-12-26", "2026-12-28", "2026-12-28"]


def test_kafka_that_stops_sending_is_an_error_and_not_a_short_day(tmp_path):
    k = kafka(silent=True)
    with pytest.raises(TimeoutError):
        cs.read_day("apcl.inference.results", DAY, lambda: k)
    assert k.closed == 1


def test_day_without_pictures_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no camera boxes"):
        cs.collect("2026-12-01", RIG, CFG, LocalObjectStore(tmp_path), lambda: Kafka({"apcl.inference.results": [[]], "apcl.lidar.objects": [[]]}))


def test_metrics_tell_whether_it_still_collects():
    from src.platform.observability.metrics import SignalCollectorMetrics

    metrics = SignalCollectorMetrics()

    def value(name, **labels):
        return metrics.registry.get_sample_value(name, labels)

    def rounds(collect_day):
        def stop(_):
            raise Stop

        with pytest.raises(Stop):
            cs.keep_collecting(900, collect_day, lambda: cs.datetime.fromisoformat("2026-12-28T12:00"), stop, metrics)

    def away(day):
        raise TimeoutError("Kafka is away")

    rounds(away)
    assert value("apcl_signals_rounds_total", status="failed") == 1 and value("apcl_signals_last_success_timestamp_seconds") == 0
    rounds(lambda day: {"pictures": 7 if day == "2026-12-28" else 99, "with_scan": 6, "unseen": 2, "broken": 1})
    assert value("apcl_signals_rounds_total", status="ok") == 1 and value("apcl_signals_last_success_timestamp_seconds") > 0
    assert value("apcl_signals_today", kind="pictures") == 7 and value("apcl_signals_interval_seconds") == 900

    def empty(day):
        raise cs.NoPictures(day)

    rounds(empty)  # a day without pictures is no failure
    assert value("apcl_signals_rounds_total", status="ok") == 2 and value("apcl_signals_today", kind="pictures") == 0


def test_the_service_starts_the_collector_with_valid_arguments(monkeypatch):
    unit = (cs.REPO_ROOT / "configs/systemd/apcl-signal-collector.service").read_text().replace("@RIG@", "carla_ego")
    command = next(line for line in unit.splitlines() if line.startswith("ExecStart=")).split()[1:]
    assert command[0] == "scripts/collect_sensor_signals.py"
    monkeypatch.chdir(cs.REPO_ROOT)
    started = []
    monkeypatch.setattr("prometheus_client.start_http_server", lambda port, **kw: started.append((port, kw["addr"])))
    monkeypatch.setattr(cs, "keep_collecting", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop here")))
    monkeypatch.setattr(cs, "S3ObjectStore", lambda: None)
    assert cs.main(command[1:]) == 1
    assert started == [(9107, "127.0.0.1")]
