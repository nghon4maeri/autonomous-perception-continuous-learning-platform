"""Reading one day of a topic, with a fake consumer."""

import json
from types import SimpleNamespace

import pytest

from scripts import collect_sensor_signals as cs
from src.platform.monitoring.log_monitor_service import LocalObjectStore
from src.platform.training import sensor_signals
from tests.platform.test_sensor_signals import CFG, RIG, person, picture, scan, seen

DAY, START = "2026-12-28", 1798416000.0  # 00:00 UTC


class Kafka:
    """``topics``: topic -> one list of (seconds, value) for each partition."""

    def __init__(self, topics, silent=False, refused=None):
        self.refused, self.deleted = refused, 0  # offsets below ``deleted`` are gone
        self.topics, self.silent, self.closed = topics, silent, 0

    def list_topics(self, topic, timeout):
        return SimpleNamespace(topics={topic: SimpleNamespace(error=None, partitions=dict(enumerate(self.topics[topic])))})

    def offsets_for_times(self, wanted, timeout):
        w = wanted[0]
        found = [i for i, (at, _) in enumerate(self.topics[w.topic][w.partition]) if at * 1000 >= w.offset]
        return [SimpleNamespace(offset=found[0] if found else -1, error=self.refused)]

    def get_watermark_offsets(self, tp, timeout):
        return 0, len(self.topics[tp.topic][tp.partition])

    def assign(self, tps):
        self.at = tps[0]
        self.next = tps[0].offset

    def poll(self, timeout):
        if self.silent:
            return None
        self.next = max(self.next, self.deleted)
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


def test_only_valid_messages_of_the_day_are_read(tmp_path, caplog):
    k, store = kafka(), LocalObjectStore(tmp_path)
    assert cs.collect(DAY, RIG, CFG, store, lambda: k)["pictures"] == 2
    got = sensor_signals.load(store, DAY).sort_values("received")
    assert list(zip(got["sequence_id"], got["frame_id"], got["received"], strict=True)) == [("d", "000001", START + 5), ("other", "000001", START + 9)]
    assert k.closed == 1 and "1 messages break their contract" in caplog.text


def _drive(minutes, begin=START):
    """One picture and one scan every 30 s, now and then without the box, the scan or its place in time; one partition gets its
    messages out of order."""
    results, scans = [], []
    for i in range(2 * minutes):
        at = begin + 30 * i
        results.append(sent(picture(i, [] if i % 7 == 3 else [seen(person())]), at + (45 if i % 11 == 5 else 0)))
        if i % 5:
            scans.append(sent(scan(i, [person(), person(20, 4)][: 1 + i % 2]), at + (400 if i % 13 == 6 else 1)))
    return results, scans


def _topics(results, scans):
    return Kafka({"apcl.inference.results": [results], "apcl.lidar.objects": [scans]})


def _rows(store):
    table = sensor_signals.load(store, DAY).sort_values(["received", "frame_id"])
    return table.assign(confidences=table["confidences"].map(list)).astype(object).where(table.notna(), None).values.tolist()


def test_a_day_in_pieces_gives_the_same_as_the_whole_day(tmp_path, monkeypatch):
    results, scans = _drive(120)
    pieces, whole = LocalObjectStore(tmp_path / "pieces"), LocalObjectStore(tmp_path / "whole")
    most, signals = [], sensor_signals.signals
    monkeypatch.setattr(sensor_signals, "signals", lambda p, *a: most.append(len(p)) or signals(p, *a))
    cs.collect(DAY, RIG, CFG, pieces, lambda: _topics(results, scans))
    assert len(most) == 12 and max(most) <= 62  # 30 minutes of 120, so a long day does not fill the memory
    monkeypatch.setattr(cs, "PIECE_S", 86400.0)
    cs.collect(DAY, RIG, CFG, whole, lambda: _topics(results, scans))
    assert most[-1] == 240 and _rows(pieces) == _rows(whole)
    assert {None, 0, 1} <= {row[4] for row in _rows(whole)} and {None, 0, 1} <= {row[5] for row in _rows(whole)}


def test_later_rounds_read_only_what_is_new(tmp_path):
    results, scans = _drive(120)
    store, once, polls, now = LocalObjectStore(tmp_path / "rounds"), LocalObjectStore(tmp_path / "once"), [], START

    def so_far():
        k = _topics([m for m in results if m[0] <= now], [m for m in scans if m[0] <= now])
        poll = k.poll
        k.poll = lambda timeout: polls.append(now) or poll(timeout)
        return k

    collector = cs.Collector(RIG, CFG, store, so_far, clock=lambda: now)
    for minute in (60, 75, 90, 105, 121):
        now = START + 60 * minute
        collector(DAY)
    cs.collect(DAY, RIG, CFG, once, lambda: _topics(results, scans))
    assert _rows(store) == _rows(once)
    assert polls.count(START + 60 * 60) > 200 and polls.count(START + 60 * 105) < 140  # 35 minutes of both topics, not 105

    store.delete(sensor_signals.key_of(DAY))  # the stored day was wrong: it is read again from the start
    collector(DAY)
    assert _rows(store) == _rows(once)


def test_a_failed_reading_does_not_count_as_read(tmp_path):
    results, scans = _drive(120)
    store, now, silent = LocalObjectStore(tmp_path), START + 3600, False

    def make():
        k = _topics([m for m in results if m[0] <= now], [m for m in scans if m[0] <= now])
        k.silent = silent
        return k

    collector = cs.Collector(RIG, CFG, store, make, clock=lambda: now)
    collector(DAY)
    now, silent = START + 5400, True
    with pytest.raises(TimeoutError):
        collector(DAY)
    now, silent = START + 7300, False
    assert collector(DAY)["pictures"] == 240


def test_a_round_without_new_pictures_still_tells_what_the_day_has(tmp_path):
    now = START + 3600
    collector = cs.Collector(RIG, CFG, LocalObjectStore(tmp_path), kafka, clock=lambda: now)
    first = collector(DAY)
    now = START + 7200
    assert collector(DAY) == first


def test_slow_clock_of_the_vehicle_loses_nothing(tmp_path):
    results, scans = _drive(120)
    store, now = LocalObjectStore(tmp_path), START
    slow = 2400  # s; the messages carry the time of the vehicle
    make = lambda: _topics([m for m in results if m[0] + slow <= now], [m for m in scans if m[0] + slow <= now])  # noqa: E731
    collector = cs.Collector(RIG, CFG, store, make, clock=lambda: now)
    for minute in range(60, 180, 15):
        now = START + 60 * minute
        result = collector(DAY)
    assert result["pictures"] == 240


def test_what_kafka_deletes_during_the_reading_costs_only_itself(tmp_path):
    results, scans = _drive(120)
    k = _topics(results, scans)
    assign = k.assign

    def assign_later(tps):
        assign(tps)
        if tps[0].offset >= 60:  # the first pieces are read, then half an hour disappears
            k.deleted = 130

    k.assign = assign_later
    scans.clear()
    cs.collect(DAY, RIG, CFG, LocalObjectStore(tmp_path), lambda: k)
    frames = sorted(int(f) for f in sensor_signals.load(LocalObjectStore(tmp_path), DAY)["frame_id"])
    assert frames == sorted(set(frames)) and frames[:60] == list(range(60)) and frames[-110:] == list(range(130, 240))


def test_partition_that_cannot_be_asked_is_an_error_and_not_empty(tmp_path):
    from confluent_kafka import KafkaException

    with pytest.raises(KafkaException):
        cs.collect(DAY, RIG, CFG, LocalObjectStore(tmp_path), lambda: kafka(refused="leader not available"))


def test_picture_at_midnight_gets_what_comes_after_it(tmp_path):
    pictures = [sent(picture(i, [seen(person())] if i != 1 else []), START + 86400 + at) for i, at in enumerate((-2, -1, 0.5))]
    k = _topics(pictures, [sent(scan(1, [person()]), START + 86401)])
    store = LocalObjectStore(tmp_path)
    cs.collect(DAY, RIG, CFG, store, lambda: k)
    table = sensor_signals.load(store, DAY)
    assert table["frame_id"].tolist() == ["000000", "000001"] and table["broken"].tolist()[1] == 1 and table["unseen"].tolist()[1] == 1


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


def test_a_day_is_read_once_more_when_its_last_scans_can_have_come():
    read = []
    _rounds(["2026-12-29T00:01", "2026-12-29T00:16", "2026-12-29T00:31"], lambda day: read.append(day) or {})
    assert read == ["2026-12-27", "2026-12-28", "2026-12-29", "2026-12-28", "2026-12-29", "2026-12-29"]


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
        cs.collect(DAY, RIG, CFG, LocalObjectStore(tmp_path), lambda: k)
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
