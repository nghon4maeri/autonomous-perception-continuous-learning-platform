#!/usr/bin/env python
"""Read the boxes of a day from Kafka and keep what the hard-case selection needs of them in Silver.

    set -a; . ./.env; set +a
    python scripts/collect_sensor_signals.py --dt 2026-12-28 --rig configs/fusion/kitti_0926.yaml
    python scripts/select_hard_cases.py --dt 2026-12-28 ...

Kafka keeps the LiDAR boxes for one day and the camera boxes for three, so run it the same day, or let it run next to the
vehicle: with --every 15 instead of --dt it reads what is new of today every 15 minutes, and the two days before at the start
and after midnight (UTC). A new reading is merged with the stored one, so nothing is lost when Kafka holds less of the day than before.
scripts/install_signal_collector.sh starts that as a service of the user, with metrics for Prometheus.
All drives must come from the vehicle in --rig. After a run with a wrong --rig delete the stored day first (the key is in the
output): the merge would keep its values wherever Kafka has no newer ones. Do not run two of these programs for the same day.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.ingestion.kafka_login import kafka_login, stop_if_refused  # noqa: E402
from src.platform.ingestion.kafka_producer import TOPICS  # noqa: E402
from src.platform.ingestion.schemas import MessageSchemaError, validate_message  # noqa: E402
from src.platform.monitoring.log_monitor_service import LocalObjectStore, ObjectStore, S3ObjectStore  # noqa: E402
from src.platform.observability.metrics import SignalCollectorMetrics  # noqa: E402
from src.platform.training import sensor_signals  # noqa: E402
from src.platform.training.hard_cases import HardCaseConfig  # noqa: E402

logger = logging.getLogger(__name__)
CONFIG = REPO_ROOT / "configs" / "training" / "hard_case.yaml"
SILENT_S = 10.0  # Kafka has messages left but sends none
MARGIN_S = sensor_signals.SAME_RUN_S  # how far the messages about one picture can lie apart
PIECE_S = 600.0


class NoPictures(ValueError):
    """Kafka has no camera boxes of the day."""


class Topic:
    """The valid messages of a topic from ``start`` to ``end`` (epoch seconds, by the time Kafka got them), a piece at a time.
    What arrives after the first look is not read."""

    def __init__(self, consumer: Any, name: str, start: float, end: float) -> None:
        from confluent_kafka import KafkaException, TopicPartition

        self._consumer, self.name, self.invalid = consumer, name, 0
        known = consumer.list_topics(name, timeout=SILENT_S).topics[name]
        if known.error is not None:
            raise KafkaException(known.error)
        self._left: dict[int, tuple[int, int]] = {}  # partition -> next offset, end
        for partition in sorted(known.partitions):
            low, high = consumer.get_watermark_offsets(TopicPartition(name, partition), timeout=SILENT_S)
            self._left[partition] = self._offset(partition, start, low, high), self._offset(partition, end, low, high)

    def _offset(self, partition: int, at: float, low: int, high: int) -> int:
        """Of the first message that Kafka got at that time or later, between ``low`` and ``high``."""
        from confluent_kafka import OFFSET_BEGINNING, KafkaException, TopicPartition

        (found,) = self._consumer.offsets_for_times([TopicPartition(self.name, partition, int(at * 1000))], timeout=SILENT_S)
        if found.error is not None:
            raise KafkaException(found.error)
        if found.offset == OFFSET_BEGINNING:
            return low
        return high if found.offset < 0 else min(max(found.offset, low), high)

    def until(self, at: float) -> list[sensor_signals.Received]:
        """The next messages, up to that time, in their order within a partition."""
        from confluent_kafka import KafkaException, TopicPartition

        found = []
        for partition, (position, end) in self._left.items():
            if position >= end:
                continue
            stop = self._offset(partition, at, position, end)
            if position < stop:
                self._consumer.assign([TopicPartition(self.name, partition, position)])
            while position < stop:
                record = self._consumer.poll(SILENT_S)
                if record is None:
                    raise TimeoutError(f"{self.name}: no message for {SILENT_S:.0f} s at offset {position} of {stop}")
                if record.error():
                    stop_if_refused(record.error())
                    raise KafkaException(record.error())
                if record.offset() >= stop:  # Kafka has deleted the rest of this piece since the first look
                    position = stop
                    break
                position = record.offset() + 1
                try:
                    message = json.loads(record.value())
                    validate_message(self.name, message)
                except (ValueError, TypeError, MessageSchemaError):
                    self.invalid += 1
                    continue
                found.append(sensor_signals.Received(record.timestamp()[1] / 1000, message))
            self._left[partition] = position, end
        return found


def collect(day: str, rig: Rig, cfg: HardCaseConfig, store: ObjectStore, make_consumer: Callable[[], Any], since: float | None = None) -> dict:
    """``since``: what Kafka got earlier (epoch seconds) is in the store already.

    Only ``PIECE_S`` of the day and ``MARGIN_S`` on both sides are in memory, with the same result as the whole day at once: a
    picture needs the pictures next to it and a scan that came at most ``MARGIN_S`` earlier or later."""
    import pandas as pd

    first = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
    start, last = first.timestamp(), (first + timedelta(days=1)).timestamp()
    stored = sensor_signals.load(store, day)
    if since is not None and stored is not None:
        start = min(max(start, since), last)
    pictures, scans, new, count = [], [], [], 0
    consumer = make_consumer()
    try:
        topics = [Topic(consumer, TOPICS[t], start - MARGIN_S, last + MARGIN_S) for t in ("inference", "lidar_objects")]
        while start < last:
            end = min(start + PIECE_S, last)
            for kept, topic in zip((pictures, scans), topics, strict=True):
                kept += topic.until(end + MARGIN_S)
            count += sum(start <= s.at < end for s in scans)
            if any(start <= p.at < end for p in pictures):
                new.append(sensor_signals.signals(pictures, scans, rig, cfg, (start, end)))
            pictures, scans = ([m for m in kept if m.at >= end - MARGIN_S] for kept in (pictures, scans))
            start = end
    finally:
        consumer.close()
    for topic in topics:
        if topic.invalid:
            logger.warning("%s: %d messages break their contract and are left out", topic.name, topic.invalid)
    table = sensor_signals.merge(stored, pd.concat(new)) if new else stored
    if table is None:
        raise NoPictures(f"no camera boxes of {day} in Kafka")
    if without := int(table["unseen"].isna().sum()):
        logger.warning("%d of %d pictures have no scan of the same moment: their camera_lidar signal is unknown", without, len(table))
    key = sensor_signals.store_signals(store, day, table) if new else sensor_signals.key_of(day)
    return {"key": key, "pictures": len(table), "scans": count, "newest": float(table["received"].max()),
            "with_scan": int(table["unseen"].notna().sum()), "unseen": int(table["unseen"].sum()), "broken": int(table["broken"].sum())}


class Collector:
    """Collects a day, and later only what came after the last time. The first look at a day reads all of it."""

    def __init__(self, *args: Any, clock: Callable[[], float] = time.time) -> None:
        self._args, self._clock = args, clock  # of ``collect``, without the day
        self._read: dict[str, float] = {}  # day -> up to when it was read

    def __call__(self, day: str) -> dict:
        now, before = self._clock(), self._read.get(day)
        # the newest rows of the last reading may still get a scan or a picture that follows
        result = collect(day, *self._args, since=None if before is None else before - MARGIN_S)
        # The times in Kafka come from the clock of the vehicle: if it is slow, what follows is older than ``now``.
        self._read[day] = min(now, result["newest"])
        return result


def keep_collecting(every_s: float, collect_day: Callable[[str], dict], now: Callable[[], datetime] = lambda: datetime.now(UTC),
                    sleep: Callable[[float], None] = time.sleep, metrics: SignalCollectorMetrics | None = None) -> None:
    """Runs until it is stopped. A round that fails is reported and the next one tries again."""
    metrics = metrics or SignalCollectorMetrics()
    metrics.interval.set(every_s)
    finished: set[date] = set()  # days that were read after their end
    while True:
        at, failed = now(), False
        today = at.date()
        for day in (today - timedelta(days=2), today - timedelta(days=1), today):  # Kafka has nothing complete from before
            if day in finished:
                continue
            try:
                result = collect_day(str(day))
                logger.info("%s", json.dumps(result))
                if day == today:
                    metrics.show(result)
            except NoPictures as e:
                logger.info("%s", e)
                if day == today:
                    metrics.show({})
            except Exception as e:  # noqa: BLE001 - Kafka or the store is away for a while
                logger.error("%s was not collected: %s", day, e)
                failed = True
                continue
            if (at - timedelta(seconds=MARGIN_S)).date() > day:  # before that its last pictures may still get a scan
                finished.add(day)
        metrics.rounds.labels(status="failed" if failed else "ok").inc()
        if not failed:
            metrics.last_success.set_to_current_time()
        sleep(every_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    when = ap.add_mutually_exclusive_group(required=True)
    when.add_argument("--dt", help="day of the logs, YYYY-MM-DD (UTC)")
    when.add_argument("--every", type=float, metavar="MINUTES", help="keep running and read today again after so many minutes")
    ap.add_argument("--rig", required=True, type=Path, help="the vehicle, configs/fusion/*.yaml")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--store", default="s3", help="s3 (Silver) or local:<folder>")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--metrics-port", type=int, default=None, help="with --every: Prometheus metrics on this port of 127.0.0.1")
    args = ap.parse_args(argv)
    if args.every is not None and not 1 <= args.every <= 720:
        ap.error("--every must be between 1 and 720 minutes: Kafka keeps the LiDAR boxes for one day")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    def make_consumer() -> Any:
        from confluent_kafka import Consumer

        # no group is joined and no offset is kept; the client only wants a name
        return Consumer({"bootstrap.servers": args.bootstrap, "group.id": "apcl-sensor-signals", "enable.auto.commit": False,
                         "auto.offset.reset": "earliest"}
                        | kafka_login("viewer", args.bootstrap))

    try:
        store = LocalObjectStore(args.store.removeprefix("local:")) if args.store.startswith("local:") else S3ObjectStore()
        rig, cfg = Rig.load(args.rig), HardCaseConfig.load(args.config)
        if args.every is not None:
            metrics = SignalCollectorMetrics()
            if args.metrics_port is not None:
                from prometheus_client import start_http_server

                start_http_server(args.metrics_port, addr="127.0.0.1", registry=metrics.registry)
            keep_collecting(args.every * 60, Collector(rig, cfg, store, make_consumer), metrics=metrics)
        result = collect(args.dt, rig, cfg, store, make_consumer)
    except Exception as e:  # noqa: BLE001 - Kafka, the store or the files; one line is enough for the person who runs it
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
