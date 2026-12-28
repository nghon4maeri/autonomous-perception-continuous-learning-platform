#!/usr/bin/env python
"""Read the boxes of a day from Kafka and keep what the hard-case selection needs of them in Silver.

    set -a; . ./.env; set +a
    python scripts/collect_sensor_signals.py --dt 2026-12-28 --rig configs/fusion/kitti_0926.yaml
    python scripts/select_hard_cases.py --dt 2026-12-28 ...

Kafka keeps the LiDAR boxes for one day and the camera boxes for three, so run it the same day, or let it run next to the
vehicle: with --every 15 instead of --dt it reads today again every 15 minutes, and the two days before once at the start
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


class NoPictures(ValueError):
    """Kafka has no camera boxes of the day."""


def read_day(topic: str, day: str, make_consumer: Callable[[], Any]) -> list[sensor_signals.Received]:
    """The valid messages that Kafka got on a day (UTC), in their order within a partition."""
    from confluent_kafka import OFFSET_BEGINNING, KafkaException, TopicPartition

    first = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
    start, end = first.timestamp(), (first + timedelta(days=1)).timestamp()
    consumer, found, invalid = make_consumer(), [], 0
    try:
        known = consumer.list_topics(topic, timeout=SILENT_S).topics[topic]
        if known.error is not None:
            raise KafkaException(known.error)
        for partition in sorted(known.partitions):
            (at,) = consumer.offsets_for_times([TopicPartition(topic, partition, int(start * 1000))], timeout=SILENT_S)
            low, high = consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=SILENT_S)
            position = low if at.offset == OFFSET_BEGINNING else at.offset
            if position < 0 or position >= high:  # nothing since the start of the day
                continue
            consumer.assign([TopicPartition(topic, partition, position)])
            while position < high:
                record = consumer.poll(SILENT_S)
                if record is None:
                    raise TimeoutError(f"{topic}: no message for {SILENT_S:.0f} s at offset {position} of {high}")
                if record.error():
                    stop_if_refused(record.error())
                    raise KafkaException(record.error())
                position = record.offset() + 1
                received = record.timestamp()[1] / 1000
                if not start <= received < end:
                    continue
                try:
                    message = json.loads(record.value())
                    validate_message(topic, message)
                except (ValueError, TypeError, MessageSchemaError):
                    invalid += 1
                    continue
                found.append(sensor_signals.Received(received, message))
    finally:
        consumer.close()
    if invalid:
        logger.warning("%s: %d messages break their contract and are left out", topic, invalid)
    return found


def collect(day: str, rig: Rig, cfg: HardCaseConfig, store: ObjectStore, make_consumer: Callable[[], Any]) -> dict:
    pictures, scans = (read_day(TOPICS[t], day, make_consumer) for t in ("inference", "lidar_objects"))
    if not pictures:
        raise NoPictures(f"no camera boxes of {day} in Kafka")
    table = sensor_signals.merge(sensor_signals.load(store, day), sensor_signals.signals(pictures, scans, rig, cfg))
    if without := int(table["unseen"].isna().sum()):
        logger.warning("%d of %d pictures have no scan of the same moment: their camera_lidar signal is unknown", without, len(table))
    return {"key": sensor_signals.store_signals(store, day, table), "pictures": len(table), "scans": len(scans),
            "with_scan": int(table["unseen"].notna().sum()), "unseen": int(table["unseen"].sum()), "broken": int(table["broken"].sum())}


def keep_collecting(every_s: float, collect_day: Callable[[str], dict], now: Callable[[], datetime] = lambda: datetime.now(UTC),
                    sleep: Callable[[float], None] = time.sleep, metrics: SignalCollectorMetrics | None = None) -> None:
    """Runs until it is stopped. A round that fails is reported and the next one tries again."""
    metrics = metrics or SignalCollectorMetrics()
    metrics.interval.set(every_s)
    finished: set[date] = set()  # days that were read after their end
    while True:
        today, failed = now().date(), False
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
            if day != today:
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
        return Consumer({"bootstrap.servers": args.bootstrap, "group.id": "apcl-sensor-signals", "enable.auto.commit": False}
                        | kafka_login("viewer", args.bootstrap))

    try:
        store = LocalObjectStore(args.store.removeprefix("local:")) if args.store.startswith("local:") else S3ObjectStore()
        rig, cfg = Rig.load(args.rig), HardCaseConfig.load(args.config)
        if args.every is not None:
            metrics = SignalCollectorMetrics()
            if args.metrics_port is not None:
                from prometheus_client import start_http_server

                start_http_server(args.metrics_port, addr="127.0.0.1", registry=metrics.registry)
            keep_collecting(args.every * 60, lambda day: collect(day, rig, cfg, store, make_consumer), metrics=metrics)
        result = collect(args.dt, rig, cfg, store, make_consumer)
    except Exception as e:  # noqa: BLE001 - Kafka, the store or the files; one line is enough for the person who runs it
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
