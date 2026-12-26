#!/usr/bin/env python3
"""Create all required APCL Kafka topics. Idempotent — safe to re-run."""

import logging
import sys

from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BOOTSTRAP_SERVERS = "localhost:9092"

TOPICS: list[dict] = [
    # name, partitions, replication_factor, config
    {"name": "apcl.sensor.camera", "partitions": 4, "config": {"retention.ms": "86400000"}},
    {"name": "apcl.sensor.lidar", "partitions": 4, "config": {"retention.ms": "86400000"}},
    {"name": "apcl.inference.results", "partitions": 2, "config": {"retention.ms": "259200000"}},  # 3 days
    {"name": "apcl.inference.logs", "partitions": 5, "config": {"retention.ms": "259200000"}},     # 3 days
    # keyed by drive, so the messages of one drive stay in one partition
    {"name": "apcl.vehicle.state", "partitions": 2, "config": {"retention.ms": "86400000"}},
    {"name": "apcl.lidar.objects", "partitions": 2, "config": {"retention.ms": "86400000"}},
    {"name": "apcl.fusion.objects", "partitions": 2, "config": {"retention.ms": "259200000"}},     # 3 days
    {"name": "apcl.pipeline.events", "partitions": 2, "config": {"retention.ms": "604800000"}},    # 7 days
    {"name": "apcl.pipeline.dlq", "partitions": 1, "config": {"retention.ms": "2592000000"}},     # 30 days
]


def main() -> int:
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP_SERVERS})

    existing = set(admin.list_topics(timeout=10).topics.keys())
    logger.info("Existing topics: %s", existing)

    to_create = [
        NewTopic(
            t["name"],
            num_partitions=t["partitions"],
            replication_factor=1,
            config=t.get("config", {}),
        )
        for t in TOPICS
        if t["name"] not in existing
    ]

    if not to_create:
        logger.info("All topics already exist.")
        return 0

    futures = admin.create_topics(to_create)
    errors = False
    for topic, fut in futures.items():
        try:
            fut.result()
            logger.info("Created topic: %s", topic)
        except Exception as exc:
            logger.error("Failed to create topic %s: %s", topic, exc)
            errors = True

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
