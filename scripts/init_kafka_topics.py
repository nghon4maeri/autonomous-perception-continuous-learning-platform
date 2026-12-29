#!/usr/bin/env python3
"""Create the APCL Kafka topics, and set what each user may read and write. Safe to run again."""

import logging
import sys
from pathlib import Path

from confluent_kafka.admin import (
    AclBinding,
    AclBindingFilter,
    AclOperation,
    AclPermissionType,
    AdminClient,
    AlterConfigOpType,
    ConfigEntry,
    ConfigResource,
    NewTopic,
    ResourcePatternType,
    ResourceType,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.platform.ingestion.kafka_login import kafka_login  # noqa: E402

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

# For each partition, next to its time limit. Kafka deletes whole segments, so a partition holds at most the sum of the two:
# 2.3 GB if all 24 were full, and 0.7 GB for the two that the gateway writes. What must last is in the object store.
SIZE_LIMITS = {"retention.bytes": str(64 * 1024**2), "segment.bytes": str(32 * 1024**2)}

# user: (topics it reads, topics it writes, start of its consumer group names); "*" = all. admin may do everything.
RIGHTS: dict[str, tuple[list[str], list[str], str | None]] = {
    "replay": ([], ["apcl.sensor.camera", "apcl.sensor.lidar", "apcl.vehicle.state", "apcl.pipeline.dlq"], None),
    "gateway": ([], ["apcl.inference.results", "apcl.inference.logs"], None),
    "camera": (
        ["apcl.sensor.camera"], ["apcl.inference.results", "apcl.inference.logs", "apcl.pipeline.dlq"], "apcl-camera-detector",
    ),
    "detector": (["apcl.sensor.lidar"], ["apcl.lidar.objects", "apcl.pipeline.dlq"], "apcl-lidar-detector"),
    "fusion": (
        ["apcl.inference.results", "apcl.lidar.objects", "apcl.vehicle.state"],
        ["apcl.fusion.objects", "apcl.pipeline.dlq"], "apcl-live-fusion",
    ),
    "monitor": (["apcl.inference.logs"], [], "apcl-log-monitor"),
    "viewer": (["*"], [], None),
}


def bindings() -> list[AclBinding]:
    def allow(user: str, kind: ResourceType, name: str, operation: AclOperation, prefix: bool = False) -> AclBinding:
        pattern = ResourcePatternType.PREFIXED if prefix else ResourcePatternType.LITERAL
        return AclBinding(kind, name, pattern, f"User:{user}", "*", operation, AclPermissionType.ALLOW)

    rules = []
    for user, (reads, writes, group) in RIGHTS.items():
        rules += [allow(user, ResourceType.TOPIC, t, AclOperation.READ) for t in reads]
        rules += [allow(user, ResourceType.TOPIC, t, AclOperation.WRITE) for t in writes]
        if group:
            rules.append(allow(user, ResourceType.GROUP, group, AclOperation.READ, prefix=True))
    rules.append(allow("viewer", ResourceType.GROUP, "*", AclOperation.DESCRIBE))
    rules.append(allow("viewer", ResourceType.BROKER, "kafka-cluster", AclOperation.DESCRIBE))
    return rules


def set_rights(admin: AdminClient) -> None:
    """Exactly ``bindings()``: a right that is no longer listed is taken away."""
    everything = AclBindingFilter(
        ResourceType.ANY, None, ResourcePatternType.ANY, None, None, AclOperation.ANY, AclPermissionType.ANY,
    )
    present, wanted = set(admin.describe_acls(everything).result()), set(bindings())
    for old in present - wanted:
        as_filter = AclBindingFilter(
            old.restype, old.name, old.resource_pattern_type, old.principal, old.host, old.operation, old.permission_type,
        )
        for future in admin.delete_acls([as_filter]).values():
            future.result()
    if wanted - present:
        for future in admin.create_acls(list(wanted - present)).values():
            future.result()
    logger.info("Rights: %d set, %d added, %d taken away", len(wanted), len(wanted - present), len(present - wanted))


def set_limits(admin: AdminClient, names: set[str]) -> None:
    """The settings of topics that exist already."""
    wanted = [
        ConfigResource(ResourceType.TOPIC, t["name"], incremental_configs=[
            ConfigEntry(key, value, incremental_operation=AlterConfigOpType.SET)
            for key, value in (t["config"] | SIZE_LIMITS).items()
        ])
        for t in TOPICS if t["name"] in names
    ]
    if wanted:
        for future in admin.incremental_alter_configs(wanted).values():
            future.result()


def main() -> int:
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP_SERVERS} | kafka_login("admin", BOOTSTRAP_SERVERS))
    set_rights(admin)

    existing = set(admin.list_topics(timeout=10).topics.keys())
    logger.info("Existing topics: %s", existing)
    set_limits(admin, existing)

    to_create = [
        NewTopic(
            t["name"],
            num_partitions=t["partitions"],
            replication_factor=1,
            config=t["config"] | SIZE_LIMITS,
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
