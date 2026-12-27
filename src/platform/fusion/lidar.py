"""The 3D detector between Kafka topics.

In:  ``apcl.sensor.lidar`` (where a scan is stored). Out: ``apcl.lidar.objects`` (boxes in the ego frame), which live fusion reads.

A scan without any object also gives a message: live fusion must know that the LiDAR works and saw nothing.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from src.fusion.tracker import Detection3D
from src.platform.fusion.service import build_lidar_objects_message
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import validate_message
from src.platform.observability.metrics import LidarDetectorMetrics

logger = logging.getLogger(__name__)

INPUT = TOPICS["lidar"]
RAW_BUCKET = "apcl-raw"
MIN_POINTS = 100  # a blocked or broken LiDAR gives fewer, an empty road still gives thousands
MAX_SCAN_BYTES = 16 * 500_000  # 500000 points; a scan of KITTI has about 120000
_ADDRESS = re.compile(rf"s3://{RAW_BUCKET}/(.+)")


def read_from(client: Any) -> Callable[[str], bytes]:
    """Reads scans from the raw bucket and from nowhere else: the address comes from a message."""

    def read(uri: str) -> bytes:
        match = _ADDRESS.fullmatch(uri)
        if match is None:
            raise ValueError(f"a scan must be in the bucket {RAW_BUCKET}, not at {uri:.200}")
        answer = client.get_object(Bucket=RAW_BUCKET, Key=match[1])
        if answer["ContentLength"] > MAX_SCAN_BYTES:
            raise ValueError(f"a scan of {answer['ContentLength']} bytes is too large")
        return answer["Body"].read()

    return read


def points_of(content: bytes) -> np.ndarray:
    """(n, 4): x, y, z in the LiDAR frame and the intensity, from the format of KITTI. Points that are not finite, or lie in the
    sensor (no echo), are left out. A scan with hardly any other point is refused: it must not pass for a free road."""
    if not content or len(content) % 16:
        raise ValueError(f"a scan has 16 bytes for each point, got {len(content)} bytes")
    points = np.frombuffer(content, dtype="<f4").reshape(-1, 4)
    points = points[np.isfinite(points).all(axis=1) & points[:, :3].any(axis=1)]
    if len(points) < MIN_POINTS:
        raise ValueError(f"the scan has only {len(points)} usable points")
    return points


class LidarService:
    """``detect``: points (n, 4) in the ego frame -> objects in the ego frame. ``position``: of the LiDAR in the ego frame, to
    which it is not turned."""

    def __init__(
        self,
        producer: SensorProducer,
        detect: Callable[[np.ndarray], list[Detection3D]],
        read: Callable[[str], bytes],
        *,
        position: tuple[float, float, float],
        model: str,
        model_version: str,
        metrics: LidarDetectorMetrics | None = None,
    ) -> None:
        self.producer, self.detect, self.read = producer, detect, read
        self.shift = np.array([*position, 0.0], dtype=np.float32)
        self.model, self.model_version = model, model_version
        self.metrics = metrics or LidarDetectorMetrics()

    def handle(self, topic: str, message: dict[str, Any]) -> bool:
        """Never raises because of a scan: the next one is there in a tenth of a second. -> whether a result was sent"""
        start = time.perf_counter()
        try:
            validate_message(topic, message)
            if message["point_cloud_format"] != "kitti_bin":
                raise ValueError(f"unknown format of the scan: {message['point_cloud_format']:.100}")
            objects = self.detect(points_of(self.read(message["object_uri"])) + self.shift)
            self.producer.publish_lidar_objects(build_lidar_objects_message(
                sequence_id=message["sequence_id"], frame_id=message["frame_id"], timestamp=message["timestamp"],
                model=self.model, model_version=self.model_version, objects=objects,
            ))
        except Exception as exc:
            self.metrics.scans.labels(status="failed").inc()
            logger.warning("scan not used: %.300s", exc)
            self._bury(topic, message, exc)
            return False
        self.metrics.scans.labels(status="ok").inc()
        self.metrics.objects.inc(len(objects))
        self.metrics.compute.observe(time.perf_counter() - start)
        return True

    def _bury(self, topic: str, message: Any, exc: Exception) -> None:
        try:
            self.producer.publish_dlq(topic, message if isinstance(message, dict) else {"value": message}, str(exc))
        except Exception:
            logger.exception("the dead letter for a scan was not sent")
