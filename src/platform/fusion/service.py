"""Live fusion between Kafka topics.

In:  ``apcl.inference.results`` (camera boxes), ``apcl.lidar.objects`` (3D boxes, ego frame), ``apcl.vehicle.state``.
Out: ``apcl.fusion.objects``, one message for every measurement that was used.

Every drive (``sequence_id``) has its own tracker. The three topics have no common order, ``LiveFusion`` restores it. The
state of a drive is only in memory: after a restart its objects get new names.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection
from src.fusion.calibration.camera import Camera
from src.fusion.live import SOURCES, LiveConfig, LiveFusion, Scene, VehicleState
from src.fusion.risk.assessment import RiskLevel
from src.fusion.tracker import Detection3D
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import SCHEMA_VERSION, validate_message
from src.platform.observability.metrics import LiveFusionMetrics

logger = logging.getLogger(__name__)

INPUTS = (TOPICS["inference"], TOPICS["lidar_objects"], TOPICS["vehicle"])
_LEVELS = list(RiskLevel)  # from harmless to dangerous


def build_vehicle_state_message(sequence_id: str, state: VehicleState) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(state.timestamp),
        "sequence_id": sequence_id,
        "coordinate_frame": CoordinateFrame(state.coordinate_frame).value,
        "pose": state.pose.tolist(),
        "velocity": state.velocity.tolist(),
    }


def build_lidar_objects_message(
    *, sequence_id: str, frame_id: str, timestamp: float, model: str, model_version: str, objects: list[Detection3D]
) -> dict[str, Any]:
    """Boxes in the ego frame, yaw in radians."""
    names = ("center_x", "center_y", "center_z", "length", "width", "height", "yaw")
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(timestamp),
        "sequence_id": sequence_id,
        "frame_id": frame_id,
        "model": model,
        "model_version": model_version,
        "objects": [
            {
                "class_name": o.class_name,
                "confidence": float(o.confidence),
                "bbox_3d": {
                    **{n: float(getattr(o.box, n)) for n in names},
                    "coordinate_frame": CoordinateFrame(o.box.coordinate_frame).value,
                },
            }
            for o in objects
        ],
    }


def build_fusion_message(sequence_id: str, scene: Scene) -> dict[str, Any]:
    """apcl.fusion.objects payload. Everything is in ``scene.coordinate_frame`` (odom or map)."""
    objects = [
        {
            "tracking_id": t.track_id,
            "class_name": t.class_name,
            "position": t.position.tolist(),
            "position_std_m": float(np.sqrt(np.linalg.eigvalsh(t.covariance[:2, :2])[-1])),
            "velocity": t.velocity.tolist(),
            "heading": None if t.heading is None else float(t.heading),
            "size": None if t.size is None else [float(v) for v in t.size],
            "risk": {
                "level": r.level.value,
                "closest_gap_m": max(0.0, float(r.closest_gap_m)),
                "time_to_closest_s": float(r.time_to_closest_s),
                "ttc_s": None if r.ttc_s is None else float(r.ttc_s),
                "probability": float(r.probability),
            },
        }
        for t, r in zip(scene.tracks, scene.risks, strict=True)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(scene.timestamp),
        "sequence_id": sequence_id,
        "coordinate_frame": CoordinateFrame(scene.coordinate_frame).value,
        "sensor": scene.sensor,
        "level": max((r.level for r in scene.risks), key=_LEVELS.index, default=RiskLevel.NONE).value,
        "objects": objects,
    }


@dataclass
class _Drive:
    fusion: LiveFusion
    seen: float
    counted: dict[str, int]
    unchecked: int = 0
    silent: frozenset[str] = frozenset()


class FusionService:
    """``classes``: name of a class in the camera or LiDAR messages -> common name. Other classes are left out, because
    the tracker only puts a camera box and a LiDAR box together when their names are equal."""

    def __init__(
        self,
        producer: SensorProducer,
        camera: Camera,
        classes: Mapping[str, str],
        *,
        frame: CoordinateFrame = CoordinateFrame.ODOM,
        config: LiveConfig | None = None,
        metrics: LiveFusionMetrics | None = None,
        max_drives: int = 16,
        idle_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.producer, self.camera, self.classes = producer, camera, dict(classes)
        self.frame, self.config = frame, config or LiveConfig()
        self.metrics = metrics or LiveFusionMetrics()
        self.max_drives, self.idle_s, self.clock = max_drives, idle_s, clock
        self._drives: dict[str, _Drive] = {}

    def handle(self, topic: str, message: dict[str, Any]) -> int:
        """Use one message. One that breaks its contract goes to the dead letters. Returns the scenes sent.

        Never raises because of a message: the other drives must go on."""
        start = time.perf_counter()
        try:
            validate_message(topic, message)
            drive = self._drive(message["sequence_id"])
            scenes = [] if drive is None else self._add(drive.fusion, topic, message)
        except Exception as exc:  # whatever a message can cause
            self.metrics.dropped.labels(reason="invalid").inc()
            logger.warning("message on %s not used: %.300s", topic, exc)
            self._bury(topic, message, exc)
            return 0
        sent = 0
        if drive is not None:
            sent = self._send(message["sequence_id"], drive, scenes)
            self._look_for_silence(message["sequence_id"], drive)
        self.metrics.compute.observe(time.perf_counter() - start)
        return sent

    def close_idle(self, everything: bool = False) -> None:
        """End the drives that sent nothing for ``idle_s`` seconds, or all of them."""
        now = self.clock()
        for sequence_id, drive in list(self._drives.items()):
            if everything or now - drive.seen > self.idle_s:
                del self._drives[sequence_id]
                self._send(sequence_id, drive, drive.fusion.flush())
        self._count_silent()

    def _look_for_silence(self, sequence_id: str, drive: _Drive) -> None:
        silent = drive.fusion.silent()
        if silent != drive.silent:
            for source in sorted(silent - drive.silent):
                logger.error("drive %r: nothing usable comes from the %s any more", sequence_id, source)
                self.metrics.silences.labels(source=source).inc()
            for source in sorted(drive.silent - silent):
                logger.warning("drive %r: the %s is back", sequence_id, source)
            drive.silent = silent
            self._count_silent()

    def _count_silent(self) -> None:
        for source in SOURCES:
            self.metrics.silent.labels(source=source).set(sum(source in d.silent for d in self._drives.values()))

    def _bury(self, topic: str, message: Any, exc: Exception) -> None:
        try:
            self.producer.publish_dlq(topic, message if isinstance(message, dict) else {"value": message}, str(exc))
        except Exception:
            logger.exception("the dead letter for a message on %s was not sent", topic)

    def _drive(self, sequence_id: str) -> _Drive | None:
        drive = self._drives.get(sequence_id)
        if drive is None:
            if len(self._drives) >= self.max_drives:
                self.close_idle()
            if len(self._drives) >= self.max_drives:
                self.metrics.dropped.labels(reason="too_many_drives").inc()
                return None
            drive = self._drives[sequence_id] = _Drive(LiveFusion(self.camera, self.frame, self.config), 0.0, {})
        drive.seen = self.clock()
        return drive

    def _add(self, fusion: LiveFusion, topic: str, m: dict[str, Any]) -> list[Scene]:
        if topic == TOPICS["vehicle"]:
            return fusion.add_state(
                VehicleState(m["timestamp"], np.array(m["pose"]), np.array(m["velocity"]), CoordinateFrame(m["coordinate_frame"]))
            )
        if topic == TOPICS["lidar_objects"]:
            return fusion.add_lidar(m["timestamp"], [
                Detection3D(
                    self.classes[o["class_name"]], o["confidence"],
                    BoundingBox3D(**{**o["bbox_3d"], "coordinate_frame": CoordinateFrame(o["bbox_3d"]["coordinate_frame"])}),
                )
                for o in m["objects"] if o["class_name"] in self.classes
            ])
        return fusion.add_camera(m["timestamp"], [
            Detection(d["class_id"], self.classes[d["class_name"]], d["confidence"], d["bbox_2d"])
            for d in m["detections"] if d["class_name"] in self.classes
        ])

    def _send(self, sequence_id: str, drive: _Drive, scenes: list[Scene]) -> int:
        for reason, count in drive.fusion.dropped.items():
            self.metrics.dropped.labels(reason=reason).inc(count - drive.counted.get(reason, 0))
        drive.counted = dict(drive.fusion.dropped)
        self.metrics.unchecked.inc(drive.fusion.unchecked - drive.unchecked)
        drive.unchecked = drive.fusion.unchecked
        sent = 0
        for scene in scenes:
            try:
                message = build_fusion_message(sequence_id, scene)
                self.producer.publish_fusion_objects(message)
            except Exception:  # a value that the contract does not allow, or a full queue
                self.metrics.dropped.labels(reason="failed").inc()
                logger.exception("the scene at %s of drive %r was not sent", scene.timestamp, sequence_id)
                continue
            self.metrics.scenes.labels(level=message["level"]).inc()
            sent += 1
        return sent
