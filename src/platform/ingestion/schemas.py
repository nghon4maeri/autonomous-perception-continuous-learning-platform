"""Kafka message contracts: schema loading, validation and message builders.

The JSON Schema files in ``schemas/kafka/<topic>.schema.json`` are the source of truth
(the design notes only illustrates them). Producers validate every payload with
``validate_message`` before it reaches the broker.

URI policy (ADR-014): messages carry the MinIO location in ``object_uri`` (``s3://``).
``file://`` URIs only exist inside ``SensorFrame`` and never appear on the wire.

Coordinate frames: camera messages are always ``coordinate_frame="camera"``; lidar messages
carry the frame of the LiDAR data (the schema only admits ``"lidar"``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from datasets.adapters.schema import CoordinateFrame, SensorFrame
from src.common.types import Detection, TrackedObject

SCHEMA_VERSION = "1.0"

_SCHEMA_DIR = Path(__file__).resolve().parents[3] / "schemas" / "kafka"


class MessageSchemaError(ValueError):
    """A payload violates the JSON Schema of its Kafka topic."""


@cache
def load_schema(topic: str) -> dict[str, Any]:
    """Return the parsed JSON Schema for ``topic`` (cached)."""
    path = _SCHEMA_DIR / f"{topic}.schema.json"
    if not path.is_file():
        raise ValueError(f"No Kafka schema for topic {topic!r} (expected {path})")
    return json.loads(path.read_text())


@cache
def _validator(topic: str) -> Draft202012Validator:
    return Draft202012Validator(load_schema(topic))


def _format_path(parts: Sequence[Any]) -> str:
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else f".{p}"
    return out.lstrip(".") or "<root>"


def _non_finite_paths(obj: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """JSON paths of every NaN/+-inf float anywhere in ``obj`` (strict JSON forbids them)."""
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [path]
    found: list[tuple[Any, ...]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_non_finite_paths(v, (*path, k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(_non_finite_paths(v, (*path, i)))
    return found


def sanitize_non_finite(obj: Any) -> Any:
    """Copy of ``obj`` with NaN/+-inf floats replaced by their string form ("nan", "inf")."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_non_finite(v) for v in obj]
    return obj


def validate_message(topic: str, payload: dict[str, Any]) -> None:
    """Raise MessageSchemaError (naming topic and JSON path) if ``payload`` is invalid.

    NaN and +-inf are rejected anywhere in the payload (they are not valid JSON).
    """
    bad = _non_finite_paths(payload)
    if bad:
        shown = ", ".join(_format_path(p) for p in bad[:5])
        raise MessageSchemaError(
            f"Invalid message for topic {topic!r}: non-finite number (NaN/inf) at {shown}"
        )
    errors = sorted(_validator(topic).iter_errors(payload), key=lambda e: list(e.absolute_path))
    if not errors:
        return
    details = "; ".join(f"{_format_path(e.absolute_path)}: {e.message}" for e in errors[:5])
    more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
    raise MessageSchemaError(f"Invalid message for topic {topic!r}: {details}{more}")


# --------------------------------------------------------------------------- builders


def build_camera_message(frame: SensorFrame, camera_id: str, object_uri: str) -> dict[str, Any]:
    """apcl.sensor.camera payload. coordinate_frame is always "camera" (optical frame)."""
    cam = frame.cameras[camera_id]
    msg: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(frame.timestamp),
        "dataset_id": frame.dataset_id,
        "sequence_id": frame.sequence_id,
        "frame_id": frame.frame_id,
        "camera_id": camera_id,
        "object_uri": object_uri,
        "width": int(cam.width),
        "height": int(cam.height),
        "coordinate_frame": CoordinateFrame.CAMERA.value,
    }
    if cam.intrinsic_matrix is not None:
        msg["intrinsic_matrix"] = [[float(v) for v in row] for row in cam.intrinsic_matrix]
    return msg


def build_lidar_message(frame: SensorFrame, object_uri: str) -> dict[str, Any]:
    """apcl.sensor.lidar payload. coordinate_frame is taken from the frame's LiDARData."""
    if frame.lidar is None:
        raise ValueError(f"Frame {frame.sequence_id}/{frame.frame_id} has no lidar data")
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(frame.timestamp),
        "dataset_id": frame.dataset_id,
        "sequence_id": frame.sequence_id,
        "frame_id": frame.frame_id,
        "object_uri": object_uri,
        "point_cloud_format": frame.lidar.point_cloud_format,
        "coordinate_frame": CoordinateFrame(frame.lidar.coordinate_frame).value,
    }


def _clamp_unit(value: float) -> float:
    """Clamp float rounding noise (e.g. 1.0000001) into [0, 1]; NaN/inf stay (and are rejected)."""
    return min(1.0, max(0.0, value)) if math.isfinite(value) else value


def build_inference_message(
    *,
    sequence_id: str,
    frame_id: str,
    timestamp: float,
    model: str,
    model_version: str,
    detections: Sequence[Detection],
    tracks: Sequence[TrackedObject] | None = None,
) -> dict[str, Any]:
    """apcl.inference.results payload (bbox_2d: absolute pixels x1, y1, x2, y2, image plane).

    ``tracking_id`` (always a string) is taken from the track associated with the detection:
    by ``TrackedObject.det_index`` (row in ``detections``) when the tracker reports it, else by
    identical bbox and class_id. Detections without a track omit the key.
    """
    track_ids: dict[tuple[int, tuple[float, ...]], str] = {}
    by_index: dict[int, str] = {}
    for t in tracks or ():
        track_ids.setdefault((t.class_id, tuple(t.bbox)), str(t.track_id))
        di = getattr(t, "det_index", None)
        if di is not None and 0 <= di < len(detections):
            by_index.setdefault(di, str(t.track_id))

    dets: list[dict[str, Any]] = []
    for i, d in enumerate(detections):
        item: dict[str, Any] = {
            "class_id": int(d.class_id),
            "class_name": d.class_name,
            "confidence": _clamp_unit(float(d.confidence)),
            "bbox_2d": [float(v) for v in d.bbox],
        }
        tid = by_index.get(i) or track_ids.get((d.class_id, tuple(d.bbox)))
        if tid is not None:
            item["tracking_id"] = tid
        dets.append(item)
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": float(timestamp),
        "sequence_id": sequence_id,
        "frame_id": frame_id,
        "model": model,
        "model_version": model_version,
        "detections": dets,
    }


def build_inference_log_message(
    *,
    request_id: str,
    timestamp: float,
    model: str,
    model_version: str,
    latency_ms: float,
    status: str,
    image_stats: dict[str, Any] | None,
    sequence_id: str,
    frame_id: str,
    object_uri: str | None = None,
    vlm_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """apcl.inference.logs payload (one per request; predictions stay in apcl.inference.results).

    ``result_ref`` (sequence_id, frame_id) joins this log to the results message. ``object_uri``
    is ``s3://`` or None (request not sampled). ``vlm_analysis`` is omitted when None.
    Not validated here: ``SensorProducer.publish_inference_log`` validates before sending.
    """
    msg: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "timestamp": float(timestamp),
        "object_uri": object_uri,
        "model": model,
        "model_version": model_version,
        "latency_ms": float(latency_ms),
        "status": status,
        "image_stats": image_stats,
        "result_ref": {"sequence_id": sequence_id, "frame_id": frame_id},
    }
    if vlm_analysis is not None:
        msg["vlm_analysis"] = vlm_analysis
    return msg
