"""Dataset adapter validation utilities.

Validates that SensorFrame objects produced by adapters satisfy the canonical
schema requirements. Used in the data pipeline and in CI tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .schema import (
    INGESTION_ONLY_FRAMES,
    Annotation,
    CameraData,
    CoordinateFrame,
    LiDARData,
    RadarData,
    SensorFrame,
)


class ValidationError(Exception):
    """Raised when a SensorFrame fails schema validation."""


def validate_sensor_frame(
    frame: SensorFrame,
    strict: bool = False,
    allow_ingestion_frames: bool = False,
) -> list[str]:
    """Validate a SensorFrame and return a list of warnings/errors.

    Args:
        frame:  The SensorFrame to validate.
        strict: If True, any warning is raised as ValidationError.
        allow_ingestion_frames: If True, ingestion-only frames (carla_world)
            are accepted. Leave False for anything past ingestion.

    Returns:
        A list of human-readable issue descriptions. Empty list = valid.
    """
    issues: list[str] = []

    # Required fields
    if not frame.dataset_id:
        issues.append("dataset_id is empty")
    if not frame.sequence_id:
        issues.append("sequence_id is empty")
    if not frame.frame_id:
        issues.append("frame_id is empty")
    if frame.timestamp < 0:
        issues.append(f"timestamp is negative: {frame.timestamp}")

    # At least one sensor must be present
    has_data = bool(frame.cameras) or frame.lidar is not None or bool(frame.radar)
    if not has_data:
        issues.append("SensorFrame has no camera, lidar, or radar data")

    # Validate cameras
    for cam_name, cam in frame.cameras.items():
        issues.extend(_validate_camera(cam_name, cam))

    # Validate lidar
    if frame.lidar is not None:
        issues.extend(_validate_lidar(frame.lidar, allow_ingestion_frames))

    # Validate radar
    for name, radar in frame.radar.items():
        issues.extend(_validate_radar(name, radar, allow_ingestion_frames))

    # Validate annotations
    for i, ann in enumerate(frame.annotations):
        issues.extend(_validate_annotation(i, ann, allow_ingestion_frames))

    if strict and issues:
        raise ValidationError(
            f"SensorFrame {frame.dataset_id}/{frame.sequence_id}/{frame.frame_id} "
            f"failed validation:\n" + "\n".join(f"  - {i}" for i in issues)
        )
    return issues


def _check_frame(path: str, value: Any, allow_ingestion_frames: bool) -> list[str]:
    """Check one coordinate_frame value (case-sensitive, enum members only)."""
    valid = [f.value for f in CoordinateFrame]
    if value is None or value == "":
        return [f"{path} is not set (must be one of {valid})"]
    try:
        frame = CoordinateFrame(value)
    except ValueError:
        return [f"{path}={value!r} is not a valid CoordinateFrame (must be one of {valid})"]
    if frame in INGESTION_ONLY_FRAMES and not allow_ingestion_frames:
        return [
            f"{path}={frame.value!r} is ingestion-only; convert to a ROS frame "
            f"(e.g. carla_to_ros_bbox) before fusion/storage"
        ]
    return []


def _check_extrinsic(path: str, mat: Any) -> list[str]:
    """Extrinsic must be None or a numeric 4x4 homogeneous matrix (last row 0,0,0,1)."""
    if mat is None:
        return []
    try:
        arr = np.asarray(mat, dtype=float)
    except (TypeError, ValueError):
        return [f"{path}.extrinsic_matrix must be a numeric 4×4 matrix"]
    if arr.shape != (4, 4):
        return [f"{path}.extrinsic_matrix must be 4×4 (got shape {arr.shape})"]
    if not np.all(np.isfinite(arr)):
        return [f"{path}.extrinsic_matrix contains non-finite values"]
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-9):
        return [f"{path}.extrinsic_matrix last row must be [0,0,0,1] (got {arr[3].tolist()})"]
    rot = arr[:3, :3]
    if (not np.allclose(rot @ rot.T, np.eye(3), rtol=0.0, atol=1e-6)
            or not np.isclose(np.linalg.det(rot), 1.0, rtol=0.0, atol=1e-6)):
        return [f"{path}.extrinsic_matrix is not a rigid transform "
                f"(rotation block must satisfy R·Rᵀ=I and det(R)=+1)"]
    return []


def _validate_camera(name: str, cam: CameraData) -> list[str]:
    issues: list[str] = []
    if not cam.image_uri:
        issues.append(f"camera[{name}].image_uri is empty")
    elif not cam.image_uri.startswith("file://"):
        issues.append(f"camera[{name}].image_uri must start with file:// (got {cam.image_uri!r})")
    if cam.width <= 0:
        issues.append(f"camera[{name}].width={cam.width} must be positive")
    if cam.height <= 0:
        issues.append(f"camera[{name}].height={cam.height} must be positive")
    issues.extend(_check_extrinsic(f"camera[{name}]", cam.extrinsic_matrix))
    if cam.intrinsic_matrix is not None:
        mat = cam.intrinsic_matrix
        if len(mat) != 3 or any(len(row) != 3 for row in mat):
            issues.append(f"camera[{name}].intrinsic_matrix must be 3×3")
        elif mat[0][0] <= 0 or mat[1][1] <= 0:
            issues.append(f"camera[{name}] focal lengths must be positive")
    return issues


def _validate_lidar(lidar: LiDARData, allow_ingestion_frames: bool = False) -> list[str]:
    issues: list[str] = []
    if not lidar.point_cloud_uri:
        issues.append("lidar.point_cloud_uri is empty")
    elif not lidar.point_cloud_uri.startswith("file://"):
        issues.append(
            f"lidar.point_cloud_uri must start with file:// (got {lidar.point_cloud_uri!r})"
        )
    valid_formats = {"kitti_bin", "pcd", "npy", "numpy_structured", "nuscenes_pcd",
                     "waymo_range_image", "feather"}
    if lidar.point_cloud_format not in valid_formats:
        issues.append(
            f"lidar.point_cloud_format={lidar.point_cloud_format!r} "
            f"not in known formats: {valid_formats}"
        )
    if lidar.num_points is not None and lidar.num_points < 0:
        issues.append(f"lidar.num_points={lidar.num_points} must be non-negative")
    issues.extend(_check_extrinsic("lidar", lidar.extrinsic_matrix))
    issues.extend(_check_frame("lidar.coordinate_frame", lidar.coordinate_frame,
                               allow_ingestion_frames))
    return issues


def _validate_radar(name: str, radar: RadarData, allow_ingestion_frames: bool = False) -> list[str]:
    return _check_extrinsic(f"radar[{name}]", radar.extrinsic_matrix) + _check_frame(
        f"radar[{name}].coordinate_frame", radar.coordinate_frame, allow_ingestion_frames)


def validate_annotation(ann: Annotation, allow_ingestion_frames: bool = False) -> list[str]:
    """Validate a single Annotation. Returns a list of issue descriptions."""
    return _validate_annotation(0, ann, allow_ingestion_frames)


def _validate_annotation(
    idx: int, ann: Annotation, allow_ingestion_frames: bool = False
) -> list[str]:
    issues: list[str] = []
    if not ann.class_name:
        issues.append(f"annotations[{idx}].class_name is empty")
    if ann.bbox_2d is not None:
        b = ann.bbox_2d
        if b.x_min >= b.x_max or b.y_min >= b.y_max:
            issues.append(
                f"annotations[{idx}].bbox_2d is degenerate: "
                f"[{b.x_min},{b.y_min},{b.x_max},{b.y_max}]"
            )
    if ann.bbox_3d is not None:
        b = ann.bbox_3d
        for dim, val in [("length", b.length), ("width", b.width), ("height", b.height)]:
            if val <= 0:
                issues.append(f"annotations[{idx}].bbox_3d.{dim}={val} must be positive")
        issues.extend(_check_frame(f"annotations[{idx}].bbox_3d.coordinate_frame",
                                   b.coordinate_frame, allow_ingestion_frames))
    return issues


def validate_sequence_split_integrity(sequences: list[str], split: str) -> list[str]:
    """Check that a list of sequence IDs looks like a proper split.

    Flags potential issues but cannot guarantee correctness — the caller
    must cross-check against the official split manifest.
    """
    issues: list[str] = []
    if not sequences:
        issues.append(f"Split '{split}' is empty — no sequences found")
    seen = set()
    for s in sequences:
        if s in seen:
            issues.append(f"Duplicate sequence in split '{split}': {s!r}")
        seen.add(s)
    return issues


def validate_manifest_yaml(manifest: dict) -> list[str]:
    """Validate a parsed dataset manifest dict against required fields."""
    required = ["id", "name", "version", "tier", "source_url", "license", "sensors",
                "annotation_types", "tasks", "access_requirements", "coordinate_frame"]
    issues: list[str] = []
    for field in required:
        if field not in manifest:
            issues.append(f"Manifest missing required field: '{field}'")
    if "sensors" in manifest and not isinstance(manifest["sensors"], list):
        issues.append("manifest.sensors must be a list")
    if "tasks" in manifest and not isinstance(manifest["tasks"], list):
        issues.append("manifest.tasks must be a list")
    return issues
