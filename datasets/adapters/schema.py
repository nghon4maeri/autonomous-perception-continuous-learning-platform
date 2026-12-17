"""Canonical sensor and annotation schema for APCL dataset adapters.

All dataset adapters must convert their native formats to these dataclasses.
Missing data must be represented as None, never fabricated or zero-filled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SensorType(StrEnum):
    CAMERA = "camera"
    LIDAR = "lidar"
    RADAR = "radar"
    IMU = "imu"
    GPS = "gps"


class AnnotationType(StrEnum):
    BBOX_2D = "bbox_2d"
    BBOX_3D = "bbox_3d"
    SEGMENTATION_SEMANTIC = "segmentation_semantic"
    SEGMENTATION_INSTANCE = "segmentation_instance"
    KEYPOINT = "keypoint"
    LANE = "lane"


class CoordinateFrame(StrEnum):
    """Canonical coordinate frame identifiers for 3D data.

    camera:      X=right, Y=down, Z=forward (optical frame)
    lidar:       sensor frame of the LiDAR (dataset-specific axes, see manifest)
    radar:       sensor frame of the RADAR
    ego:         ego/vehicle frame (X fwd, Y left, Z up)
    base_link / odom / map: ROS frames, right-handed, X fwd, Y left, Z up
                 (REP-103 axes, REP-105 hierarchy)
    carla_world: Unreal Engine left-handed data (X fwd, Y right, Z up, yaw in
                 degrees) not yet converted — world boxes and raw CARLA sensor
                 clouds alike. May only exist during ingestion; it must be
                 converted (see transforms.carla_to_ros_bbox) before fusion
                 or storage in Silver.
    """
    CAMERA = "camera"
    LIDAR = "lidar"
    RADAR = "radar"
    EGO = "ego"
    BASE_LINK = "base_link"
    ODOM = "odom"
    MAP = "map"
    CARLA_WORLD = "carla_world"


# Frames that are only legal while a frame is being ingested.
INGESTION_ONLY_FRAMES = frozenset({CoordinateFrame.CARLA_WORLD})


@dataclass
class BoundingBox2D:
    """Axis-aligned 2D bounding box in pixel coordinates."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


@dataclass
class BoundingBox3D:
    """3D bounding box in sensor or ego-vehicle coordinate frame.

    center_x/y/z: box center in meters
    length/width/height: box dimensions in meters (length=along heading)
    yaw: rotation around vertical axis in radians (right-hand rule)
    """
    center_x: float
    center_y: float
    center_z: float
    length: float
    width: float
    height: float
    yaw: float
    coordinate_frame: CoordinateFrame | str  # must be a CoordinateFrame value
    # Optional velocity for datasets that provide it (nuScenes, Waymo)
    velocity_x: float | None = None
    velocity_y: float | None = None


@dataclass
class Annotation:
    """Single object annotation. Fields not available in the source dataset stay None."""
    class_id: int
    class_name: str
    bbox_2d: BoundingBox2D | None = None
    bbox_3d: BoundingBox3D | None = None
    # Pixel mask stored as a URI reference — do not hold full masks in memory
    segmentation_mask_uri: str | None = None
    tracking_id: str | None = None
    # Source-reported confidence; None when these are ground-truth labels
    confidence: float | None = None
    # Occlusion level: 0=fully visible, 1=partly occluded, 2=largely occluded (KITTI convention)
    occlusion: int | None = None
    truncation: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _check_extrinsic_shape(owner: str, mat: object) -> None:
    """Raise ValueError unless ``mat`` is None or a 4x4 nested sequence (shape only;
    rigidity is checked in validate_sensor_frame)."""
    if mat is None:
        return
    try:
        ok = len(mat) == 4 and all(len(row) == 4 for row in mat)  # type: ignore[arg-type]
    except TypeError:
        ok = False
    if not ok:
        raise ValueError(f"{owner}.extrinsic_matrix must be 4×4 (sensor → ego), got {mat!r}")


@dataclass
class CameraData:
    """Single camera frame."""
    image_uri: str           # URI to the image file (local path or MinIO URI)
    width: int
    height: int
    # 3×3 intrinsic matrix, row-major
    intrinsic_matrix: list[list[float]] | None = None
    # Distortion coefficients [k1, k2, p1, p2, k3] (OpenCV convention)
    distortion_coefficients: list[float] | None = None
    # 4×4 extrinsic matrix: sensor → ego vehicle
    extrinsic_matrix: list[list[float]] | None = None

    def __post_init__(self) -> None:
        _check_extrinsic_shape("CameraData", self.extrinsic_matrix)


@dataclass
class LiDARData:
    """Single LiDAR scan."""
    point_cloud_uri: str     # URI to .bin / .pcd / .npy file
    point_cloud_format: str  # "kitti_bin" | "pcd" | "npy" | "numpy_structured"
    num_points: int | None = None
    coordinate_frame: CoordinateFrame | str = CoordinateFrame.LIDAR
    # 4×4 extrinsic: lidar → ego vehicle
    extrinsic_matrix: list[list[float]] | None = None
    # Intensity range, if known
    intensity_range: tuple | None = None

    def __post_init__(self) -> None:
        _check_extrinsic_shape("LiDARData", self.extrinsic_matrix)


@dataclass
class RadarData:
    """Single RADAR scan."""
    radar_uri: str
    coordinate_frame: CoordinateFrame | str = CoordinateFrame.RADAR
    num_detections: int | None = None
    extrinsic_matrix: list[list[float]] | None = None

    def __post_init__(self) -> None:
        _check_extrinsic_shape("RadarData", self.extrinsic_matrix)


@dataclass
class IMUData:
    """Single IMU measurement."""
    # Linear acceleration in m/s² [x, y, z]
    acceleration: list[float] | None = None
    # Angular velocity in rad/s [roll_rate, pitch_rate, yaw_rate]
    angular_velocity: list[float] | None = None
    # Quaternion [w, x, y, z] when available
    orientation: list[float] | None = None


@dataclass
class GPSData:
    """Single GPS fix."""
    latitude: float | None = None
    longitude: float | None = None
    altitude: float | None = None
    # Speed in m/s when available
    speed: float | None = None


@dataclass
class SensorFrame:
    """One synchronised multi-modal sample from a dataset.

    The canonical unit passed between adapters, the pipeline, and training code.
    Fields not available in the source dataset remain None.
    """
    dataset_id: str          # e.g. "kitti", "nuscenes"
    sequence_id: str         # sequence / scene / clip identifier
    frame_id: str            # unique frame identifier within the sequence
    timestamp: float         # Unix epoch seconds (float for sub-second precision)
    # Sensor payloads — only populated modalities are non-None
    cameras: dict[str, CameraData] = field(default_factory=dict)
    lidar: LiDARData | None = None
    radar: dict[str, RadarData] = field(default_factory=dict)
    imu: IMUData | None = None
    gps: GPSData | None = None
    # Ground-truth annotations (may be absent for test splits)
    annotations: list[Annotation] = field(default_factory=list)
    # Ego-vehicle pose in world frame (4×4 matrix) when available
    ego_pose: list[list[float]] | None = None
    # Free-form metadata for dataset-specific fields
    extra: dict[str, Any] = field(default_factory=dict)
