"""Canonical sensor and annotation schema for APCL dataset adapters.

All dataset adapters must convert their native formats to these dataclasses.
Missing data must be represented as None, never fabricated or zero-filled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union
import numpy as np


class SensorType(str, Enum):
    CAMERA = "camera"
    LIDAR = "lidar"
    RADAR = "radar"
    IMU = "imu"
    GPS = "gps"


class AnnotationType(str, Enum):
    BBOX_2D = "bbox_2d"
    BBOX_3D = "bbox_3d"
    SEGMENTATION_SEMANTIC = "segmentation_semantic"
    SEGMENTATION_INSTANCE = "segmentation_instance"
    KEYPOINT = "keypoint"
    LANE = "lane"


class CoordinateFrame(str, Enum):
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
    coordinate_frame: Union[CoordinateFrame, str]  # must be a CoordinateFrame value
    # Optional velocity for datasets that provide it (nuScenes, Waymo)
    velocity_x: Optional[float] = None
    velocity_y: Optional[float] = None


@dataclass
class Annotation:
    """Single object annotation. Fields not available in the source dataset stay None."""
    class_id: int
    class_name: str
    bbox_2d: Optional[BoundingBox2D] = None
    bbox_3d: Optional[BoundingBox3D] = None
    # Pixel mask stored as a URI reference — do not hold full masks in memory
    segmentation_mask_uri: Optional[str] = None
    tracking_id: Optional[str] = None
    # Source-reported confidence; None when these are ground-truth labels
    confidence: Optional[float] = None
    # Occlusion level: 0=fully visible, 1=partly occluded, 2=largely occluded (KITTI convention)
    occlusion: Optional[int] = None
    truncation: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraData:
    """Single camera frame."""
    image_uri: str           # URI to the image file (local path or MinIO URI)
    width: int
    height: int
    # 3×3 intrinsic matrix, row-major
    intrinsic_matrix: Optional[List[List[float]]] = None
    # Distortion coefficients [k1, k2, p1, p2, k3] (OpenCV convention)
    distortion_coefficients: Optional[List[float]] = None
    # 4×4 extrinsic matrix: sensor → ego vehicle
    extrinsic_matrix: Optional[List[List[float]]] = None


@dataclass
class LiDARData:
    """Single LiDAR scan."""
    point_cloud_uri: str     # URI to .bin / .pcd / .npy file
    point_cloud_format: str  # "kitti_bin" | "pcd" | "npy" | "numpy_structured"
    num_points: Optional[int] = None
    coordinate_frame: Union[CoordinateFrame, str] = CoordinateFrame.LIDAR
    # 4×4 extrinsic: lidar → ego vehicle
    extrinsic_matrix: Optional[List[List[float]]] = None
    # Intensity range, if known
    intensity_range: Optional[tuple] = None


@dataclass
class RadarData:
    """Single RADAR scan."""
    radar_uri: str
    coordinate_frame: Union[CoordinateFrame, str] = CoordinateFrame.RADAR
    num_detections: Optional[int] = None
    extrinsic_matrix: Optional[List[List[float]]] = None


@dataclass
class IMUData:
    """Single IMU measurement."""
    # Linear acceleration in m/s² [x, y, z]
    acceleration: Optional[List[float]] = None
    # Angular velocity in rad/s [roll_rate, pitch_rate, yaw_rate]
    angular_velocity: Optional[List[float]] = None
    # Quaternion [w, x, y, z] when available
    orientation: Optional[List[float]] = None


@dataclass
class GPSData:
    """Single GPS fix."""
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None
    # Speed in m/s when available
    speed: Optional[float] = None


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
    cameras: Dict[str, CameraData] = field(default_factory=dict)
    lidar: Optional[LiDARData] = None
    radar: Dict[str, RadarData] = field(default_factory=dict)
    imu: Optional[IMUData] = None
    gps: Optional[GPSData] = None
    # Ground-truth annotations (may be absent for test splits)
    annotations: List[Annotation] = field(default_factory=list)
    # Ego-vehicle pose in world frame (4×4 matrix) when available
    ego_pose: Optional[List[List[float]]] = None
    # Free-form metadata for dataset-specific fields
    extra: Dict[str, Any] = field(default_factory=dict)
