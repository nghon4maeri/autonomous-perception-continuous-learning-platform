"""CARLA synthetic data adapter for APCL.

CARLA is a simulator, not a static dataset. This adapter reads data that was
previously recorded from CARLA using the APCL data collection scripts.

Expected output directory layout (produced by APCL CARLA collection scripts):
  <root>/
    <scenario_name>/
      <run_id>/
        metadata.json        # scenario config, seed, weather, sensor config
        rgb/
          {frame:08d}.png
        depth/
          {frame:08d}.png
        semantic_seg/
          {frame:08d}.png
        lidar/
          {frame:08d}.bin    # same format as KITTI (float32 N×4), but left-handed (Y right)
        lidar_ros/
          {frame:08d}.bin    # right-handed copy, written by scripts/convert_carla_lidar.py
        radar/
          {frame:08d}.json
        imu/
          {frame:08d}.json
        gnss/
          {frame:08d}.json
        labels/
          {frame:08d}.json   # ground truth 3D boxes; also the time and the ego vehicle when recorded

Sensor configuration is recorded in metadata.json.
Splits for CARLA data are by (scenario_name, run_id), never by frame.

Reference: https://carla.readthedocs.io/
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox3D,
    CameraData,
    CoordinateFrame,
    GPSData,
    IMUData,
    LiDARData,
    SensorFrame,
)
from ..transforms import carla_to_ros_bbox, carla_to_ros_pose
from ..uri import to_file_uri
from .lidar import converted_scan

logger = logging.getLogger(__name__)

CARLA_CLASSES = [
    "Vehicle", "Walker", "TrafficLight", "TrafficSign",
    "Static", "Dynamic", "Other",
]


def _lidar_to_ego(metadata: dict) -> list[list[float]] | None:
    """4x4, lidar -> ego, both right-handed (X forward, Y left, Z up). The recorder mounts the sensor without turning it."""
    if "lidar_position" not in metadata:
        return None
    x, y, z = metadata["lidar_position"]
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


class CARLAAdapter(DatasetAdapter):
    """Adapter for APCL-recorded CARLA synthetic data.

    Splits at run level: (scenario, run_id) is the atomic unit.
    Never split individual frames across train/val.
    """

    @property
    def dataset_id(self) -> str:
        return "carla"

    @property
    def dataset_version(self) -> str:
        meta = self.root / "version.txt"
        if meta.exists():
            return meta.read_text().strip()
        return "unknown"

    def list_sequences(self) -> list[str]:
        """Return 'scenario/run_id' paths as sequence identifiers."""
        sequences = []
        for scenario_dir in sorted(self.root.iterdir()):
            if not scenario_dir.is_dir() or scenario_dir.name.startswith("."):
                continue
            for run_dir in sorted(scenario_dir.iterdir()):
                if run_dir.is_dir():
                    sequences.append(f"{scenario_dir.name}/{run_dir.name}")
        # Apply split from a split manifest if present
        split_file = self.root / "splits" / f"{self.split}.txt"
        if split_file.exists():
            allowed = set(split_file.read_text().splitlines())
            sequences = [s for s in sequences if s in allowed]
        return sequences

    def num_frames(self, sequence_id: str) -> int:
        rgb_dir = self.root / sequence_id / "rgb"
        return len(list(rgb_dir.glob("*.png"))) if rgb_dir.exists() else 0

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        seq_root = self.root / sequence_id
        rgb_dir = seq_root / "rgb"
        lidar_dir = seq_root / "lidar"
        imu_dir = seq_root / "imu"
        gnss_dir = seq_root / "gnss"
        label_dir = seq_root / "labels"
        meta_path = seq_root / "metadata.json"

        metadata: dict = {}
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)

        for img_path in sorted(rgb_dir.glob("*.png")):
            frame_id = img_path.stem
            labels: dict = {}
            lbl_path = label_dir / f"{frame_id}.json"
            if lbl_path.exists():
                with open(lbl_path) as f:
                    labels = json.load(f)
            # recordings without a time: the frame number as pseudo-timestamp
            ts = float(labels.get("timestamp", int(frame_id)))
            ego_pose = labels.get("ego", {}).get("pose")

            # Camera
            cam = CameraData(
                image_uri=to_file_uri(img_path),
                width=metadata.get("camera", {}).get("width", 1920),
                height=metadata.get("camera", {}).get("height", 1080),
                intrinsic_matrix=metadata.get("camera", {}).get("intrinsic"),
                extrinsic_matrix=metadata.get("camera", {}).get("to_ego"),
            )

            # LiDAR
            # The recorded scan is left-handed Unreal data (Y=right): it is tagged CARLA_WORLD (ingestion only),
            # so validate_sensor_frame() keeps it out of Silver and fusion. Only a converted copy is LIDAR.
            bin_path = lidar_dir / f"{frame_id}.bin"
            lidar = None
            if bin_path.exists():
                converted = converted_scan(bin_path)
                lidar = LiDARData(
                    point_cloud_uri=to_file_uri(converted or bin_path),
                    point_cloud_format="kitti_bin",
                    coordinate_frame=CoordinateFrame.CARLA_WORLD if converted is None else CoordinateFrame.LIDAR,
                    extrinsic_matrix=None if converted is None else _lidar_to_ego(metadata),
                )

            # IMU
            imu = None
            imu_path = imu_dir / f"{frame_id}.json"
            if imu_path.exists():
                with open(imu_path) as f:
                    imu_data = json.load(f)
                imu = IMUData(
                    acceleration=imu_data.get("accelerometer"),
                    angular_velocity=imu_data.get("gyroscope"),
                )

            # GNSS
            gps = None
            gnss_path = gnss_dir / f"{frame_id}.json"
            if gnss_path.exists():
                with open(gnss_path) as f:
                    gnss_data = json.load(f)
                gps = GPSData(
                    latitude=gnss_data.get("latitude"),
                    longitude=gnss_data.get("longitude"),
                    altitude=gnss_data.get("altitude"),
                )

            # Annotations
            annotations: list[Annotation] = []
            if labels:
                for obj in labels.get("actors", []):
                    class_name = obj.get("type", "Other")
                    class_id = CARLA_CLASSES.index(class_name) if class_name in CARLA_CLASSES else -1
                    loc = obj.get("location", {})
                    ext = obj.get("extent", {})
                    rot = obj.get("rotation", {})
                    bbox_3d = None
                    if (all(k in loc for k in "xyz") and all(k in ext for k in "xyz")
                            and "yaw" in rot):
                        # CARLA native: left-handed carla_world, rotation.yaw in degrees.
                        carla_box = BoundingBox3D(
                            center_x=loc["x"],
                            center_y=loc["y"],
                            center_z=loc["z"],
                            length=ext["x"] * 2,
                            width=ext["y"] * 2,
                            height=ext["z"] * 2,
                            yaw=rot["yaw"],
                            coordinate_frame=CoordinateFrame.CARLA_WORLD,
                        )
                        # -> ROS map frame (right-handed, yaw radians)
                        bbox_3d = carla_to_ros_bbox(carla_box, yaw_in_degrees=True)
                    else:
                        logger.warning(
                            "CARLA actor %s in %s/%s missing location/extent/rotation.yaw; "
                            "keeping annotation without bbox_3d (no fabricated geometry)",
                            obj.get("id"), sequence_id, frame_id,
                        )
                    annotations.append(Annotation(
                        class_id=class_id, class_name=class_name,
                        bbox_3d=bbox_3d,
                        tracking_id=str(obj["id"]) if "id" in obj else None,
                    ))

            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=frame_id,
                timestamp=ts,
                cameras={"rgb": cam},
                lidar=lidar,
                imu=imu,
                gps=gps,
                annotations=annotations,
                ego_pose=None if ego_pose is None else carla_to_ros_pose(ego_pose),  # ego -> map
                extra={"scenario": metadata.get("scenario"), "weather": metadata.get("weather")},
            )

    def get_calibration(self, sequence_id: str) -> dict:
        meta_path = self.root / sequence_id / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                return json.load(f).get("calibration", {})
        return {}

    def class_names(self) -> list[str]:
        return CARLA_CLASSES
