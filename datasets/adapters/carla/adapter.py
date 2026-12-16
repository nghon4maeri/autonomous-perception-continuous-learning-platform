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
          {frame:08d}.bin    # same format as KITTI (float32 N×4)
        radar/
          {frame:08d}.json
        imu/
          {frame:08d}.json
        gnss/
          {frame:08d}.json
        labels/
          {frame:08d}.json   # ground truth 3D boxes and agent state

Sensor configuration is recorded in metadata.json.
Splits for CARLA data are by (scenario_name, run_id), never by frame.

Reference: https://carla.readthedocs.io/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox3D,
    CameraData,
    GPSData,
    IMUData,
    LiDARData,
    RadarData,
    SensorFrame,
)

CARLA_CLASSES = [
    "Vehicle", "Walker", "TrafficLight", "TrafficSign",
    "Static", "Dynamic", "Other",
]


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

    def list_sequences(self) -> List[str]:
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
            ts = float(int(frame_id))  # frame number as pseudo-timestamp

            # Camera
            cam = CameraData(
                image_uri=str(img_path),
                width=metadata.get("camera", {}).get("width", 1920),
                height=metadata.get("camera", {}).get("height", 1080),
                intrinsic_matrix=metadata.get("camera", {}).get("intrinsic"),
            )

            # LiDAR
            bin_path = lidar_dir / f"{frame_id}.bin"
            lidar = LiDARData(
                point_cloud_uri=str(bin_path),
                point_cloud_format="kitti_bin",
                coordinate_frame="lidar",
            ) if bin_path.exists() else None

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
            annotations: List[Annotation] = []
            lbl_path = label_dir / f"{frame_id}.json"
            if lbl_path.exists():
                with open(lbl_path) as f:
                    labels = json.load(f)
                for obj in labels.get("actors", []):
                    class_name = obj.get("type", "Other")
                    class_id = CARLA_CLASSES.index(class_name) if class_name in CARLA_CLASSES else -1
                    loc = obj.get("location", {})
                    ext = obj.get("extent", {})
                    bbox_3d = BoundingBox3D(
                        center_x=loc.get("x", 0.0),
                        center_y=loc.get("y", 0.0),
                        center_z=loc.get("z", 0.0),
                        length=ext.get("x", 0.0) * 2,
                        width=ext.get("y", 0.0) * 2,
                        height=ext.get("z", 0.0) * 2,
                        yaw=obj.get("rotation", {}).get("yaw", 0.0),
                        coordinate_frame="world",
                    )
                    annotations.append(Annotation(
                        class_id=class_id, class_name=class_name,
                        bbox_3d=bbox_3d,
                        tracking_id=str(obj.get("id", "")),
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
                extra={"scenario": metadata.get("scenario"), "weather": metadata.get("weather")},
            )

    def get_calibration(self, sequence_id: str) -> Dict:
        meta_path = self.root / sequence_id / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                return json.load(f).get("calibration", {})
        return {}

    def class_names(self) -> List[str]:
        return CARLA_CLASSES
