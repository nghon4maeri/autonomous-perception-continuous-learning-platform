"""Argoverse 2 Sensor Dataset adapter for APCL.

Requires:
  pip install av2

Expected directory layout:
  <root>/
    train/
      <log_id>/
        sensors/
          cameras/
            ring_front_center/
              {timestamp_ns}.jpg
            (6 more ring cameras, 2 stereo cameras)
          lidar/
            {timestamp_ns}.feather
        city_SE3_egovehicle.feather   # ego poses
        calibration/
          intrinsics.feather
          egovehicle_SE3_sensor.feather
        annotations.feather           # 3D bounding box annotations

Splits: train, val, test (official log-level splits).
Splits are always at log level, never at frame level.

Reference: https://www.argoverse.org/av2.html
"""

from __future__ import annotations

from collections.abc import Iterator

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox3D,
    CameraData,
    CoordinateFrame,
    LiDARData,
    SensorFrame,
)
from ..uri import to_file_uri

ARGOVERSE2_CLASSES = [
    "REGULAR_VEHICLE", "PEDESTRIAN", "BICYCLIST", "MOTORCYCLIST",
    "WHEELED_RIDER", "BOLLARD", "CONSTRUCTION_CONE", "SIGN",
    "CONSTRUCTION_BARREL", "STOP_SIGN", "MOBILE_PEDESTRIAN_CROSSING_SIGN",
    "LARGE_VEHICLE", "WHEELED_DEVICE", "BUS", "BOX_TRUCK", "TRUCK",
    "VEHICULAR_TRAILER", "TRUCK_CAB", "SCHOOL_BUS", "ARTICULATED_BUS",
    "MESSAGE_BOARD_TRAILER", "BICYCLE", "MOTORCYCLE", "OFFICIAL_SIGNALER",
    "TRAFFIC_LIGHT_TRAILER", "ANIMAL",
]


class Argoverse2Adapter(DatasetAdapter):
    """Adapter for Argoverse 2 Sensor Dataset.

    Uses the official av2 package for reading feather files.
    """

    @property
    def dataset_id(self) -> str:
        return "argoverse2"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> list[str]:
        """Return log IDs as sequence identifiers."""
        split_dir = self.root / self.split
        if not split_dir.exists():
            return []
        return sorted([d.name for d in split_dir.iterdir() if d.is_dir()])

    def num_frames(self, sequence_id: str) -> int:
        lidar_dir = self.root / self.split / sequence_id / "sensors" / "lidar"
        if not lidar_dir.exists():
            return 0
        return len(list(lidar_dir.glob("*.feather")))

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        try:
            import pandas  # noqa: F401  (availability check: feather reader needs pandas)
        except ImportError as exc:
            raise ImportError("pandas is required: pip install pandas pyarrow") from exc

        log_dir = self.root / self.split / sequence_id
        lidar_dir = log_dir / "sensors" / "lidar"
        cam_base = log_dir / "sensors" / "cameras"

        # Load annotations once per sequence
        ann_path = log_dir / "annotations.feather"
        annotations_df = None
        if ann_path.exists() and self.split != "test":
            import pyarrow.feather as feather
            annotations_df = feather.read_feather(str(ann_path))

        for feather_path in sorted(lidar_dir.glob("*.feather")):
            timestamp_ns = int(feather_path.stem)
            ts = timestamp_ns / 1e9  # nanoseconds → seconds

            lidar = LiDARData(
                point_cloud_uri=to_file_uri(feather_path),
                point_cloud_format="feather",
                coordinate_frame=CoordinateFrame.EGO,
            )

            cameras: dict = {}
            ring_cameras = [
                "ring_front_center", "ring_front_left", "ring_front_right",
                "ring_rear_left", "ring_rear_right", "ring_side_left", "ring_side_right",
            ]
            for cam_name in ring_cameras:
                img_path = cam_base / cam_name / f"{timestamp_ns}.jpg"
                if img_path.exists():
                    cameras[cam_name] = CameraData(
                        image_uri=to_file_uri(img_path),
                        width=2048, height=1550,
                    )

            frame_annotations: list[Annotation] = []
            if annotations_df is not None:
                # AV2 annotations are timestamped — filter to current LiDAR sweep
                frame_df = annotations_df[annotations_df["timestamp_ns"] == timestamp_ns]
                for _, row in frame_df.iterrows():
                    cat = row.get("category", "UNKNOWN")
                    class_id = ARGOVERSE2_CLASSES.index(cat) if cat in ARGOVERSE2_CLASSES else -1
                    bbox_3d = BoundingBox3D(
                        center_x=row["tx_m"], center_y=row["ty_m"], center_z=row["tz_m"],
                        length=row["length_m"], width=row["width_m"], height=row["height_m"],
                        yaw=row["qz"],  # simplified; full rotation available in quaternion columns
                        coordinate_frame=CoordinateFrame.EGO,
                    )
                    frame_annotations.append(Annotation(
                        class_id=class_id, class_name=cat,
                        bbox_3d=bbox_3d,
                        tracking_id=str(row.get("track_uuid", "")),
                    ))

            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=str(timestamp_ns),
                timestamp=ts,
                cameras=cameras,
                lidar=lidar,
                annotations=frame_annotations,
            )

    def get_calibration(self, sequence_id: str) -> dict:
        calib_dir = self.root / self.split / sequence_id / "calibration"
        if not calib_dir.exists():
            return {}
        try:
            import pyarrow.feather as feather
            intrinsics = feather.read_feather(str(calib_dir / "intrinsics.feather"))
            extrinsics = feather.read_feather(str(calib_dir / "egovehicle_SE3_sensor.feather"))
            return {"intrinsics": intrinsics.to_dict(), "extrinsics": extrinsics.to_dict()}
        except Exception:
            return {}

    def class_names(self) -> list[str]:
        return ARGOVERSE2_CLASSES
