"""KITTI dataset adapter for APCL.

Supports:
  - Object Detection (2D/3D) — image_02 + velodyne
  - Multi-Object Tracking — sequences in training/
  - Visual Odometry — poses in poses/

Expected directory layout (official KITTI structure):
  <root>/
    training/
      image_2/        # left color camera (PNG)
      image_3/        # right color camera (PNG)
      velodyne/       # LiDAR point clouds (.bin, float32 N×4: x,y,z,intensity)
      label_2/        # 3D bounding box annotations (.txt)
      calib/          # calibration files (.txt)
    testing/
      image_2/
      velodyne/
      calib/

For tracking:
  <root>/
    training/
      image_02/{sequence:04d}/
      velodyne/{sequence:04d}/
      label_02/{sequence:04d}.txt
      calib/{sequence:04d}.txt

Reference: https://www.cvlibs.net/datasets/kitti/
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox2D,
    BoundingBox3D,
    CameraData,
    CoordinateFrame,
    LiDARData,
    SensorFrame,
)
from ..uri import to_file_uri


# Official KITTI object detection class names
KITTI_CLASSES = [
    "Car", "Van", "Truck", "Pedestrian", "Person_sitting",
    "Cyclist", "Tram", "Misc", "DontCare",
]

# KITTI official train/val split (by frame index from the 7481 training samples)
# This is a commonly used split — the official test labels are withheld.
# Source: Chen et al. 2015 (3DOP). Using this split preserves consistency.
KITTI_DETECTION_SPLIT = {
    "train": list(range(0, 3712)),
    "val":   list(range(3712, 7481)),
}


class KITTIDetectionAdapter(DatasetAdapter):
    """Adapter for KITTI 2D/3D object detection task."""

    @property
    def dataset_id(self) -> str:
        return "kitti"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> List[str]:
        """KITTI detection has no sequences — frames are independent.

        Returns frame indices as string IDs (zero-padded to 6 digits).
        Split is enforced at the frame level here because KITTI detection
        frames are independent drive snippets — adjacent frames in the
        official dataset do NOT come from the same continuous sequence.

        IMPORTANT: for tracking task, use KITTITrackingAdapter instead,
        which enforces sequence-level splits.
        """
        indices = KITTI_DETECTION_SPLIT.get(self.split, [])
        return [f"{i:06d}" for i in indices]

    def num_frames(self, sequence_id: str) -> int:
        return 1  # detection task: one "sequence" = one frame

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        frame_idx = sequence_id  # e.g. "000042"
        split_dir = "training" if self.split in ("train", "val") else "testing"
        image_path = self.root / split_dir / "image_2" / f"{frame_idx}.png"
        lidar_path = self.root / split_dir / "velodyne" / f"{frame_idx}.bin"
        calib_path = self.root / split_dir / "calib" / f"{frame_idx}.txt"
        label_path = self.root / split_dir / "label_2" / f"{frame_idx}.txt"

        calib = self._parse_calib(calib_path)
        annotations = self._parse_labels(label_path) if label_path.exists() else []

        cam2 = CameraData(
            image_uri=to_file_uri(image_path),
            width=1242,   # nominal KITTI resolution — actual may vary
            height=375,
            intrinsic_matrix=calib.get("P2_intrinsic"),
            extrinsic_matrix=calib.get("Tr_velo_to_cam_inv"),
        ) if image_path.exists() else None

        lidar = LiDARData(
            point_cloud_uri=to_file_uri(lidar_path),
            point_cloud_format="kitti_bin",
            coordinate_frame=CoordinateFrame.LIDAR,
            extrinsic_matrix=calib.get("Tr_velo_to_cam"),
        ) if lidar_path.exists() else None

        cameras = {}
        if cam2 is not None:
            cameras["cam2"] = cam2

        yield SensorFrame(
            dataset_id=self.dataset_id,
            sequence_id="detection",
            frame_id=frame_idx,
            timestamp=float(int(frame_idx)),  # KITTI detection has no timestamps
            cameras=cameras,
            lidar=lidar,
            annotations=annotations,
            extra={"calibration": calib},
        )

    def get_calibration(self, sequence_id: str) -> Dict:
        split_dir = "training" if self.split in ("train", "val") else "testing"
        calib_path = self.root / split_dir / "calib" / f"{sequence_id}.txt"
        return self._parse_calib(calib_path)

    def class_names(self) -> List[str]:
        return KITTI_CLASSES

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    def _parse_calib(self, path: Path) -> Dict:
        """Parse a KITTI calibration file into matrices."""
        if not path.exists():
            return {}
        calib: Dict = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                key, _, vals = line.partition(":")
                nums = [float(x) for x in vals.split()]
                if len(nums) == 12:
                    calib[key.strip()] = [nums[i*4:(i+1)*4] for i in range(3)]
                elif len(nums) == 9:
                    calib[key.strip()] = [nums[i*3:(i+1)*3] for i in range(3)]
        return calib

    def _parse_labels(self, path: Path) -> List[Annotation]:
        """Parse a KITTI label file into Annotation objects."""
        if not path.exists():
            return []
        annotations = []
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 15:
                    continue
                class_name = parts[0]
                truncation = float(parts[1])
                occlusion = int(parts[2])
                # 2D bounding box (pixels)
                bbox_2d = BoundingBox2D(
                    x_min=float(parts[4]),
                    y_min=float(parts[5]),
                    x_max=float(parts[6]),
                    y_max=float(parts[7]),
                )
                # 3D bounding box (height, width, length, x, y, z, yaw in camera frame)
                h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
                x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
                yaw = float(parts[14])
                bbox_3d = BoundingBox3D(
                    center_x=x, center_y=y, center_z=z,
                    length=l, width=w, height=h,
                    yaw=yaw,
                    coordinate_frame=CoordinateFrame.CAMERA,
                )
                class_id = KITTI_CLASSES.index(class_name) if class_name in KITTI_CLASSES else -1
                annotations.append(Annotation(
                    class_id=class_id,
                    class_name=class_name,
                    bbox_2d=bbox_2d,
                    bbox_3d=bbox_3d,
                    truncation=truncation,
                    occlusion=occlusion,
                ))
        return annotations


class KITTITrackingAdapter(DatasetAdapter):
    """Adapter for KITTI Multi-Object Tracking benchmark.

    Splits are enforced at sequence level (each numbered sequence is atomic).
    Official sequences: 0–20 training, 0–28 testing.
    """

    # Commonly used sequence-level train/val split.
    # Keep consistent with KITTI tracking leaderboard practice.
    TRAIN_SEQUENCES = list(range(0, 17))
    VAL_SEQUENCES   = list(range(17, 21))

    @property
    def dataset_id(self) -> str:
        return "kitti_tracking"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> List[str]:
        if self.split == "train":
            indices = self.TRAIN_SEQUENCES
        elif self.split == "val":
            indices = self.VAL_SEQUENCES
        else:  # test
            indices = list(range(0, 29))
        return [f"{i:04d}" for i in indices]

    def num_frames(self, sequence_id: str) -> int:
        image_dir = self.root / "training" / "image_02" / sequence_id
        if not image_dir.exists():
            return 0
        return len(list(image_dir.glob("*.png")))

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        split_dir = "training" if self.split in ("train", "val") else "testing"
        image_dir = self.root / split_dir / "image_02" / sequence_id
        lidar_dir = self.root / split_dir / "velodyne" / sequence_id
        calib_path = self.root / split_dir / "calib" / f"{sequence_id}.txt"
        label_path = self.root / split_dir / "label_02" / f"{sequence_id}.txt"

        calib = self._parse_tracking_calib(calib_path)
        label_map = self._parse_tracking_labels(label_path)

        for img_path in sorted(image_dir.glob("*.png")):
            frame_idx = img_path.stem  # e.g. "000042"
            bin_path = lidar_dir / f"{frame_idx}.bin"

            cam2 = CameraData(
                image_uri=to_file_uri(img_path),
                width=1242, height=375,
                intrinsic_matrix=calib.get("P2_intrinsic"),
            )
            lidar = LiDARData(
                point_cloud_uri=to_file_uri(bin_path),
                point_cloud_format="kitti_bin",
                coordinate_frame=CoordinateFrame.LIDAR,
                extrinsic_matrix=calib.get("Tr_velo_to_cam"),
            ) if bin_path.exists() else None

            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=frame_idx,
                timestamp=float(int(frame_idx)),
                cameras={"cam2": cam2},
                lidar=lidar,
                annotations=label_map.get(int(frame_idx), []),
            )

    def get_calibration(self, sequence_id: str) -> Dict:
        calib_path = self.root / "training" / "calib" / f"{sequence_id}.txt"
        return self._parse_tracking_calib(calib_path)

    def class_names(self) -> List[str]:
        return KITTI_CLASSES

    def _parse_tracking_calib(self, path: Path) -> Dict:
        if not path.exists():
            return {}
        calib: Dict = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                key, _, vals = line.partition(":")
                nums = [float(x) for x in vals.split()]
                if len(nums) == 12:
                    calib[key.strip()] = [nums[i*4:(i+1)*4] for i in range(3)]
        return calib

    def _parse_tracking_labels(self, path: Path) -> Dict[int, List[Annotation]]:
        """Parse tracking label file — returns dict[frame_index -> annotations]."""
        label_map: Dict[int, List[Annotation]] = {}
        if not path.exists():
            return label_map
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 17:
                    continue
                frame_idx = int(parts[0])
                tracking_id = str(parts[1])
                class_name = parts[2]
                truncation = float(parts[3])
                occlusion = int(parts[4])
                bbox_2d = BoundingBox2D(
                    x_min=float(parts[6]), y_min=float(parts[7]),
                    x_max=float(parts[8]), y_max=float(parts[9]),
                )
                h, w, l = float(parts[10]), float(parts[11]), float(parts[12])
                x, y, z = float(parts[13]), float(parts[14]), float(parts[15])
                yaw = float(parts[16])
                bbox_3d = BoundingBox3D(
                    center_x=x, center_y=y, center_z=z,
                    length=l, width=w, height=h, yaw=yaw,
                    coordinate_frame=CoordinateFrame.CAMERA,
                )
                class_id = KITTI_CLASSES.index(class_name) if class_name in KITTI_CLASSES else -1
                ann = Annotation(
                    class_id=class_id, class_name=class_name,
                    bbox_2d=bbox_2d, bbox_3d=bbox_3d,
                    tracking_id=tracking_id,
                    truncation=truncation, occlusion=occlusion,
                )
                label_map.setdefault(frame_idx, []).append(ann)
        return label_map
