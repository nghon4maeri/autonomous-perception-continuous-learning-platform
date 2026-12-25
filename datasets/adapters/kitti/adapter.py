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

import logging
import re
from collections.abc import Iterator
from pathlib import Path

from ..base import DatasetAdapter
from ..image_size import png_size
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
from .calib import kitti_extrinsics, parse_kitti_calib_file

__all__ = ["KITTIDetectionAdapter", "KITTITrackingAdapter", "kitti_extrinsics",
           "parse_kitti_calib_file"]

# Official KITTI object detection class names
KITTI_CLASSES = [
    "Car", "Van", "Truck", "Pedestrian", "Person_sitting",
    "Cyclist", "Tram", "Misc", "DontCare",
]

_INDEX_RE = re.compile(r"^\d{6}$")

logger = logging.getLogger(__name__)


def _intrinsic_from_p2(calib: dict, source: Path | str) -> list[list[float]] | None:
    """3x3 camera intrinsic ``[[fx,0,cx],[0,fy,cy],[0,0,1]]`` from KITTI's rectified P2.

    P2 is a 3x4 projection ``K [I | t]`` where the 4th column carries the baseline
    translation of camera 2 (``fx * tx``), not part of K; K is the left 3x3 block.
    Returns None (and logs a warning) when P2 is absent.
    """
    p2 = calib.get("P2")
    if not p2 or len(p2) != 3 or any(len(row) < 3 for row in p2):
        logger.warning("No usable P2 in calibration %s; intrinsic_matrix will be None", source)
        return None
    return [list(row[:3]) for row in p2]


def _kitti_bbox_3d(
    class_name: str, h: float, w: float, length: float,
    x: float, y: float, z: float, yaw: float,
) -> BoundingBox3D | None:
    """3D box in the rectified camera frame, or None for 2D-only rows.

    KITTI gives the middle of the bottom of the box; ``BoundingBox3D`` wants its
    center, half a height further up (Y points down).

    KITTI ``DontCare`` rows mark ignore regions in the image and carry sentinel
    3D values (dims -1 or -1000, location -1000 or -1). Any row with a
    non-positive dimension has no real 3D box either. Returning None keeps the
    2D box (needed as an ignore region at evaluation) without emitting an
    invalid 3D annotation.
    """
    if class_name == "DontCare" or min(h, w, length) <= 0:
        return None
    return BoundingBox3D(
        center_x=x, center_y=y - h / 2, center_z=z,
        length=length, width=w, height=h, yaw=yaw,
        coordinate_frame=CoordinateFrame.CAMERA,
    )


class KITTIDetectionAdapter(DatasetAdapter):
    """Adapter for KITTI 2D/3D object detection task."""

    @property
    def dataset_id(self) -> str:
        return "kitti"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> list[str]:
        """Return the frame indices (6-digit strings) of the current split.

        KITTI detection has no sequence structure in its files: the 7481 training
        images are sampled from raw drives, so ADJACENT INDICES CAN COME FROM THE SAME
        DRIVE and share scene, lighting and camera pose. Splitting by index range
        therefore leaks drives between train and val.

        The split is read from ``<root>/ImageSets/{split}.txt`` (one 6-digit index per
        line): the Chen et al. 2015 (3DOP) train/val lists, which are interleaved
        indices that are not contiguous ranges. For train/val both lists are loaded and
        must be disjoint. ``test`` uses ``ImageSets/test.txt`` if present, otherwise
        the sorted stems of ``testing/image_2``.

        IMPORTANT: for the tracking task use KITTITrackingAdapter, which splits at
        sequence level.
        """
        if self.split in ("train", "val"):
            train = self._read_split_list("train")
            val = self._read_split_list("val")
            overlap = sorted(set(train) & set(val))
            if overlap:
                shown = ", ".join(overlap[:10]) + (" ..." if len(overlap) > 10 else "")
                raise ValueError(
                    f"KITTI train/val split lists overlap in {len(overlap)} indices "
                    f"(e.g. {shown}); ImageSets/train.txt and val.txt must be disjoint."
                )
            return train if self.split == "train" else val
        test_list = self.root / "ImageSets" / "test.txt"
        if test_list.exists():
            return self._read_split_list("test")
        image_dir = self.root / "testing" / "image_2"
        if not image_dir.exists():
            raise FileNotFoundError(
                f"No ImageSets/test.txt and no {image_dir}; cannot list the KITTI test split."
            )
        return sorted(p.stem for p in image_dir.glob("*.png"))

    def _read_split_list(self, split: str) -> list[str]:
        path = self.root / "ImageSets" / f"{split}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"KITTI split list not found: {path}. The detection split is read from "
                f"<root>/ImageSets/{{train,val}}.txt (the Chen et al. 2015 / 3DOP train/val "
                f"lists, e.g. as distributed with 3DOP, MonoDLE or OpenPCDet ImageSets). "
                f"Download them and place them under <root>/ImageSets/; index ranges are "
                f"NOT an acceptable substitute."
            )
        indices: list[str] = []
        for line in path.read_text().splitlines():
            idx = line.strip()
            if not idx:
                continue
            if not _INDEX_RE.match(idx):
                raise ValueError(f"{path}: malformed frame index {idx!r} (expected 6 digits)")
            indices.append(idx)
        return indices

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
        intrinsic = _intrinsic_from_p2(calib, calib_path)
        annotations = self._parse_labels(label_path) if label_path.exists() else []

        # ego = Velodyne frame; 4x4 sensor -> ego (see datasets/adapters/kitti/calib.py)
        cam2_to_ego, lidar_to_ego = kitti_extrinsics(calib)

        cam2 = None
        if image_path.exists():
            width, height = png_size(image_path)  # 1242x375, 1224x370, 1238x374 or 1241x376
            cam2 = CameraData(
                image_uri=to_file_uri(image_path),
                width=width,
                height=height,
                intrinsic_matrix=intrinsic,
                extrinsic_matrix=cam2_to_ego,
            )

        lidar = LiDARData(
            point_cloud_uri=to_file_uri(lidar_path),
            point_cloud_format="kitti_bin",
            coordinate_frame=CoordinateFrame.LIDAR,
            extrinsic_matrix=lidar_to_ego,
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

    def get_calibration(self, sequence_id: str) -> dict:
        split_dir = "training" if self.split in ("train", "val") else "testing"
        calib_path = self.root / split_dir / "calib" / f"{sequence_id}.txt"
        return self._parse_calib(calib_path)

    def class_names(self) -> list[str]:
        return KITTI_CLASSES

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    def _parse_calib(self, path: Path) -> dict:
        """Parse a KITTI calibration file into matrices (shared robust parser)."""
        return parse_kitti_calib_file(path)

    def _parse_labels(self, path: Path) -> list[Annotation]:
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
                h, w, length = float(parts[8]), float(parts[9]), float(parts[10])
                x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
                yaw = float(parts[14])
                bbox_3d = _kitti_bbox_3d(class_name, h, w, length, x, y, z, yaw)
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

    def list_sequences(self) -> list[str]:
        if self.split == "train":
            indices = self.TRAIN_SEQUENCES
        elif self.split == "val":
            indices = self.VAL_SEQUENCES
        else:  # test
            indices = list(range(0, 29))
        return [f"{i:04d}" for i in indices]

    def _split_dir(self) -> str:
        return "training" if self.split in ("train", "val") else "testing"

    def num_frames(self, sequence_id: str) -> int:
        image_dir = self.root / self._split_dir() / "image_02" / sequence_id
        if not image_dir.exists():
            return 0
        return len(list(image_dir.glob("*.png")))

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        split_dir = self._split_dir()
        image_dir = self.root / split_dir / "image_02" / sequence_id
        lidar_dir = self.root / split_dir / "velodyne" / sequence_id
        calib_path = self.root / split_dir / "calib" / f"{sequence_id}.txt"
        label_path = self.root / split_dir / "label_02" / f"{sequence_id}.txt"

        calib = self._parse_tracking_calib(calib_path)
        intrinsic = _intrinsic_from_p2(calib, calib_path)  # once per sequence, not per frame
        cam2_to_ego, lidar_to_ego = kitti_extrinsics(calib)  # ego = Velodyne frame
        label_map = self._parse_tracking_labels(label_path)

        for img_path in sorted(image_dir.glob("*.png")):
            frame_idx = img_path.stem  # e.g. "000042"
            bin_path = lidar_dir / f"{frame_idx}.bin"

            width, height = png_size(img_path)
            cam2 = CameraData(
                image_uri=to_file_uri(img_path),
                width=width, height=height,
                intrinsic_matrix=intrinsic,
                extrinsic_matrix=cam2_to_ego,
            )
            lidar = LiDARData(
                point_cloud_uri=to_file_uri(bin_path),
                point_cloud_format="kitti_bin",
                coordinate_frame=CoordinateFrame.LIDAR,
                extrinsic_matrix=lidar_to_ego,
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

    def get_calibration(self, sequence_id: str) -> dict:
        calib_path = self.root / self._split_dir() / "calib" / f"{sequence_id}.txt"
        return self._parse_tracking_calib(calib_path)

    def class_names(self) -> list[str]:
        return KITTI_CLASSES

    def _parse_tracking_calib(self, path: Path) -> dict:
        """Parse a tracking calib file (shared parser; unverified text format, see
        ``parse_kitti_calib_file``)."""
        return parse_kitti_calib_file(path)

    def _parse_tracking_labels(self, path: Path) -> dict[int, list[Annotation]]:
        """Parse tracking label file — returns dict[frame_index -> annotations]."""
        label_map: dict[int, list[Annotation]] = {}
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
                h, w, length = float(parts[10]), float(parts[11]), float(parts[12])
                x, y, z = float(parts[13]), float(parts[14]), float(parts[15])
                yaw = float(parts[16])
                bbox_3d = _kitti_bbox_3d(class_name, h, w, length, x, y, z, yaw)
                class_id = KITTI_CLASSES.index(class_name) if class_name in KITTI_CLASSES else -1
                ann = Annotation(
                    class_id=class_id, class_name=class_name,
                    bbox_2d=bbox_2d, bbox_3d=bbox_3d,
                    tracking_id=tracking_id,
                    truncation=truncation, occlusion=occlusion,
                )
                label_map.setdefault(frame_idx, []).append(ann)
        return label_map
