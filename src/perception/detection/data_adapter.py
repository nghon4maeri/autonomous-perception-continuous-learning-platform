"""KITTI → YOLO format adapter for 2D detection training.

Converts KITTI detection annotations to the directory structure expected by
the ultralytics training pipeline. Uses the Chen et al. 2015 (3DOP) split
(read by KITTIDetectionAdapter from <root>/ImageSets/{train,val}.txt) — never creates random frame splits.

Output layout::

    {output_dir}/
      images/
        train/   # symlinks → training/image_2/ (indices from ImageSets/train.txt)
        val/     # symlinks → training/image_2/ (indices from ImageSets/val.txt)
      labels/
        train/   # generated YOLO .txt files
        val/
      dataset.yaml

YOLO label format (per line):
    class_id  cx_norm  cy_norm  w_norm  h_norm
where all coords are normalized to [0, 1] by image dimensions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter
from datasets.adapters.schema import Annotation, SensorFrame
from datasets.adapters.uri import uri_to_local_path

logger = logging.getLogger(__name__)

# 3-class YOLO subset (most common classes in KITTI benchmark evaluations)
YOLO_CLASSES = ["Car", "Pedestrian", "Cyclist"]

# Maps raw KITTI class names → YOLO class index.
# Van is grouped with Car (similar appearance at detection level).
# Person_sitting grouped with Pedestrian.
# DontCare / Misc / Truck / Tram → None (skip annotation).
KITTI_TO_YOLO: dict[str, int | None] = {
    "Car": 0,
    "Van": 0,
    "Pedestrian": 1,
    "Person_sitting": 1,
    "Cyclist": 2,
    "Truck": None,
    "Tram": None,
    "Misc": None,
    "DontCare": None,
}

# Nominal KITTI detection image resolution (most frames; a few differ by ±2px)
KITTI_IMG_W = 1242
KITTI_IMG_H = 375


def _annotation_to_yolo_line(ann: Annotation, img_w: int = KITTI_IMG_W, img_h: int = KITTI_IMG_H) -> str | None:
    """Convert a single Annotation to a YOLO label line, or None if the class is skipped."""
    yolo_cls = KITTI_TO_YOLO.get(ann.class_name)
    if yolo_cls is None or ann.bbox_2d is None:
        return None

    b = ann.bbox_2d
    # Clamp to valid image bounds
    x_min = max(0.0, min(b.x_min, img_w - 1))
    y_min = max(0.0, min(b.y_min, img_h - 1))
    x_max = max(0.0, min(b.x_max, img_w))
    y_max = max(0.0, min(b.y_max, img_h))

    if x_max <= x_min or y_max <= y_min:
        logger.debug("Degenerate bbox skipped for frame annotation: %s", ann.class_name)
        return None

    cx = (x_min + x_max) / 2.0 / img_w
    cy = (y_min + y_max) / 2.0 / img_h
    w = (x_max - x_min) / img_w
    h = (y_max - y_min) / img_h

    return f"{yolo_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


class KITTIYOLOAdapter:
    """Converts KITTI detection data to YOLO format dataset on disk.

    Args:
        kitti_root:  Root of the KITTI dataset (must contain training/ subdir).
        output_dir:  Where to write the YOLO dataset (labels + dataset.yaml).
        profile:     ``"local-dev"`` caps frames at 5 sequences (safe for 16GB RAM).
    """

    def __init__(self, kitti_root: str | Path, output_dir: str | Path, profile: str = "local-dev"):
        self.kitti_root = Path(kitti_root)
        self.output_dir = Path(output_dir)
        self.profile = profile

    def build(self) -> Path:
        """Build the YOLO dataset directory for both train and val splits.

        Returns the path to the generated ``dataset.yaml``.
        """
        for split in ("train", "val"):
            self._build_split(split)
        yaml_path = self._write_dataset_yaml()
        logger.info("YOLO dataset ready: %s", yaml_path)
        return yaml_path

    @staticmethod
    def _image_path(uri: str) -> Path:
        """file:// URI -> Path. Raises ValueError for anything else (dataset-integrity URI rule)."""
        return uri_to_local_path(uri)

    def _build_split(self, split: str) -> None:
        adapter = KITTIDetectionAdapter(root=self.kitti_root, split=split, profile=self.profile)
        sequences = adapter.list_sequences_capped()

        img_dir = self.output_dir / "images" / split
        lbl_dir = self.output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        skipped = 0
        written = 0
        for seq_id in sequences:
            for frame in adapter.iter_frames(seq_id):
                img_w, img_h = self._get_frame_dims(frame)
                label_lines = self._frame_to_label_lines(frame, img_w, img_h)

                # Symlink image (avoid copying ~20 GB)
                src_img = self._image_path(frame.cameras["cam2"].image_uri)
                dst_img = img_dir / f"{frame.frame_id}.png"
                if src_img.exists() and not dst_img.exists():
                    dst_img.symlink_to(src_img)
                elif not src_img.exists():
                    skipped += 1

                # Always write label file (even if image absent, for offline annotation use)
                lbl_path = lbl_dir / f"{frame.frame_id}.txt"
                lbl_path.write_text("\n".join(label_lines))
                written += 1

        logger.info("Split %s: %d frames written, %d images missing", split, written, skipped)

    def _get_frame_dims(self, frame: SensorFrame) -> tuple[int, int]:
        cam = frame.cameras.get("cam2")
        if cam is not None:
            return cam.width, cam.height
        return KITTI_IMG_W, KITTI_IMG_H

    def _frame_to_label_lines(self, frame: SensorFrame, img_w: int, img_h: int) -> list[str]:
        lines = []
        for ann in frame.annotations:
            line = _annotation_to_yolo_line(ann, img_w, img_h)
            if line is not None:
                lines.append(line)
        return lines

    def _write_dataset_yaml(self) -> Path:
        content = {
            "path": str(self.output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": len(YOLO_CLASSES),
            "names": YOLO_CLASSES,
        }
        yaml_path = self.output_dir / "dataset.yaml"
        yaml_path.write_text(yaml.dump(content, default_flow_style=False))
        return yaml_path

    def compute_split_hash(self, split: str = "train") -> str:
        """Delegate to KITTIDetectionAdapter.compute_split_hash() for MLflow logging."""
        adapter = KITTIDetectionAdapter(root=self.kitti_root, split=split, profile=self.profile)
        return adapter.compute_split_hash()
