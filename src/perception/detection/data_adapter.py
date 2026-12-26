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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter, KITTITrackingAdapter
from datasets.adapters.schema import Annotation, SensorFrame
from datasets.adapters.uri import uri_to_local_path
from src.common.image import PAD_VALUE, Box, hidden_pixels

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
    "Person": 1,  # what the tracking benchmark calls Person_sitting
    "Cyclist": 2,
    "Truck": None,
    "Tram": None,
    "Misc": None,
    "DontCare": None,
}


def _annotation_to_yolo_line(ann: Annotation, img_w: int, img_h: int) -> str | None:
    """Convert a single Annotation to a YOLO label line, or None if the class is skipped."""
    if ann.class_name not in KITTI_TO_YOLO:  # do not drop objects silently
        raise ValueError(f"unknown KITTI class {ann.class_name!r}")
    yolo_cls = KITTI_TO_YOLO[ann.class_name]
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


TRACKING_PREFIX = "tracking_"  # file names of the frames that are not in the official train split


@dataclass(frozen=True)
class ReviewedLabels:
    """What a person or a teacher model has drawn on a picture of ``size`` (width, height). No boxes means: no objects.

    ``hidden``: places (pixel corners) that are painted over, because the teacher is not sure what is there."""

    size: tuple[int, int]
    boxes: Sequence[Annotation]
    hidden: Sequence[Box] = ()


def _write_frame(frame: SensorFrame, name: str, img_dir: Path, lbl_dir: Path, hidden: Sequence[Box] = ()) -> None:
    cam = frame.cameras["cam2"]
    lines = (_annotation_to_yolo_line(ann, cam.width, cam.height) for ann in frame.annotations)
    dst_img = img_dir / f"{name}.png"
    if hidden:
        _write_painted(frame, dst_img, hidden)
    elif not dst_img.exists():  # a symlink: the images take about 20 GB
        dst_img.symlink_to(uri_to_local_path(cam.image_uri))
    (lbl_dir / f"{name}.txt").write_text("\n".join(ln for ln in lines if ln is not None))


def _write_painted(frame: SensorFrame, dst: Path, hidden: Sequence[Box]) -> None:
    """A copy of the picture with the ``hidden`` places in gray."""
    import cv2

    cam = frame.cameras["cam2"]
    picture = cv2.imread(str(uri_to_local_path(cam.image_uri)))
    if picture is None:
        raise ValueError(f"cannot read the picture of frame {frame.frame_id}")
    kept = [(a.bbox_2d.x_min, a.bbox_2d.y_min, a.bbox_2d.x_max, a.bbox_2d.y_max) for a in frame.annotations]
    picture[hidden_pixels((cam.width, cam.height), hidden, kept)] = PAD_VALUE
    dst.unlink(missing_ok=True)  # never write through a link: it would change the dataset
    if not cv2.imwrite(str(dst), picture):
        raise OSError(f"cannot write {dst}")


def add_tracking_frames(
    tracking_root: Path, frames: Iterable[tuple[str, str]], output_dir: Path,
    reviewed: Mapping[tuple[str, str], ReviewedLabels] | None = None,
) -> int:
    """Add frames (sequence, frame) of the KITTI tracking training set to the train split.

    Their labels are the ground truth of the dataset, or the ``reviewed`` ones when these are given. The caller has checked that they do not come from a val drive (src/platform/training/flywheel.py).
    """
    wanted: dict[str, set[str]] = {}
    for sequence, frame_id in frames:
        wanted.setdefault(sequence, set()).add(frame_id)
    adapter = KITTITrackingAdapter(root=tracking_root, split="train", profile="local-gpu")
    for sequence, ids in sorted(wanted.items()):
        label_file = tracking_root / "training" / "label_02" / f"{sequence}.txt"
        if reviewed is None and not label_file.is_file():  # the adapter would return frames without objects
            raise FileNotFoundError(label_file)
        found = set()
        for frame in adapter.iter_frames(sequence):
            if frame.frame_id in ids:
                hidden: Sequence[Box] = ()
                if reviewed is not None:
                    labels, cam = reviewed[sequence, frame.frame_id], frame.cameras["cam2"]
                    if labels.size != (cam.width, cam.height):
                        raise ValueError(f"{sequence}/{frame.frame_id} was labelled as {labels.size}, "
                                         f"the picture has {cam.width}x{cam.height}")
                    frame = replace(frame, annotations=list(labels.boxes))
                    hidden = labels.hidden
                name = f"{TRACKING_PREFIX}{sequence}_{frame.frame_id}"
                _write_frame(frame, name, output_dir / "images" / "train", output_dir / "labels" / "train", hidden)
                found.add(frame.frame_id)
        if found != ids:
            raise FileNotFoundError(f"tracking sequence {sequence} has no images for {sorted(ids - found)[:3]}")
    return sum(map(len, wanted.values()))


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
        yaml_path = self.write_dataset_yaml()
        logger.info("YOLO dataset ready: %s", yaml_path)
        return yaml_path

    def _build_split(self, split: str) -> None:
        adapter = KITTIDetectionAdapter(root=self.kitti_root, split=split, profile=self.profile)
        self.write_frames(adapter, adapter.list_sequences_capped(), split)

    def write_frames(self, adapter: KITTIDetectionAdapter, frame_ids: Iterable[str], split: str) -> None:
        """Pictures and labels of these frames as ``split`` of the YOLO dataset."""
        img_dir = self.output_dir / "images" / split
        lbl_dir = self.output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        missing = 0
        written = 0
        for seq_id in frame_ids:
            for frame in adapter.iter_frames(seq_id):
                if "cam2" not in frame.cameras:  # the label needs the image size
                    missing += 1
                    continue
                _write_frame(frame, frame.frame_id, img_dir, lbl_dir)
                written += 1

        logger.info("Split %s: %d frames written, %d images missing", split, written, missing)

    def write_dataset_yaml(self) -> Path:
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
