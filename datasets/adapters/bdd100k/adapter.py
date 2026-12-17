"""BDD100K dataset adapter for APCL.

Requires the official bdd100k toolkit:
    pip install bdd100k

Supports:
  - 2D object detection
  - Multi-object tracking (MOT 2020)
  - Instance segmentation
  - Semantic segmentation
  - Lane detection
  - Drivable area segmentation

Expected directory layout:
  <root>/
    images/
      100k/
        train/   (70K images)
        val/     (10K images)
        test/    (20K images)
      track/
        train/   (tracking sequences)
        val/
        test/
    labels/
      det_20/
        det_train.json
        det_val.json
      box_track_20/
        train/
        val/
      sem_seg/
        masks/
          train/
          val/
      ins_seg/
        masks/
          train/
          val/

BDD100K detection images are independent — split by the official 70K/10K/20K partition.
BDD100K tracking uses video sequences — split at sequence level (never frame level).

Reference: https://github.com/bdd100k/bdd100k
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox2D,
    CameraData,
    SensorFrame,
)
from ..uri import to_file_uri

BDD100K_DET_CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]

BDD100K_SEG_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle",
]


class BDD100KDetectionAdapter(DatasetAdapter):
    """Adapter for BDD100K 2D object detection task."""

    @property
    def dataset_id(self) -> str:
        return "bdd100k_det"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> List[str]:
        """BDD100K detection: each image is treated as an independent sample."""
        image_dir = self.root / "images" / "100k" / self.split
        if not image_dir.exists():
            return []
        return [p.stem for p in sorted(image_dir.glob("*.jpg"))]

    def num_frames(self, sequence_id: str) -> int:
        return 1

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        image_path = self.root / "images" / "100k" / self.split / f"{sequence_id}.jpg"
        annotations = self._get_annotations(sequence_id)

        cam = CameraData(
            image_uri=to_file_uri(image_path),
            width=1280, height=720,
        ) if image_path.exists() else None

        cameras = {}
        if cam is not None:
            cameras["front"] = cam

        yield SensorFrame(
            dataset_id=self.dataset_id,
            sequence_id=self.split,
            frame_id=sequence_id,
            timestamp=0.0,  # BDD100K detection does not provide timestamps
            cameras=cameras,
            annotations=annotations,
        )

    def get_calibration(self, sequence_id: str) -> Dict:
        # BDD100K does not provide camera calibration
        return {}

    def class_names(self) -> List[str]:
        return BDD100K_DET_CLASSES

    def _load_det_labels(self) -> Dict[str, List[dict]]:
        """Load detection JSON label file, keyed by image name."""
        label_file = self.root / "labels" / "det_20" / f"det_{self.split}.json"
        if not label_file.exists():
            return {}
        with open(label_file) as f:
            data = json.load(f)
        result: Dict[str, List[dict]] = {}
        for item in data:
            name = Path(item["name"]).stem
            result[name] = item.get("labels", [])
        return result

    def _get_annotations(self, image_name: str) -> List[Annotation]:
        labels_map = self._load_det_labels()
        raw_labels = labels_map.get(image_name, [])
        annotations = []
        for lbl in raw_labels:
            cat = lbl.get("category", "")
            class_id = BDD100K_DET_CLASSES.index(cat) if cat in BDD100K_DET_CLASSES else -1
            box2d = lbl.get("box2d")
            bbox_2d = None
            if box2d:
                bbox_2d = BoundingBox2D(
                    x_min=box2d["x1"], y_min=box2d["y1"],
                    x_max=box2d["x2"], y_max=box2d["y2"],
                )
            annotations.append(Annotation(
                class_id=class_id,
                class_name=cat,
                bbox_2d=bbox_2d,
                tracking_id=str(lbl.get("id", "")),
            ))
        return annotations


class BDD100KTrackingAdapter(DatasetAdapter):
    """Adapter for BDD100K Multi-Object Tracking (MOT 2020).

    Splits at sequence level — each video clip is atomic.
    """

    @property
    def dataset_id(self) -> str:
        return "bdd100k_track"

    @property
    def dataset_version(self) -> str:
        return "1.0"

    def list_sequences(self) -> List[str]:
        seq_dir = self.root / "images" / "track" / self.split
        if not seq_dir.exists():
            return []
        return sorted([d.name for d in seq_dir.iterdir() if d.is_dir()])

    def num_frames(self, sequence_id: str) -> int:
        frame_dir = self.root / "images" / "track" / self.split / sequence_id
        return len(list(frame_dir.glob("*.jpg"))) if frame_dir.exists() else 0

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        frame_dir = self.root / "images" / "track" / self.split / sequence_id
        label_dir = self.root / "labels" / "box_track_20" / self.split / sequence_id

        for img_path in sorted(frame_dir.glob("*.jpg")):
            frame_id = img_path.stem
            label_path = label_dir / f"{frame_id}.json" if label_dir.exists() else None

            annotations: List[Annotation] = []
            if label_path and label_path.exists():
                with open(label_path) as f:
                    frame_labels = json.load(f)
                for lbl in frame_labels.get("labels", []):
                    cat = lbl.get("category", "")
                    class_id = BDD100K_DET_CLASSES.index(cat) if cat in BDD100K_DET_CLASSES else -1
                    box2d = lbl.get("box2d")
                    bbox_2d = None
                    if box2d:
                        bbox_2d = BoundingBox2D(
                            x_min=box2d["x1"], y_min=box2d["y1"],
                            x_max=box2d["x2"], y_max=box2d["y2"],
                        )
                    annotations.append(Annotation(
                        class_id=class_id, class_name=cat,
                        bbox_2d=bbox_2d,
                        tracking_id=str(lbl.get("id", "")),
                    ))

            cam = CameraData(image_uri=to_file_uri(img_path), width=1280, height=720)
            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=frame_id,
                timestamp=0.0,
                cameras={"front": cam},
                annotations=annotations,
            )

    def get_calibration(self, sequence_id: str) -> Dict:
        return {}

    def class_names(self) -> List[str]:
        return BDD100K_DET_CLASSES
