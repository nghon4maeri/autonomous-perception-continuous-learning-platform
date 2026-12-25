"""Run a trained detector over pictures to get boxes for labelling."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

from src.platform.labeling.auto_label import Detections

LOWEST_SCORE = 0.05  # the thresholds are picked above it
BATCH = 8


def predict(weights: Path, pictures: Sequence[Path], imgsz: int) -> Iterator[Detections]:
    """One result per picture, in their order. Uses the GPU when there is one; a few hundred pictures are fine on the CPU."""
    from ultralytics import YOLO

    net = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    for i in range(0, len(pictures), BATCH):
        # agnostic_nms: one object gets one label, not both Pedestrian and Cyclist
        results = net.predict([str(p) for p in pictures[i : i + BATCH]], imgsz=imgsz, conf=LOWEST_SCORE, iou=0.6,
                              agnostic_nms=True, device=device, verbose=False)
        for r in results:
            b = r.boxes.cpu().numpy()
            yield Detections(b.cls.astype(int), b.conf, b.xyxy)
