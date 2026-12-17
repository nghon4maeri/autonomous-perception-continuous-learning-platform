"""Synthetic KITTI-tracking fixture for CPU smoke runs. SMOKE ONLY, never a benchmark.

Generates, under ``<root>/training``:
  image_02/<seq>/NNNNNN.png            blank 1242x375 frames (no model sees them)
  label_02/<seq>.txt                   KITTI tracking labels, boxes moving linearly
  evaluate_tracking.seqmap.val         ``<seq> empty 000000 <num_frames>`` rows

plus GT-derived noisy detections (no model involved), so a tracker comparison can run on a
machine without CUDA and without the real dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from datasets.adapters.kitti.adapter import KITTI_CLASSES
from src.common.types import Detection, TrackedObject

IMG_W, IMG_H = 1242, 375
_CAR, _PED = KITTI_CLASSES[0], KITTI_CLASSES[3]  # KITTI type names, taken from the adapter
_LANE_H = 85.0


@dataclass(frozen=True)
class FixtureInfo:
    gt_root: Path
    sequences: list[str]
    num_frames: int
    gt_tracks: dict[str, dict[int, list[TrackedObject]]]
    detections: dict[str, dict[int, list[Detection]]]


def _make_objects(rng: np.random.Generator, n_cars: int, n_peds: int):
    objs = []
    for lane in range(n_cars + n_peds):
        is_car = lane < n_cars
        w = float(rng.uniform(90, 120)) if is_car else float(rng.uniform(28, 40))
        h = 60.0 if is_car else 72.0
        objs.append(
            {
                "id": lane,
                "name": _CAR if is_car else _PED,
                "x0": float(rng.uniform(100, 800)),
                "y0": 15.0 + lane * _LANE_H,
                "vx": float(rng.uniform(-8, 8)),
                "w": w,
                "h": h,
            }
        )
    return objs


def make_kitti_tracking_fixture(
    root: Path, num_sequences: int = 2, num_frames: int = 15, seed: int = 0
) -> FixtureInfo:
    """Write the fixture and return GT tracks and noisy detections (deterministic in ``seed``)."""
    rng = np.random.default_rng(seed)
    gt_root = Path(root) / "training"
    (gt_root / "label_02").mkdir(parents=True, exist_ok=True)
    blank = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    sequences = [f"{i:04d}" for i in range(num_sequences)]
    gt_tracks: dict[str, dict[int, list[TrackedObject]]] = {}
    detections: dict[str, dict[int, list[Detection]]] = {}

    for si, seq in enumerate(sequences):
        objs = _make_objects(rng, n_cars=3 - si % 2, n_peds=1 + si % 2)
        img_dir = gt_root / "image_02" / seq
        img_dir.mkdir(parents=True, exist_ok=True)
        gt_tracks[seq], detections[seq] = {}, {}
        label_lines: list[str] = []
        for f in range(num_frames):
            cv2.imwrite(str(img_dir / f"{f:06d}.png"), blank)
            gt_f: list[TrackedObject] = []
            det_f: list[Detection] = []
            for o in objs:
                x1 = o["x0"] + o["vx"] * f
                box = (x1, o["y0"], x1 + o["w"], o["y0"] + o["h"])
                cls_id = KITTI_CLASSES.index(o["name"])
                gt_f.append(
                    TrackedObject(
                        track_id=str(o["id"]), class_id=cls_id, class_name=o["name"],
                        confidence=1.0, bbox=box,
                    )
                )
                label_lines.append(
                    f"{f} {o['id']} {o['name']} 0 0 -10 "
                    f"{box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[3]:.2f} "
                    "1.5 1.6 3.9 0 0 10 0"
                )
                if rng.random() < 0.05:  # missed detection
                    continue
                noisy = tuple(float(v) for v in np.asarray(box) + rng.normal(0, 2.0, 4))
                det_f.append(
                    Detection(cls_id, o["name"], float(rng.uniform(0.7, 0.99)), noisy)
                )
            if rng.random() < 0.2:  # low-confidence false positive
                fx = float(rng.uniform(0, IMG_W - 60))
                det_f.append(Detection(0, KITTI_CLASSES[0], float(rng.uniform(0.3, 0.5)),
                                       (fx, 330.0, fx + 50.0, 370.0)))
            gt_tracks[seq][f], detections[seq][f] = gt_f, det_f
        (gt_root / "label_02" / f"{seq}.txt").write_text("\n".join(label_lines) + "\n")

    (gt_root / "evaluate_tracking.seqmap.val").write_text(
        "".join(f"{seq} empty 000000 {num_frames:06d}\n" for seq in sequences)
    )
    return FixtureInfo(gt_root, sequences, num_frames, gt_tracks, detections)
