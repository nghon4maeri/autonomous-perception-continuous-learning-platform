"""Persons need both sensors: a LiDAR box of a person counts for more when the camera sees a person there, and for less when not.

A person gives only a few LiDAR points, so the LiDAR model alone takes posts and bushes for persons and misses real ones. The
boxes are not moved. The weights are a logistic regression on the official val split of KITTI (3D models fc7c5a62 and 0abf91d2,
camera model 65ed7304, without the drive of tracking sequence 0004). Below 30 m it finds more persons there than the LiDAR score
from 0.45 on, with fewer false ones. Only persons use it: for cyclists the rule set before the measurement was not met, for cars the
gain was small. The restriction was chosen after the results; numbers: experiments/camera-rescores-lidar/spec.yaml.

A person inside the picture that the camera does not see needs a LiDAR score of about 0.5, a little more than without a picture.

Frames: LiDAR boxes are in the ego frame, camera boxes in pixels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from src.common.types import Detection
from src.fusion.calibration.camera import Camera
from src.fusion.tracker import Detection3D


@dataclass(frozen=True)
class CameraCheck:
    """Measure the weights again for other models."""

    classes: frozenset[str] = frozenset({"pedestrian"})  # in lower case
    min_lidar: float = 0.45  # LiDAR score of any other class, and of these while there is no picture
    min_both: float = 0.15  # probability from both sensors
    bias: float = -1.7
    lidar_weight: float = 2.3  # times the logit of the LiDAR score
    seen_weight: float = 3.23  # the camera has a box of this class there
    camera_weight: float = 0.77  # times the logit of its score
    min_overlap: float = 0.3  # IoU in the picture

    def __post_init__(self) -> None:
        for name in ("min_lidar", "min_both", "min_overlap"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)!r}")
        if not all(math.isfinite(w) for w in (self.bias, self.lidar_weight, self.seen_weight, self.camera_weight)):
            raise ValueError("the weights must be finite")
        if any(name != name.lower() for name in self.classes):
            raise ValueError("class names must be in lower case")


def confirm(
    objects: Sequence[Detection3D], boxes: Sequence[Detection] | None, camera: Camera, check: CameraCheck
) -> list[Detection3D]:
    """The LiDAR objects to believe. ``boxes``: what the camera saw at that moment, None if there is no picture: then, and for an
    object outside the picture, only the LiDAR score counts."""
    kept = []
    for obj in objects:
        place = None
        if boxes is not None and obj.class_name.lower() in check.classes:
            place = in_picture(obj, camera)
        if place is None:
            if obj.confidence >= check.min_lidar:
                kept.append(obj)
            continue
        same = [b.confidence for b in boxes if b.class_name == obj.class_name and iou(place, b.bbox) >= check.min_overlap]
        value = check.bias + check.lidar_weight * _logit(obj.confidence)
        if same:
            value += check.seen_weight + check.camera_weight * _logit(max(same))
        probability = 1 / (1 + math.exp(-value))
        if probability >= check.min_both:
            kept.append(replace(obj, confidence=probability))
    return kept


def unseen(
    objects: Sequence[Detection3D], boxes: Sequence[Detection], camera: Camera, min_lidar: float, min_overlap: float
) -> list[Detection3D]:
    """The LiDAR objects (ego frame) inside the picture over which the camera has no box of their class."""
    return [
        obj for obj in objects
        if obj.confidence >= min_lidar and (place := in_picture(obj, camera)) is not None
        and not any(b.class_name == obj.class_name and iou(place, b.bbox) >= min_overlap for b in boxes)
    ]


def in_picture(obj: Detection3D, camera: Camera) -> tuple[float, float, float, float] | None:
    """The rectangle around the box in the picture, cut at its border. None if a part is behind the camera or nothing is in it."""
    b = obj.box
    signs = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    along = signs * [b.length, b.width, b.height]
    cos, sin = math.cos(b.yaw), math.sin(b.yaw)
    corners = along @ np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]) + [b.center_x, b.center_y, b.center_z]
    pixels, _, _ = camera.project(corners)
    if np.isnan(pixels).any():
        return None
    x0, y0 = np.maximum(pixels.min(axis=0), 0)
    x1, y1 = np.minimum(pixels.max(axis=0), [camera.width, camera.height])
    return (float(x0), float(y0), float(x1), float(y1)) if x1 > x0 and y1 > y0 else None


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)
