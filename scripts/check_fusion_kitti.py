#!/usr/bin/env python3
"""Try the camera + LiDAR tracker on KITTI tracking sequences in which the vehicle (nearly) stands still.

This is a check of the code, not a benchmark: there is no 3D detector yet, so positions and camera boxes come from the
labels plus random noise, and there is no vehicle position, so only sequences without driving can be used.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.adapters.kitti.adapter import KITTITrackingAdapter  # noqa: E402
from datasets.adapters.kitti.boxes import kitti_box_to_ego  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from datasets.adapters.schema import BoundingBox3D  # noqa: E402
from src.common.types import CoordinateFrame, Detection  # noqa: E402
from src.fusion.calibration.camera import Camera  # noqa: E402
from src.fusion.ekf.filter import wrap  # noqa: E402
from src.fusion.ekf.shape import ShapeFilter  # noqa: E402
from src.fusion.ekf.smoother import smooth  # noqa: E402
from src.fusion.tracker import Detection3D, FusionConfig, FusionTracker  # noqa: E402

SEQUENCES = {"train": ["0002", "0012", "0016"], "val": ["0019"]}
CLASSES = ("Car", "Pedestrian", "Cyclist")
RATE_HZ, LIDAR_NOISE_M, CAMERA_NOISE_PX, NEAR_M = 10, 0.2, 5.0, 1.0
HEADING_NOISE, REVERSED = 0.1, 0.1  # rad, and the share of boxes with front and back mixed up


def load(adapter: KITTITrackingAdapter, sequence: str) -> list[tuple[Camera, list]]:
    """Per frame the camera, and (annotation, [x, y, z, yaw] in the ego frame) of every object."""
    frames, calib = [], adapter.get_calibration(sequence)
    for frame in adapter.iter_frames(sequence):
        camera = Camera.from_frame(next(iter(frame.cameras.values())))
        objects = [a for a in frame.annotations if a.bbox_3d is not None and a.class_name in CLASSES]
        boxes = [kitti_box_to_ego(a.bbox_3d, calib) for a in objects]
        centers = [np.array([b.center_x, b.center_y, b.center_z, b.yaw]) for b in boxes]
        frames.append((camera, list(zip(objects, centers, strict=True))))
    return frames


def run(frames: list, with_camera: bool) -> str:
    rng, tracker, pose = np.random.default_rng(0), FusionTracker(), np.eye(4)
    errors, names, rows = [], defaultdict(list), 0
    for i, (camera, objects) in enumerate(frames):
        noise, shift = rng.normal(0, LIDAR_NOISE_M, (len(objects), 2)), rng.normal(0, CAMERA_NOISE_PX, len(objects))
        found = [
            Detection3D(a.class_name, 1.0, BoundingBox3D(c[0] + n[0], c[1] + n[1], c[2], 1, 1, 1, 0, CoordinateFrame.EGO))
            for (a, c), n in zip(objects, noise, strict=True)
        ]
        tracks = tracker.add_lidar(i / RATE_HZ, found, pose)
        if with_camera:
            boxes = [
                Detection(a.class_id, a.class_name, 1.0, (a.bbox_2d.x_min + s, a.bbox_2d.y_min, a.bbox_2d.x_max + s, a.bbox_2d.y_max))
                for (a, _), s in zip(objects, shift, strict=True)
            ]
            tracks = tracker.add_camera(i / RATE_HZ, boxes, camera, pose)
        for a, c in objects:
            rows += 1
            near = [(np.hypot(*(t.position - c[:2])), t.track_id) for t in tracks if t.class_name == a.class_name]
            if near and min(near)[0] < NEAR_M:
                errors.append(min(near)[0])
                names[a.tracking_id].append(min(near)[1])
    changes = sum(a != b for seen in names.values() for a, b in zip(seen, seen[1:], strict=False))
    rms = np.sqrt(np.mean(np.square(errors)))
    return f"found {len(errors)}/{rows}, error {rms:.3f} m, names changed {changes} times"


def run_smoother(frames: list) -> str:
    """Error of the smoothed paths, with the objects told apart by the labels. The tracker has to do that itself, so
    compare this with the error of the noise, not with that of the tracker."""
    paths = defaultdict(dict)
    for i, (_, objects) in enumerate(frames):
        for a, c in objects:
            paths[a.tracking_id][i] = c[:2]
    rng, errors = np.random.default_rng(0), []
    for path in paths.values():
        steps, truth = np.array(list(path)), np.array(list(path.values()))
        states, _ = smooth(steps / RATE_HZ, truth + rng.normal(0, LIDAR_NOISE_M, truth.shape), np.eye(2) * LIDAR_NOISE_M**2)
        errors.append(((states[:, :2] - truth) ** 2).sum(axis=1))
    return f"error {np.sqrt(np.concatenate(errors).mean()):.3f} m"


def run_heading(frames: list) -> str:
    """Heading filter with the objects told apart by the labels: error of the axis, and how often it is reversed."""
    rng, c, filters = np.random.default_rng(0), FusionConfig(), {}
    errors, noise, unknown = [], [], 0
    for i, (_, objects) in enumerate(frames):
        for a, center in objects:
            z = center[3] + rng.normal(0, HEADING_NOISE) + np.pi * (rng.random() < REVERSED)
            size = (4.0, 2.0, 1.5)  # not checked here
            if a.tracking_id in filters:
                f, last = filters[a.tracking_id]
                f.predict((i - last) / RATE_HZ)
                f.update(z, size)
            else:
                f = ShapeFilter(z, size, c.heading_std, c.size_std_m, c.turn_rate_std, c.turn_density)
            filters[a.tracking_id] = f, i
            if f.heading is None:
                unknown += 1
                continue
            errors.append(wrap(f.heading - center[3]))
            noise.append(wrap(z - center[3]))

    def text(values: list) -> str:
        reverse = np.abs(values) > np.pi / 2
        axis = np.where(reverse, np.abs(values) - np.pi, values)
        return f"{np.sqrt(np.mean(axis**2)):.3f} rad, reversed {100 * reverse.mean():.1f} %"

    return f"{text(errors)} (measured {text(noise)}), unknown {100 * unknown / (unknown + len(errors)):.1f} %"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kitti-root", type=Path, default=None, help="default: from APCL_DATA_ROOT")
    root = resolve_dataset_root("kitti_tracking", ap.parse_args().kitti_root)
    print(f"labels + noise; error of the noise alone: {LIDAR_NOISE_M * 2**0.5:.3f} m")
    offsets = []
    for split, sequences in SEQUENCES.items():
        adapter = KITTITrackingAdapter(root=root, split=split, profile="local-gpu")
        for sequence in sequences:
            frames = load(adapter, sequence)
            for camera, objects in frames:
                for a, c in objects:
                    pixel, _, inside = camera.project(c[:3])
                    if inside[0]:
                        b = a.bbox_2d
                        offsets.append(pixel[0] - [(b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2])
            print(f"{split} {sequence} smoothed      : {run_smoother(frames)}")
            print(f"{split} {sequence} heading       : {run_heading(frames)}")
            for with_camera in (False, True):
                print(f"{split} {sequence} {'LiDAR + camera' if with_camera else 'LiDAR only    '}: {run(frames, with_camera)}")
    print("projected 3D center minus middle of the 2D box, median pixels (u, v):", np.round(np.median(offsets, axis=0), 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
