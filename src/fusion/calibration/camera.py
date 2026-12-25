"""Pinhole camera on the vehicle: ego points to pixels, and pixels to directions.

Frames: ``ego`` has X forward, Y left, Z up. The camera frame has X right, Y down, Z forward.
Pixels are ``(u, v)``, origin in the top left corner of the picture. No lens distortion: KITTI pictures are rectified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from datasets.adapters.schema import CameraData

MIN_DEPTH_M = 0.1  # nearer points are on or behind the lens


def check_pose(name: str, matrix: np.ndarray) -> np.ndarray:
    """A rigid 4x4 transform, or ValueError."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError(f"{name} must be a finite 4x4 matrix with last row [0, 0, 0, 1]")
    r = m[:3, :3]
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0:
        raise ValueError(f"{name} is not a rotation plus a translation (mirrored axes are CARLA data that was not converted)")
    return m


@dataclass(frozen=True, eq=False)
class Camera:
    """``intrinsic``: 3x3. ``to_ego``: 4x4, camera frame to ego frame."""

    intrinsic: np.ndarray
    to_ego: np.ndarray
    width: int
    height: int

    def __post_init__(self) -> None:
        k = np.asarray(self.intrinsic, dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("intrinsic must be a finite 3x3 matrix with positive focal lengths")
        object.__setattr__(self, "intrinsic", k)
        object.__setattr__(self, "to_ego", check_pose("to_ego", self.to_ego))

    @classmethod
    def from_frame(cls, data: CameraData) -> Camera:
        if data.intrinsic_matrix is None or data.extrinsic_matrix is None:
            raise ValueError("the camera has no calibration")
        return cls(np.array(data.intrinsic_matrix), np.array(data.extrinsic_matrix), data.width, data.height)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points (n, 3) in the ego frame -> pixels (n, 2), depth in metres (n,), and which points are in the picture (n,).

        Pixels of points that are not in front of the camera are NaN.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        rotation, origin = self.to_ego[:3, :3], self.to_ego[:3, 3]
        in_camera = (points - origin) @ rotation  # the inverse of a rotation is its transpose
        depth = in_camera[:, 2]
        front = depth > MIN_DEPTH_M
        pixels = np.full((len(points), 2), np.nan)
        flat = in_camera[front] @ self.intrinsic.T
        pixels[front] = flat[:, :2] / flat[:, 2:]
        with np.errstate(invalid="ignore"):
            inside = front & (pixels >= 0).all(axis=1) & (pixels < [self.width, self.height]).all(axis=1)
        return pixels, depth, inside

    def direction(self, u: float, v: float) -> np.ndarray:
        """Unit vector in the ego frame from the camera towards a pixel. One picture does not tell the distance."""
        ray = self.to_ego[:3, :3] @ np.linalg.solve(self.intrinsic, [u, v, 1.0])
        return ray / np.linalg.norm(ray)

    def angle_std(self, pixel_std: float) -> float:
        """Horizontal angle in radians that ``pixel_std`` pixels stand for in the middle of the picture."""
        return math.atan(pixel_std / self.intrinsic[0, 0])
