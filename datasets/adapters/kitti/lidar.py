"""KITTI Velodyne scans (``.bin``: float32 ``x, y, z, reflectance`` per point, no header)."""

from __future__ import annotations

import numpy as np

from ..uri import uri_to_local_path


def load_kitti_bin(point_cloud_uri: str) -> np.ndarray:
    """(N, 4) float32 of a ``file://`` scan: x, y, z in metres in the LiDAR frame (X forward, Y left, Z up;
    for KITTI this is also the ego frame) and the reflectance."""
    path = uri_to_local_path(point_cloud_uri)
    data = path.read_bytes()
    if len(data) % 16:
        raise ValueError(f"{path}: {len(data)} bytes is not a whole number of points (4 float32 each)")
    return np.frombuffer(data, dtype="<f4").reshape(-1, 4).astype(np.float32)  # astype: a writable copy
