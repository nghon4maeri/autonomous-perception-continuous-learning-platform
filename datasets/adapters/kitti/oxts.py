"""Position and motion of the KITTI vehicle, from the GPS/IMU files of the tracking benchmark (``oxts/<sequence>.txt``).

A file has one line per picture, 10 lines a second, without times. Its position is the one of the GPS/IMU box; it is moved to
the Velodyne, which is the ego frame of KITTI in this project. The result is in ``odom``: X forward and Y left of the vehicle
at the first line, Z up, origin at its Velodyne. The projection to meters is the one of the KITTI development kit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from datasets.adapters.kitti.calib import parse_kitti_calib_file

EARTH_RADIUS_M = 6378137.0
FIELDS = 30
RATE_HZ = 10.0


def read_oxts(path: Path) -> np.ndarray:
    """(lines, 30), the fields in the order of the KITTI development kit."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(len(r) != FIELDS for r in rows):
        raise ValueError(f"{path}: every line needs {FIELDS} numbers")
    values = np.array(rows, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} has a value that is not finite")
    return values


def ego_motion(oxts: np.ndarray, imu_to_velo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> poses (n, 4, 4), ego frame to odom, and velocities (n, 2) [m/s] along the axes of odom.

    ``imu_to_velo``: 4x4, from the calibration file. The velocity is the one of the GPS/IMU box, 0.8 m behind the Velodyne.
    """
    lat, lon, alt, roll, pitch, yaw, north, east = oxts[:, :8].T
    scale = np.cos(np.radians(lat[0]))
    poses = np.tile(np.eye(4), (len(oxts), 1, 1))
    poses[:, 0, 3] = scale * EARTH_RADIUS_M * np.radians(lon)
    poses[:, 1, 3] = scale * EARTH_RADIUS_M * np.log(np.tan(np.radians(90 + lat) / 2))
    poses[:, 2, 3] = alt
    poses[:, :3, :3] = Rotation.from_euler("ZYX", np.stack([yaw, pitch, roll], axis=1)).as_matrix()
    poses = poses @ np.linalg.inv(imu_to_velo)

    # Only turned around the vertical axis: odom stays level when the first line is on a slope.
    heading = np.arctan2(poses[0, 1, 0], poses[0, 0, 0])
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("z", heading).as_matrix()
    start[:3, 3] = poses[0, :3, 3]
    return np.linalg.inv(start) @ poses, np.stack([east, north], axis=1) @ start[:2, :2]


def load_ego_motion(root: Path, sequence: str, split: str = "training") -> tuple[np.ndarray, np.ndarray]:
    """``root``: the folder of the tracking benchmark. Result as in ``ego_motion``."""
    calib = parse_kitti_calib_file(Path(root) / split / "calib" / f"{sequence}.txt")
    if "Tr_imu_to_velo" not in calib:
        raise ValueError(f"the calibration of sequence {sequence} has no Tr_imu_velo")
    transform = np.eye(4)
    transform[:3] = calib["Tr_imu_to_velo"]
    return ego_motion(read_oxts(Path(root) / split / "oxts" / f"{sequence}.txt"), transform)
