"""3D boxes between the KITTI label frame and the ego (= Velodyne) frame.

KITTI labels and result files are in the **rectified camera-0** frame (X right, Y down, Z forward), not in the frame of
camera 2 that ``kitti_extrinsics()`` describes: the two are a few centimetres apart, ``p_cam2 = p_cam0 + t``. Do not
apply the ``cam2`` extrinsic of a SensorFrame to a label box; use these functions.

The boxes here are ``BoundingBox3D`` as the adapter gives them: ``center`` is the true center (a KITTI file holds the
middle of the bottom instead), and in the camera frame ``yaw`` is KITTI's ``rotation_y``, the rotation around the Y axis
with ``yaw = 0`` along +X. In the ego frame ``yaw`` turns around +Z with ``yaw = 0`` along +X.

The vertical axes of the two frames are not exactly parallel (the calibration has a small tilt). A box stays upright in
the frame it is in; its center is converted exactly and its yaw is that of the heading seen from above, so converting
there and back returns the same box.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..schema import BoundingBox3D, CoordinateFrame
from .calib import kitti_extrinsics


def _label_to_ego(calib: dict) -> np.ndarray:
    """4x4, rectified camera 0 -> ego. ``calib``: as from ``parse_kitti_calib_file``."""
    cam2_to_ego, _ = kitti_extrinsics(calib)
    if cam2_to_ego is None:
        raise ValueError("the calibration lacks usable R0_rect, Tr_velo_to_cam or P2")
    p2 = np.asarray(calib["P2"], dtype=float)
    cam0_to_cam2 = np.eye(4)
    cam0_to_cam2[:3, 3] = np.linalg.solve(p2[:, :3], p2[:, 3])
    return np.asarray(cam2_to_ego) @ cam0_to_cam2


def kitti_box_to_ego(box: BoundingBox3D, calib: dict) -> BoundingBox3D:
    """Label box (camera frame) -> ego frame. Velocities are not carried over (KITTI labels have none)."""
    if box.coordinate_frame != CoordinateFrame.CAMERA:
        raise ValueError(f"expected a box in the camera frame, got {box.coordinate_frame!r}")
    to_ego = _label_to_ego(calib)
    x, y, z, _ = to_ego @ [box.center_x, box.center_y, box.center_z, 1.0]
    heading = to_ego[:3, :3] @ [math.cos(box.yaw), 0.0, -math.sin(box.yaw)]
    return replace(box, center_x=float(x), center_y=float(y), center_z=float(z), yaw=math.atan2(heading[1], heading[0]),
                   coordinate_frame=CoordinateFrame.EGO, velocity_x=None, velocity_y=None)


def ego_box_to_kitti(box: BoundingBox3D, calib: dict) -> BoundingBox3D:
    """Ego (or LiDAR) frame box -> camera frame, as the labels. A KITTI result line needs
    ``h w l = height width length``, ``x y z = center_x, center_y + height / 2, center_z`` and ``ry = yaw``."""
    if box.coordinate_frame not in (CoordinateFrame.EGO, CoordinateFrame.LIDAR):
        raise ValueError(f"expected a box in the ego or LiDAR frame, got {box.coordinate_frame!r}")
    to_ego = _label_to_ego(calib)
    rotation = to_ego[:3, :3]
    x, y, z, _ = np.linalg.solve(to_ego, [box.center_x, box.center_y, box.center_z, 1.0])
    # The heading in the camera's X-Z plane that, seen from above in the ego frame, points at box.yaw: it is
    # perpendicular to the ego direction "left of the heading".
    left = rotation.T @ [-math.sin(box.yaw), math.cos(box.yaw), 0.0]
    forward = np.array([left[2], -left[0]])  # (x, z)
    if forward @ (rotation.T @ [math.cos(box.yaw), math.sin(box.yaw), 0.0])[[0, 2]] < 0:
        forward = -forward
    return replace(box, center_x=float(x), center_y=float(y), center_z=float(z), yaw=math.atan2(-forward[1], forward[0]),
                   coordinate_frame=CoordinateFrame.CAMERA, velocity_x=None, velocity_y=None)
