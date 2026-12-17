"""Coordinate transforms between dataset-native frames and the ROS convention.

CARLA uses Unreal Engine's left-handed frame (X fwd, Y right, Z up, yaw in
degrees). ROS (REP-103) is right-handed (X fwd, Y left, Z up, yaw in radians).
The conversion is a Y-axis sign flip: ros_y = -carla_y, ros_yaw = -carla_yaw.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Tuple

from .schema import BoundingBox3D, CoordinateFrame


def carla_to_ros_point(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert a point from carla_world (left-handed) to ROS (right-handed).

    Frame in:  carla_world (X fwd, Y right, Z up), meters.
    Frame out: ROS map-aligned axes (X fwd, Y left, Z up), meters.
    """
    return x, -y, z


def carla_to_ros_bbox(box: BoundingBox3D, *, yaw_in_degrees: bool = True) -> BoundingBox3D:
    """Convert a CARLA bounding box to the ROS convention.

    Frame in:  box.coordinate_frame must be CoordinateFrame.CARLA_WORLD
               (X fwd, Y right, Z up; yaw in degrees unless yaw_in_degrees=False).
    Frame out: CoordinateFrame.MAP (REP-103 axes; CARLA world is a fixed global
               frame, equivalent to the REP-105 map frame). yaw in radians.
    Dimensions are unchanged; velocity_y is sign-flipped when present.

    Raises:
        ValueError: if the input box is not in the carla_world frame.
    """
    if box.coordinate_frame != CoordinateFrame.CARLA_WORLD:
        raise ValueError(
            f"carla_to_ros_bbox requires coordinate_frame='carla_world', "
            f"got {box.coordinate_frame!r}"
        )
    yaw = math.radians(box.yaw) if yaw_in_degrees else box.yaw
    return replace(
        box,
        center_y=-box.center_y,
        yaw=-yaw,
        velocity_y=None if box.velocity_y is None else -box.velocity_y,
        coordinate_frame=CoordinateFrame.MAP,
    )
