"""Coordinate transforms between dataset-native frames and the ROS convention.

CARLA uses Unreal Engine's left-handed frame (X fwd, Y right, Z up, yaw in
degrees). ROS (REP-103) is right-handed (X fwd, Y left, Z up, yaw in radians).
The conversion is a Y-axis sign flip: ros_y = -carla_y, ros_yaw = -carla_yaw.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .schema import BoundingBox3D, CoordinateFrame


def carla_to_ros_point(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert a point from carla_world (left-handed) to ROS (right-handed).

    Frame in:  carla_world (X fwd, Y right, Z up), meters.
    Frame out: ROS map-aligned axes (X fwd, Y left, Z up), meters.
    """
    return x, -y, z


def carla_to_ros_pose(pose: list[list[float]]) -> list[list[float]]:
    """Convert a 4x4 pose between two left-handed CARLA frames to the same pose between right-handed ones.

    Frame in:  actor (X fwd, Y right, Z up) -> carla_world.
    Frame out: ego (X fwd, Y left, Z up) -> map. The same function converts back.
    """
    return [[-value if (row == 1) != (column == 1) else value for column, value in enumerate(values)]
            for row, values in enumerate(pose)]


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
