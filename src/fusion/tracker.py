"""Objects around the vehicle from two sensors: LiDAR boxes give the position, camera boxes sharpen the direction.

Every measurement is used at its own time, so camera and LiDAR need not fire together. The camera never starts an
object, because one picture does not tell the distance.

Frames: LiDAR boxes and the camera pose are in the ego frame (X forward, Y left, Z up). Tracks are in a fixed frame
(odom or map). ``ego_pose`` (4x4, ego to the fixed frame) at the time of the measurement connects the two.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection, FusedTrack
from src.fusion.calibration.camera import Camera, check_pose
from src.fusion.ekf.filter import EKF, MIN_RANGE_M, distance
from src.fusion.ekf.modes import TwoModeFilter
from src.fusion.ekf.shape import ShapeFilter

# 99 % of the right measurements lie within these (chi-square with 2 and with 1 degrees of freedom)
GATE_POSITION, GATE_BEARING = 9.21, 6.63
# An object that starts to brake or turn may be this many times further from what both motion modes together expect, if
# the mode for that expects it. More would let a parked car take the place of its neighbour.
MANEUVER_FACTOR = 2.0
BORDER_PX = 2
EGO_FRAMES = {CoordinateFrame.EGO, CoordinateFrame.BASE_LINK}


@dataclass(frozen=True)
class Detection3D:
    """Object found by the LiDAR. ``box`` must be in the ego frame."""

    class_name: str
    confidence: float
    box: BoundingBox3D

    def __post_init__(self) -> None:
        if self.box.coordinate_frame not in EGO_FRAMES:
            raise ValueError(f"the box must be in the ego frame, got {self.box.coordinate_frame!r}")
        b = self.box
        if not all(math.isfinite(v) for v in (b.center_x, b.center_y, b.center_z, b.yaw)):
            raise ValueError("the center or the yaw of the box is not finite")
        if not all(math.isfinite(v) and v > 0 for v in (b.length, b.width, b.height)):
            raise ValueError("the size of the box is not positive")

    @property
    def size(self) -> tuple[float, float, float]:
        return self.box.length, self.box.width, self.box.height


@dataclass(frozen=True)
class FusionConfig:
    """Starting values. Only the motion (accelerations, their times, turn_density) was fitted, on KITTI tracking."""

    lidar_std_m: float = 0.2
    camera_std_px: float = 5.0  # of the middle of a camera box, plus a share of its width: the middle of the
    camera_std_width: float = 0.1  # box is not exactly the middle of the object, above all when it is near
    speed_std: float = 10.0  # m/s, of an object seen for the first time
    steady_accel_density: float = 0.3  # m^2/s^3, of an object that keeps its velocity
    maneuver_accel_density: float = 30.0  # of one that brakes or turns hard
    steady_s: float = 5.0  # mean time an object stays in each of the two modes
    maneuver_s: float = 1.0
    heading_std: float = 0.1  # rad, of a LiDAR box
    size_std_m: float = 0.2
    turn_rate_std: float = 0.5  # rad/s, of an object seen for the first time
    turn_density: float = 0.2  # rad^2/s^3
    min_lidar_hits: int = 3  # before an object is reported
    max_age_s: float = 0.5  # without any measurement
    max_position_std_m: float = 3.0  # an object seen by the camera only becomes this uncertain, then it is dropped

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if self.steady_accel_density >= self.maneuver_accel_density:
            raise ValueError("steady_accel_density must be smaller than maneuver_accel_density")


@dataclass(eq=False)
class _Track:
    id: str
    class_name: str
    filter: TwoModeFilter
    shape: ShapeFilter
    hits: int
    seen: float


class FusionTracker:
    def __init__(
        self, config: FusionConfig | None = None, frame: CoordinateFrame = CoordinateFrame.ODOM, first_id: int = 1
    ) -> None:
        self.config = config or FusionConfig()
        self.frame = frame
        self._tracks: list[_Track] = []
        self._time: float | None = None
        self._next_id = first_id

    @property
    def next_id(self) -> int:
        """Number of the next new object. A tracker that replaces this one starts with it, so that no name comes twice."""
        return self._next_id

    def add_lidar(self, timestamp: float, objects: Sequence[Detection3D], ego_pose: np.ndarray) -> list[FusedTrack]:
        pose = check_pose("ego_pose", ego_pose)
        self._advance(timestamp)
        r = np.eye(2) * self.config.lidar_std_m**2
        places = [(pose @ [o.box.center_x, o.box.center_y, o.box.center_z, 1.0])[:2] for o in objects]
        used = self._match(objects, lambda f, i: f.position_innovation(places[i], r), GATE_POSITION, timestamp)
        turns = [pose[:2, :2] @ [math.cos(o.box.yaw), math.sin(o.box.yaw)] for o in objects]
        headings = [math.atan2(t[1], t[0]) for t in turns]
        for i, track in used.items():
            track.hits += 1
            track.shape.update(headings[i], objects[i].size)
        for i, obj in enumerate(objects):
            if i not in used:
                c = self.config
                steady, maneuver = (
                    EKF(places[i], r, c.speed_std, density) for density in (c.steady_accel_density, c.maneuver_accel_density)
                )
                motion = TwoModeFilter(steady, maneuver, c.steady_s, c.maneuver_s)
                shape = ShapeFilter(headings[i], obj.size, c.heading_std, c.size_std_m, c.turn_rate_std, c.turn_density)
                self._tracks.append(_Track(str(self._next_id), obj.class_name, motion, shape, 1, timestamp))
                self._next_id += 1
        return self.tracks()

    def add_camera(
        self, timestamp: float, boxes: Sequence[Detection], camera: Camera, ego_pose: np.ndarray
    ) -> list[FusedTrack]:
        pose = check_pose("ego_pose", ego_pose)
        self._advance(timestamp)
        sensor = (pose @ camera.to_ego[:, 3])[:2]
        # a box that touches the side of the picture shows only a part of the object, so its middle is wrong
        boxes = [b for b in boxes if b.bbox[0] > BORDER_PX and b.bbox[2] < camera.width - 1 - BORDER_PX]
        bearings, stds = [], []
        for b in boxes:
            x0, y0, x1, y1 = b.bbox
            ray = pose[:3, :3] @ camera.direction((x0 + x1) / 2, (y0 + y1) / 2)
            bearings.append(math.atan2(ray[1], ray[0]))
            stds.append(camera.angle_std(math.hypot(self.config.camera_std_px, self.config.camera_std_width * (x1 - x0))))

        def innovation(state: EKF, i: int):
            if np.hypot(*(state.x[:2] - sensor)) < MIN_RANGE_M:
                return None
            return state.bearing_innovation(bearings[i], stds[i], sensor)

        self._match(boxes, innovation, GATE_BEARING, timestamp, camera=True)
        return self.tracks()

    def tracks(self) -> list[FusedTrack]:
        """Objects that the LiDAR has seen often enough.

        Position and velocity are for the time of the last call to ``add_lidar`` or ``add_camera``.
        ``last_update_timestamp`` is when a sensor last saw this object, which may be earlier: do not extrapolate from it.
        """
        return [
            FusedTrack(
                t.id, t.class_name, t.filter.x[:2].copy(), t.filter.x[2:].copy(), t.filter.p.copy(), t.seen, self.frame,
                t.shape.heading, tuple(t.shape.size.tolist()),
            )
            for t in self._tracks
            if t.hits >= self.config.min_lidar_hits
        ]

    def _advance(self, timestamp: float) -> None:
        """Move every object to the time of the measurement and drop the ones that got lost."""
        if not math.isfinite(timestamp) or (self._time is not None and timestamp < self._time):
            raise ValueError(f"measurement at {timestamp} is older than the last one at {self._time}")
        dt = 0.0 if self._time is None else timestamp - self._time
        self._time = timestamp
        self._tracks = [t for t in self._tracks if timestamp - t.seen <= self.config.max_age_s]
        for t in self._tracks:
            t.filter.predict(dt)
            t.shape.predict(dt)
        # Not for new objects: their speed is unknown, so they are always this uncertain before the second scan.
        limit = self.config.max_position_std_m**2
        self._tracks = [
            t for t in self._tracks
            if t.hits < self.config.min_lidar_hits or np.linalg.eigvalsh(t.filter.p[:2, :2])[-1] <= limit
        ]

    def _match(
        self, found: Sequence, innovation: Callable, gate: float, timestamp: float, camera: bool = False
    ) -> dict[int, _Track]:
        """Give every measurement to at most one object of its class, the least surprising way overall, and use it.

        ``camera``: leave out whatever has a second possible partner. Two people one behind the other are in the same
        direction, and a guess would pull one of them to the place of the other. A new object counts as a possible
        partner, but it is not updated: only the LiDAR may keep it alive until its distance is confirmed.
        """
        if not self._tracks or not found:
            return {}
        # Leaving an object or a measurement out costs as much as the worst pair. With a higher price a new object could
        # push a parked car off its own measurement, only because that makes one more pair.
        limit = MANEUVER_FACTOR * gate
        cost = np.full((len(self._tracks), len(found)), limit)
        values = {}
        for row, track in enumerate(self._tracks):
            whole = track.filter.combined()
            for i, obj in enumerate(found):
                if obj.class_name != track.class_name:
                    continue
                value, modes = innovation(whole, i), [innovation(mode, i) for mode in track.filter.modes]
                if value is None or any(m is None for m in modes):
                    continue
                d = distance(value)
                if d <= gate or (d < limit and min(map(distance, modes)) <= gate):
                    cost[row, i], values[row, i] = d, modes
        if camera:
            possible = cost < limit
            clear = (possible.sum(axis=1, keepdims=True) == 1) & (possible.sum(axis=0) == 1)
            clear[[t.hits < self.config.min_lidar_hits for t in self._tracks]] = False
            cost[~clear] = limit
        used = {}
        for row, i in zip(*linear_sum_assignment(cost), strict=True):
            if cost[row, i] < limit:
                track = self._tracks[row]
                track.filter.update(values[row, i])
                track.seen = timestamp
                used[int(i)] = track
        return used
