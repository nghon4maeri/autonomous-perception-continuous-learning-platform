"""How dangerous each fused object is for the ego vehicle, if the object keeps its velocity and the ego vehicle its speed.

The ego vehicle is a rectangle that points along its heading. An object whose heading and size are known is a rectangle
too, any other object is a circle with a radius for its class. Objects go straight on. The ego vehicle goes on with the turn
it is in, which fades away; without that, every car parked along a bend would look like a collision. The turn of other
objects is left out on purpose: tried on the KITTI tracking drives, it gave no fewer false alarms and missed near passes.
Only the motion relative to the ego vehicle matters. The uncertainty of heading and size is not part of the probability.

Frames: the ego state and the tracks are in the same fixed frame (odom or map, X forward and Y left at the start).
Both must be for the same moment: the time of the tracker's last ``add_lidar`` or ``add_camera`` call.
``last_update_timestamp`` of a track is not that moment and is not used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from src.common.types import CoordinateFrame, FusedTrack

_PART_S = 0.1  # a bend is driven in straight parts of this duration
_JOINED = 5  # so many of them are looked at together to leave out what is far away
_FIXED_FRAMES = {CoordinateFrame.ODOM, CoordinateFrame.MAP}
# radius of the circle around an object without a known heading and size: between half its width and half its length
_RADIUS_M = {"car": 1.5, "van": 1.7, "truck": 3.0, "cyclist": 0.9, "pedestrian": 0.4}


class RiskLevel(StrEnum):
    NONE = "none"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True, eq=False)
class EgoState:
    """The ego vehicle in the fixed frame ``coordinate_frame`` (odom or map).

    position (x, y) [m] of the origin of the vehicle, heading [rad] from the X axis towards the Y axis, velocity
    (vx, vy) [m/s] along the axes of the fixed frame, not of the vehicle. turn_rate [rad/s], positive to the left.
    """

    position: np.ndarray
    heading: float
    velocity: np.ndarray
    coordinate_frame: CoordinateFrame = CoordinateFrame.ODOM
    turn_rate: float = 0.0

    def __post_init__(self) -> None:
        for name in ("position", "velocity"):
            value = np.array(getattr(self, name), dtype=float)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise ValueError(f"ego {name} must be two finite numbers, got {value!r}")
            object.__setattr__(self, name, value)
        if not math.isfinite(self.heading):
            raise ValueError(f"ego heading must be finite, got {self.heading!r}")
        if not math.isfinite(self.turn_rate):
            raise ValueError(f"ego turn rate must be finite, got {self.turn_rate!r}")
        if self.coordinate_frame not in _FIXED_FRAMES:
            raise ValueError(f"the ego state must be in odom or map, got {self.coordinate_frame!r}")


@dataclass(frozen=True)
class RiskConfig:
    """Starting values, not tuned on data."""

    # outline of the ego vehicle around its origin
    ego_front_m: float = 2.5
    ego_rear_m: float = 2.5
    ego_width_m: float = 2.0
    radius_m: dict[str, float] = field(default_factory=dict)  # by class name in lower case; the rest keeps its default
    other_radius_m: float = 1.5  # any other class
    min_speed_mps: float = 0.1  # a slower relative motion counts as none
    min_turn_rate: float = 0.02  # rad/s, a slower turn of the ego vehicle counts as none
    turn_fade_s: float = 2.0  # after this time a turn has 37 % of its rate left; chosen on the KITTI tracking drives
    danger_ttc_s: float = 2.0
    warning_ttc_s: float = 5.0
    danger_probability: float = 0.5
    warning_probability: float = 0.4  # lower, and traffic in the next lane warns all the time
    samples: int = 2000  # possible states per object for the probability

    def __post_init__(self) -> None:
        if wrong := [name for name in self.radius_m if name != name.lower()]:
            raise ValueError(f"class names in radius_m must be in lower case, got {wrong}")
        object.__setattr__(self, "radius_m", _RADIUS_M | self.radius_m)
        numbers = {name: value for name, value in vars(self).items() if name != "radius_m"}
        for name, value in {**numbers, **self.radius_m}.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if self.danger_ttc_s > self.warning_ttc_s:
            raise ValueError("danger_ttc_s must not be longer than warning_ttc_s")
        if max(self.danger_probability, self.warning_probability) > 1:
            raise ValueError("a probability cannot be larger than 1")


@dataclass(frozen=True)
class Risk:
    """Risk of one object. Distances and times do not depend on the frame."""

    track_id: str
    class_name: str
    level: RiskLevel
    closest_gap_m: float  # smallest space between the two outlines from now on, 0 if they touch
    time_to_closest_s: float  # when that is; for touching outlines the first contact
    ttc_s: float | None  # first contact of the estimated motion, 0 if touching now, None if they never touch
    probability: float  # share of the possible states that make contact within warning_ttc_s


def assess_risk(tracks: Sequence[FusedTrack], ego: EgoState, config: RiskConfig | None = None) -> list[Risk]:
    """One ``Risk`` per track, in the same order. ``tracks`` and ``ego`` must be in the same fixed frame and for
    the same moment (see the module docstring).

    The probability comes from random states drawn from the covariance of the track. The ego state counts as exact.
    """
    config = config or RiskConfig()
    cos, sin = math.cos(ego.heading), math.sin(ego.heading)
    # rows of the fixed frame -> rows of the frame that has its axes along the heading of the ego vehicle
    turn = np.array([[cos, -sin], [sin, cos]])
    low = np.array([-config.ego_rear_m, -config.ego_width_m / 2])
    high = np.array([config.ego_front_m, config.ego_width_m / 2])
    # the same draws for every object and call, so the same input always gives the same answer
    draws = np.random.default_rng(0).standard_normal((config.samples, 4))
    # the turn rate of a vehicle that stands still is only noise
    turns = abs(ego.turn_rate) >= config.min_turn_rate and math.hypot(*ego.velocity) >= config.min_speed_mps
    bend = _bend(ego, config) if turns else None

    risks = []
    for track in tracks:
        if track.coordinate_frame != ego.coordinate_frame:
            raise ValueError(
                f"track {track.track_id} is in {track.coordinate_frame}, the ego state in {ego.coordinate_frame}"
            )
        state = np.concatenate([track.position, track.velocity])
        if not (np.isfinite(state).all() and np.isfinite(track.covariance).all()):
            raise ValueError(f"track {track.track_id} has a value that is not finite")

        def shape_at(angle: float | np.ndarray, track: FusedTrack = track) -> _Circle | _Box:
            """The outlines after the ego vehicle has turned by ``angle``, or by every one of k angles."""
            if track.heading is None or track.size is None:
                return _Circle(low, high, config.radius_m.get(track.class_name.lower(), config.other_radius_m))
            return _Box(low, high, track.heading - ego.heading - angle, track.size[0], track.size[1])

        p = (track.position - ego.position) @ turn
        v = (track.velocity - ego.velocity) @ turn
        if math.hypot(*v) < config.min_speed_mps:
            v = np.zeros(2)
        states = state + draws @ np.linalg.cholesky(track.covariance).T
        if bend is None:
            shape = shape_at(0.0)
            contact = float(shape.first_contact(p[None], v[None])[0])
            gap, when = (0.0, contact) if math.isfinite(contact) else map(float, _closest(p, v, shape))
            hits = shape.first_contact((states[:, :2] - ego.position) @ turn, (states[:, 2:] - ego.velocity) @ turn)
        else:
            around = shape_at(0.0).reach_m
            contact = float(bend.first_contact(state[None], shape_at, around)[0])
            gap, when = (0.0, contact) if math.isfinite(contact) else bend.closest(state, shape_at, around)
            hits = bend.first_contact(states, shape_at, around, until=config.warning_ttc_s)
        probability = float(np.mean(hits <= config.warning_ttc_s))
        # The estimate alone is enough for a level; the uncertainty can only raise it.
        if contact <= config.danger_ttc_s or np.mean(hits <= config.danger_ttc_s) >= config.danger_probability:
            level = RiskLevel.DANGER
        elif contact <= config.warning_ttc_s or probability >= config.warning_probability:
            level = RiskLevel.WARNING
        else:
            level = RiskLevel.NONE
        ttc = contact if math.isfinite(contact) else None
        risks.append(Risk(track.track_id, track.class_name, level, gap, when, ttc, probability))
    return risks


def _bend(ego: EgoState, config: RiskConfig) -> _Bend:
    """The way of an ego vehicle that turns, in short straight parts up to warning_ttc_s and a last one without an end."""
    times = np.append(np.arange(0, config.warning_ttc_s, _PART_S), config.warning_ttc_s)
    fine = np.linspace(0, config.warning_ttc_s, 501)
    angles = ego.turn_rate * config.turn_fade_s * (1 - np.exp(-fine / config.turn_fade_s))
    cos, sin = np.cos(angles), np.sin(angles)
    speed = np.stack([cos * ego.velocity[0] - sin * ego.velocity[1], sin * ego.velocity[0] + cos * ego.velocity[1]], axis=1)
    way = np.vstack([np.zeros(2), np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(fine)[:, None], axis=0)])
    places = ego.position + np.stack([np.interp(times, fine, w) for w in way.T], axis=1)
    middle = np.interp((times[:-1] + times[1:]) / 2, fine, angles)
    velocities = np.diff(places, axis=0) / np.diff(times)[:, None]
    return _Bend(
        ego.heading, np.append(middle, angles[-1]), times, np.append(np.diff(times), math.inf), places,
        np.vstack([velocities, speed[-1]]),
    )


@dataclass(frozen=True, eq=False)
class _Bend:
    """The way of the ego vehicle in k straight parts: angle turned, start time, duration (k,), position and velocity (k, 2)
    in the fixed frame. ``shape_at`` below gives the outlines for an angle, ``around`` is the largest distance between
    the two centers at which they can touch: with it most parts need no exact answer."""

    heading: float
    angles: np.ndarray
    starts: np.ndarray
    durations: np.ndarray
    places: np.ndarray
    velocities: np.ndarray

    def _far(self, states: np.ndarray, every: int = 1) -> tuple[np.ndarray, float]:
        """Smallest distance (parts, n) between the two centers, for object states (n, 4).

        ``every``: join so many parts to one straight line; the second value says how far that is off at most.
        """
        first = np.arange(0, len(self.starts) - 1, every)
        starts, places = np.append(self.starts[first], self.starts[-1]), np.vstack([self.places[first], self.places[-1:]])
        durations = np.append(np.diff(starts), math.inf)
        velocities = np.vstack([np.diff(places, axis=0) / durations[:-1, None], self.velocities[-1:]])
        off = self.places - np.stack([np.interp(self.starts, starts, way) for way in places.T], axis=1)
        x, y = (states[:, i] + np.outer(starts, states[:, i + 2]) - places[:, i, None] for i in (0, 1))
        vx, vy = (states[:, i + 2] - velocities[:, i, None] for i in (0, 1))
        nearest = np.clip(-(x * vx + y * vy) / np.maximum(vx * vx + vy * vy, 1e-12), 0.0, durations[:, None])
        return np.hypot(x + vx * nearest, y + vy * nearest), float(np.hypot(*off.T).max())

    def _seen(self, states: np.ndarray, parts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions at the start of the parts and velocities (k, n, 2) of the object states (n, 4), in the axes of the ego vehicle."""
        cos, sin = np.cos(self.heading + self.angles[parts]), np.sin(self.heading + self.angles[parts])
        turn = np.stack([np.stack([cos, -sin], axis=1), np.stack([sin, cos], axis=1)], axis=1)
        p = states[:, :2] + states[:, 2:] * self.starts[parts, None, None] - self.places[parts, None]
        return p @ turn, (states[:, 2:] - self.velocities[parts, None]) @ turn

    def first_contact(self, states: np.ndarray, shape_at: Callable, around: float, until: float = math.inf) -> np.ndarray:
        """First time >= 0 at which each of the object states (n, 4) touches, else inf."""
        first = np.full(len(states), np.inf)
        distance, off = self._far(states, _JOINED)
        near = distance <= around + off
        last = len(self.starts) - 1
        for joined, close in enumerate(near):
            parts = np.arange(joined * _JOINED, min((joined + 1) * _JOINED, last)) if joined < len(near) - 1 else np.array([last])
            parts = parts[self.starts[parts] < until]
            open_ = np.flatnonzero(close & np.isinf(first))
            if len(parts) and len(open_):
                t = shape_at(self.angles[parts]).first_contact(*self._seen(states[open_], parts))
                first[open_] = np.where(t <= self.durations[parts, None], self.starts[parts, None] + t, np.inf).min(axis=0)
        return first

    def closest(self, state: np.ndarray, shape_at: Callable, around: float) -> tuple[float, float]:
        """As ``_closest``, for one object state (4,) that never touches."""
        distance = self._far(state[None])[0][:, 0]
        parts = np.flatnonzero(distance - around <= distance.min())  # no gap is larger than the distance of the centers
        p, v = self._seen(state[None], parts)
        gaps, times = _closest(p[:, 0], v[:, 0], shape_at(self.angles[parts]), self.durations[parts])
        least = gaps.min()
        return float(least), float((self.starts[parts] + times)[gaps <= least + 1e-9].min())


def _corners(low: np.ndarray, high: np.ndarray) -> list[np.ndarray]:
    return [np.array([x, y]) for x in (low[0], high[0]) for y in (low[1], high[1])]


def _outermost(low: np.ndarray, high: np.ndarray) -> float:
    """Distance of the farthest corner from the origin."""
    return max(float(np.hypot(*corner)) for corner in _corners(low, high))


def _entry(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """First moment >= 0 between ``start`` and ``end``, else inf."""
    return np.where((start <= end) & (end >= 0), np.maximum(start, 0.0), np.inf)


def _between(p: np.ndarray, v: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """First time >= 0 at which every coordinate of ``p + v t`` (..., k) lies between ``low`` and ``high``, else inf."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a, b = (low - p) / v, (high - p) / v
    # without motion along an axis the center is between the two sides either always or never
    inside = np.where((low <= p) & (p <= high), np.inf, -np.inf)
    start, end = np.where(v == 0, -inside, np.minimum(a, b)), np.where(v == 0, inside, np.maximum(a, b))
    return _entry(start.max(axis=-1), end.min(axis=-1))


class _Circle:
    """An object of ``radius`` and the ego rectangle from ``low`` to ``high``. Ego-heading axes, relative to the ego vehicle."""

    def __init__(self, low: np.ndarray, high: np.ndarray, radius: float) -> None:
        self.low, self.high, self.radius = low, high, radius
        self.turning_points = np.array(_corners(low, high))
        self.reach_m = _outermost(low, high) + radius

    def first_contact(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """First time >= 0 at which an object with its center at ``p`` (..., n, 2) moving with ``v`` touches, else inf.

        The centers that touch form a rectangle with round corners: two rectangles and four circles. The first contact is
        the earliest time of entering one of the six.
        """
        times = [_between(p, v, self.low - grow, self.high + grow)
                 for grow in (np.array([self.radius, 0.0]), np.array([0.0, self.radius]))]
        speed2 = (v * v).sum(axis=-1)
        for corner in self.turning_points:
            d = p - corner
            along = (d * v).sum(axis=-1)
            outside = (d * d).sum(axis=-1) - self.radius**2
            square = along**2 - speed2 * outside
            root = np.sqrt(np.maximum(square, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                moving = np.where(square >= 0, _entry((-along - root) / speed2, (-along + root) / speed2), np.inf)
            times.append(np.where(speed2 == 0, np.where(outside <= 0, 0.0, np.inf), moving))
        return np.min(times, axis=0)

    def gap(self, q: np.ndarray) -> np.ndarray:
        """Space (..., n) between the outlines for centers ``q`` (..., n, 2)."""
        return _outside(q, self.low, self.high) - self.radius


class _Box:
    """An object of ``length`` x ``width`` turned by ``angle`` against the ego vehicle, and the ego rectangle.

    With an array of k angles all positions and velocities are (k, n, 2)."""

    def __init__(self, low: np.ndarray, high: np.ndarray, angle: float | np.ndarray, length: float, width: float) -> None:
        self.low, self.high = low, high
        cos, sin = np.cos(angle), np.sin(angle)
        # along the object and to its left
        self.axes = np.stack([np.stack([cos, sin], axis=-1), np.stack([-sin, cos], axis=-1)], axis=-2)
        self.half = np.array([length, width]) / 2
        self.corners = np.array(_corners(-self.half, self.half)) @ self.axes  # around its center
        # Two convex outlines are apart exactly when they are apart along a side of one of them.
        self.normals = np.concatenate([np.broadcast_to(np.eye(2), self.axes.shape), self.axes], axis=-2).swapaxes(-1, -2)
        self.ego = np.array(_corners(low, high))
        ego, own = self.ego @ self.normals, self.corners @ self.normals
        lowest = ego.min(axis=-2, keepdims=True) - own.max(axis=-2, keepdims=True)
        self.reach = lowest, ego.max(axis=-2, keepdims=True) - own.min(axis=-2, keepdims=True)
        self.reach_m = _outermost(low, high) + float(np.hypot(*self.half))

    @property
    def turning_points(self) -> np.ndarray:
        """The centers (..., 16, 2) at which a corner of one outline touches a corner of the other."""
        between = self.ego[:, None] - self.corners[..., None, :, :]
        return between.reshape(*between.shape[:-3], -1, 2)

    def first_contact(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """As for the circle."""
        return _between(p @ self.normals, v @ self.normals, *self.reach)

    def gap(self, q: np.ndarray) -> np.ndarray:
        """As for the circle, while they are apart: it is smallest at a corner of one of them."""
        own = q[..., None, :] + self.corners[..., None, :, :]
        ego = (self.ego - q[..., None, :]) @ self.axes.swapaxes(-1, -2)[..., None, :, :]  # as the object sees them
        return np.minimum(_outside(own, self.low, self.high).min(axis=-1), _outside(ego, -self.half, self.half).min(axis=-1))


def _outside(q: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    d = np.maximum(np.maximum(low - q, q - high), 0.0)
    return np.hypot(d[..., 0], d[..., 1])


def _closest(
    p: np.ndarray, v: np.ndarray, shape: _Circle | _Box, until: float | np.ndarray = math.inf
) -> tuple[np.ndarray, np.ndarray]:
    """(smallest gap up to ``until``, the first time it is reached) for an object that never touches the ego vehicle.

    ``p`` and ``v`` are (2,), or (k, 2) for a shape with k angles. On a straight path the gap is smallest now or where the
    center passes one of the turning points.
    """
    p, v, until = p[..., None, :], v[..., None, :], np.asarray(until)[..., None]
    speed2 = (v * v).sum(axis=-1)
    passing = ((shape.turning_points - p) * v).sum(axis=-1) / np.where(speed2 > 0, speed2, 1.0)
    times = np.clip(np.concatenate([np.zeros(speed2.shape), passing], axis=-1), 0.0, until)
    gaps = shape.gap(p + v * times[..., None])
    least = gaps.min(axis=-1)
    return least, np.where(gaps <= least[..., None] + 1e-9, times, np.inf).min(axis=-1)
