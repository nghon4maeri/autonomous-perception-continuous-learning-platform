"""How dangerous each fused object is for the ego vehicle, if both keep their velocity.

The ego vehicle is a rectangle that points along its heading, an object is a circle (the size and heading of the
track are not used yet). Only the motion of the object relative to the ego vehicle matters.

Frames: the ego state and the tracks are in the same fixed frame (odom or map, X forward and Y left at the start).
Both must be for the same moment: the time of the tracker's last ``add_lidar`` or ``add_camera`` call.
``last_update_timestamp`` of a track is not that moment and is not used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from src.common.types import CoordinateFrame, FusedTrack

_FIXED_FRAMES = {CoordinateFrame.ODOM, CoordinateFrame.MAP}
# radius of the circle around an object: between half its width and half its length
_RADIUS_M = {"car": 1.5, "van": 1.7, "truck": 3.0, "cyclist": 0.9, "pedestrian": 0.4}


class RiskLevel(StrEnum):
    NONE = "none"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True, eq=False)
class EgoState:
    """The ego vehicle in the fixed frame ``coordinate_frame`` (odom or map).

    position (x, y) [m] of the origin of the vehicle, heading [rad] from the X axis towards the Y axis, velocity
    (vx, vy) [m/s] along the axes of the fixed frame, not of the vehicle.
    """

    position: np.ndarray
    heading: float
    velocity: np.ndarray
    coordinate_frame: CoordinateFrame = CoordinateFrame.ODOM

    def __post_init__(self) -> None:
        for name in ("position", "velocity"):
            value = np.array(getattr(self, name), dtype=float)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise ValueError(f"ego {name} must be two finite numbers, got {value!r}")
            object.__setattr__(self, name, value)
        if not math.isfinite(self.heading):
            raise ValueError(f"ego heading must be finite, got {self.heading!r}")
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

    risks = []
    for track in tracks:
        if track.coordinate_frame != ego.coordinate_frame:
            raise ValueError(
                f"track {track.track_id} is in {track.coordinate_frame}, the ego state in {ego.coordinate_frame}"
            )
        state = np.concatenate([track.position, track.velocity])
        if not (np.isfinite(state).all() and np.isfinite(track.covariance).all()):
            raise ValueError(f"track {track.track_id} has a value that is not finite")
        radius = config.radius_m.get(track.class_name.lower(), config.other_radius_m)
        p = (track.position - ego.position) @ turn
        v = (track.velocity - ego.velocity) @ turn
        if math.hypot(*v) < config.min_speed_mps:
            v = np.zeros(2)
        contact = float(_first_contact(p[None], v[None], low, high, radius)[0])
        gap, when = (0.0, contact) if math.isfinite(contact) else _closest(p, v, low, high, radius)

        states = state + draws @ np.linalg.cholesky(track.covariance).T
        hits = _first_contact(
            (states[:, :2] - ego.position) @ turn, (states[:, 2:] - ego.velocity) @ turn, low, high, radius
        )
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


def _corners(low: np.ndarray, high: np.ndarray) -> list[np.ndarray]:
    return [np.array([x, y]) for x in (low[0], high[0]) for y in (low[1], high[1])]


def _first_contact(p: np.ndarray, v: np.ndarray, low: np.ndarray, high: np.ndarray, radius: float) -> np.ndarray:
    """First time >= 0 at which a circle at ``p`` (n, 2) moving with ``v`` (n, 2) touches the rectangle, else inf.

    Ego-heading axes, relative to the ego vehicle. The centers that touch form a rectangle with round corners: two
    rectangles and four circles. The first contact is the earliest time of entering one of the six.
    """
    def entry(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        return np.where((start <= end) & (end >= 0), np.maximum(start, 0.0), np.inf)

    times = []
    for grow in (np.array([radius, 0.0]), np.array([0.0, radius])):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            a, b = (low - grow - p) / v, (high + grow - p) / v
        # without motion along an axis the center is between the two sides either always or never
        between = np.where((low - grow <= p) & (p <= high + grow), np.inf, -np.inf)
        start, end = np.where(v == 0, -between, np.minimum(a, b)), np.where(v == 0, between, np.maximum(a, b))
        times.append(entry(start.max(axis=1), end.min(axis=1)))
    speed2 = (v * v).sum(axis=1)
    for corner in _corners(low, high):
        d = p - corner
        along = (d * v).sum(axis=1)
        outside = (d * d).sum(axis=1) - radius**2
        square = along**2 - speed2 * outside
        root = np.sqrt(np.maximum(square, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            moving = np.where(square >= 0, entry((-along - root) / speed2, (-along + root) / speed2), np.inf)
        times.append(np.where(speed2 == 0, np.where(outside <= 0, 0.0, np.inf), moving))
    return np.min(times, axis=0)


def _closest(p: np.ndarray, v: np.ndarray, low: np.ndarray, high: np.ndarray, radius: float) -> tuple[float, float]:
    """(smallest gap, the first time it is reached) for an object that never touches the ego vehicle.

    A straight path that stays clear of a rectangle is nearest to it now or where it passes one of the corners.
    """
    speed2 = float(v @ v)
    times = [0.0] + [max(float((c - p) @ v) / speed2, 0.0) for c in _corners(low, high) if speed2 > 0]
    gaps = [float(np.linalg.norm(q - np.clip(q, low, high))) - radius for q in (p + v * t for t in times)]
    least = min(gaps)
    return least, min(t for t, gap in zip(times, gaps, strict=True) if gap <= least + 1e-9)
