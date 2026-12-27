"""A traffic situation as a file (configs/carla/scenarios/*.yaml).

Every actor moves on a straight line with a speed that is known at any time, so two recordings of one scenario are the
same and the true motion needs no estimate. Road frame: origin at the start of the ego vehicle, X along the road, Y to
the left [m], headings counterclockwise from X.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NotNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Brake(_Strict):
    at_s: NotNegative
    decel: Positive  # m/s^2, until it stands


class Mover(_Strict):
    blueprint: str
    ahead_m: Finite = 0.0
    left_m: Finite = 0.0
    heading_deg: Finite = 0.0
    speed: NotNegative = 0.0  # m/s along the heading
    start_s: NotNegative = 0.0  # stands until then
    brake: Brake | None = None

    @model_validator(mode="after")
    def _brakes_after_start(self) -> Mover:
        if self.brake is not None and self.brake.at_s < self.start_s:
            raise ValueError("brake.at_s is before start_s")
        return self

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(position, velocity) in the road frame at ``t`` seconds after the start."""
        moving = max(t - self.start_s, 0.0)
        way, speed = self.speed * moving, self.speed if t >= self.start_s else 0.0
        if self.brake is not None and t > self.brake.at_s:
            braking = min(t - self.brake.at_s, self.speed / self.brake.decel)
            way = self.speed * (self.brake.at_s - self.start_s + braking) - self.brake.decel * braking**2 / 2
            speed = self.speed - self.brake.decel * braking
        heading = math.radians(self.heading_deg)
        along = np.array([math.cos(heading), math.sin(heading)])
        return np.array([self.ahead_m, self.left_m]) + way * along, speed * along


class Outage(_Strict):
    """A sensor of the ego vehicle that gives nothing for a while. It is recorded, the judge leaves its data out."""

    sensor: Literal["camera", "lidar"]
    from_s: NotNegative
    to_s: Positive  # the first moment at which it works again

    @model_validator(mode="after")
    def _some_time(self) -> Outage:
        if self.to_s <= self.from_s:
            raise ValueError("to_s is not after from_s")
        return self


class Scenario(_Strict):
    name: Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
    map: str
    weather: str  # name of a weather in carla.WeatherParameters
    duration_s: Positive
    ego: Mover
    actors: Annotated[dict[str, Mover], Field(min_length=1)]
    dangerous: str | None  # the actor that the ego vehicle hits when nobody reacts
    outages: list[Outage] = []

    @model_validator(mode="after")
    def _known_actor(self) -> Scenario:
        if self.dangerous is not None and self.dangerous not in self.actors:
            raise ValueError(f"dangerous: no actor {self.dangerous!r}")
        return self

    @classmethod
    def load(cls, path: Path) -> Scenario:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


def outline(center: np.ndarray, yaw: float, length: float, width: float) -> np.ndarray:
    """(4, 2) corners of a rectangle on the ground, in the frame of ``center`` and ``yaw`` [rad]."""
    cos, sin = math.cos(yaw), math.sin(yaw)
    half = np.array([[length, width], [length, -width], [-length, -width], [-length, width]]) / 2
    return half @ np.array([[cos, sin], [-sin, cos]]) + np.asarray(center, dtype=float)


def touching(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two convex outlines (n, 2) touch: they are apart exactly when they are apart along a side of one."""
    for shape in (a, b):
        sides = np.roll(shape, -1, axis=0) - shape
        normals = np.column_stack([-sides[:, 1], sides[:, 0]])
        pa, pb = a @ normals.T, b @ normals.T
        if ((pa.max(axis=0) < pb.min(axis=0)) | (pb.max(axis=0) < pa.min(axis=0))).any():
            return False
    return True


def outer_box(mask: np.ndarray) -> list[int] | None:
    """[x1, y1, x2, y2] around the true pixels of ``mask`` (height, width), None without any."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return [int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1] if len(rows) else None


def points_in_box(points: np.ndarray, pose: np.ndarray, extent: tuple[float, float, float], margin: float = 0.05) -> int:
    """How many ``points`` (n, 3) are in a box. ``pose``: 4x4, box to the frame of the points. ``extent``: half sizes."""
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    return int((np.abs(local) <= np.asarray(extent) + margin).all(axis=1).sum())
