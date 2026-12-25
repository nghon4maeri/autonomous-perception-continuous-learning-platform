"""Kalman filters for the heading and the size of one object. They are separate from its position: a 3D detector
measures them on their own, and they need no camera.

The heading is in the fixed frame of the tracks (radians from X towards Y). Detectors often confuse the front and the
back of an object, so the filter follows the axis of the object and counts which of its two ends is called the front.
A single box with a wrong axis is left out; when the boxes keep disagreeing, there is no heading.
"""

from __future__ import annotations

import math

import numpy as np

from src.fusion.ekf.filter import wrap

MAX_VOTES = 10.0  # so that an early mistake about the front can still be corrected
MAX_TURN_RATE = 1.0  # rad/s
GATE = 6.63  # 99 % of the right measurements lie within it (chi-square with 1 degree of freedom)
RESTART_AFTER = 3  # boxes in a row outside the gate: the object did turn, or the filter was wrong
MIN_AGREEMENT = 0.6  # share of the recent boxes that fit; with fewer the axis is not known


class ShapeFilter:
    def __init__(
        self, heading: float, size: tuple[float, float, float], heading_std: float, size_std: float,
        turn_rate_std: float, turn_density: float,
    ) -> None:
        """``size``: length, width, height in metres. ``turn_rate_std``: of an object seen for the first time, rad/s.
        ``turn_density``: how much the turn rate may wander, variance gained per second (rad^2/s^3)."""
        self.heading_var, self.size_var = heading_std**2, size_std**2
        self.turn_density = turn_density
        self._turn_rate_var = turn_rate_std**2
        self._agreement = 1.0
        self._start(heading)
        self.size = np.array(size, dtype=float)
        self._sizes = 1  # the size of an object does not change: the best estimate is the mean

    def _start(self, heading: float) -> None:
        self._x = np.array([heading, 0.0])  # heading and turn rate
        self._p = np.diag([self.heading_var, self._turn_rate_var])
        self._votes, self._outside = 1.0, 0

    @property
    def heading(self) -> float | None:
        """None while the measured axes do not agree with each other."""
        return wrap(float(self._x[0])) if self._agreement >= MIN_AGREEMENT else None

    @property
    def heading_std(self) -> float:
        """Of the axis. It does not cover a mix-up of front and back."""
        return math.sqrt(self._p[0, 0])

    @property
    def size_std(self) -> float:
        return math.sqrt(self.size_var / self._sizes)

    def predict(self, dt: float) -> None:
        f = np.array([[1.0, dt], [0.0, 1.0]])
        q = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * self.turn_density
        self._x, self._p = f @ self._x, f @ self._p @ f.T + q

    def update(self, heading: float, size: tuple[float, float, float]) -> None:
        self._sizes += 1
        self.size = self.size + (np.asarray(size, dtype=float) - self.size) / self._sizes
        difference = wrap(heading - self._x[0])
        same = abs(difference) <= math.pi / 2
        if not same:
            difference = wrap(difference + math.pi)
        s = self._p[0, 0] + self.heading_var
        fits = difference**2 / s <= GATE
        self._agreement += 0.1 * (fits - self._agreement)
        if not fits:
            self._outside += 1
            if self._outside >= RESTART_AFTER:
                self._start(heading)
            return
        self._outside = 0
        gain = self._p[:, 0] / s
        keep = np.eye(2) - np.outer(gain, [1.0, 0.0])
        self._x = self._x + gain * difference
        self._x[1] = np.clip(self._x[1], -MAX_TURN_RATE, MAX_TURN_RATE)
        self._p = keep @ self._p @ keep.T + np.outer(gain, gain) * self.heading_var
        if (least := np.linalg.eigvalsh(self._p)[0]) <= 0:
            raise ValueError(f"the covariance of the heading is not positive definite (smallest eigenvalue {least:.3g})")
        self._votes = min(self._votes + (1 if same else -1), MAX_VOTES)
        if self._votes < 0:
            self._x[0] += math.pi
            self._votes = -self._votes
