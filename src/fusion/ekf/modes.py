"""Two Kalman filters for one object: one expects it to keep its velocity, the other expects hard braking or turning.

A single filter has to choose. Tuned for ordinary traffic it is precise, but it falls behind an object that brakes hard
and then refuses its measurements. Here the measurements decide how much each filter counts (interacting multiple
model, IMM). State and frame are those of ``filter.py``: ``[x, y, vx, vy]`` in a fixed frame.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import numpy as np

from src.fusion.ekf.filter import EKF, distance

Innovation = tuple[np.ndarray, np.ndarray, np.ndarray]


def _mix(filters: Sequence[EKF], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of the weighted mixture; states that disagree make it less certain."""
    x = sum(w * f.x for w, f in zip(weights, filters, strict=True))
    return x, sum(w * (f.p + np.outer(f.x - x, f.x - x)) for w, f in zip(weights, filters, strict=True))


class TwoModeFilter:
    def __init__(self, steady: EKF, maneuver: EKF, steady_s: float, maneuver_s: float) -> None:
        """``steady_s``, ``maneuver_s``: mean time an object stays in each mode."""
        self.modes = (steady, maneuver)
        self._rates = np.array([1 / steady_s, 1 / maneuver_s])  # of leaving each mode, per second
        self.weights = self._rates[::-1] / self._rates.sum()  # the share of time in each mode

    @property
    def x(self) -> np.ndarray:
        return _mix(self.modes, self.weights)[0]

    @property
    def p(self) -> np.ndarray:
        return _mix(self.modes, self.weights)[1]

    def combined(self) -> EKF:
        """Both modes as one filter, to compare it with a measurement. Changing it does not change this object."""
        whole = copy.copy(self.modes[0])
        whole.x, whole.p = _mix(self.modes, self.weights)
        return whole

    def predict(self, dt: float) -> None:
        if dt > 0:
            # chance to be in mode j after dt when now in mode i; does not depend on how dt is divided into steps
            total = self._rates.sum()
            leave = self._rates / total * (1 - math.exp(-total * dt))
            change = np.array([[1 - leave[0], leave[0]], [leave[1], 1 - leave[1]]]) * self.weights[:, None]
            weights = change.sum(axis=0)
            mixed = [_mix(self.modes, change[:, j] / weights[j]) for j in range(2)]
            self.weights = weights
            for mode, (x, p) in zip(self.modes, mixed, strict=True):
                mode.x, mode.p = x, p
        for mode in self.modes:
            mode.predict(dt)

    def update(self, innovations: Sequence[Innovation]) -> None:
        """``innovations``: of the same measurement, one for each of ``modes``."""
        logs = np.log(np.maximum(self.weights, 1e-300))
        for i, (mode, innovation) in enumerate(zip(self.modes, innovations, strict=True)):
            logs[i] -= (distance(innovation) + np.linalg.slogdet(innovation[1])[1]) / 2
            mode.update(innovation)
        weights = np.exp(logs - logs.max())
        self.weights = weights / weights.sum()
