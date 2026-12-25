"""Extended Kalman filter for one object on the ground plane, moving at a nearly constant velocity.

State ``[x, y, vx, vy]`` in metres and metres per second. Position and velocity are in the same fixed frame (odom or
map, X forward, Y left at the start), never in the moving ego frame. The covariance is checked after every step.
"""

from __future__ import annotations

import math

import numpy as np

MIN_RANGE_M = 1.0  # the direction to something nearer than this changes too fast to be linearised


def wrap(angle: float) -> float:
    """The same angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class EKF:
    def __init__(self, position: np.ndarray, position_cov: np.ndarray, speed_std: float, accel_density: float) -> None:
        """``accel_density``: how much the velocity may wander, variance of the velocity gained per second (m^2/s^3)."""
        self.x = np.concatenate([np.asarray(position, dtype=float).reshape(2), np.zeros(2)])
        self.p = np.zeros((4, 4))
        self.p[:2, :2] = position_cov
        self.p[2:, 2:] = np.eye(2) * speed_std**2
        self.accel_density = accel_density
        self._check("start")

    def predict(self, dt: float) -> None:
        if not (math.isfinite(dt) and dt >= 0):
            raise ValueError(f"cannot predict over {dt} s")
        if dt == 0:
            return
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        # Noise of an acceleration that is random at every moment: unlike a fixed matrix it does not depend on how
        # often predict() is called.
        q = np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2)) * self.accel_density
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q
        self._check("predict")

    def position_innovation(self, z: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(difference to the measurement, its covariance, H) for a measured position (x, y) with covariance ``r``."""
        h = np.eye(2, 4)
        return np.asarray(z, dtype=float) - self.x[:2], h @ self.p @ h.T + r, h

    def bearing_innovation(self, bearing: float, std: float, sensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The same for the direction (radians from the X axis of the fixed frame) in which ``sensor`` (x, y) sees it."""
        dx, dy = self.x[:2] - np.asarray(sensor, dtype=float)
        square = dx * dx + dy * dy
        if square < MIN_RANGE_M**2:
            raise ValueError("the object is too near to the sensor for a direction")
        h = np.array([[-dy / square, dx / square, 0.0, 0.0]])
        return np.array([wrap(bearing - math.atan2(dy, dx))]), h @ self.p @ h.T + std**2, h

    def update(self, innovation: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        y, s, h = innovation
        r = s - h @ self.p @ h.T
        gain = np.linalg.solve(s, h @ self.p).T
        keep = np.eye(4) - gain @ h
        self.x = self.x + gain @ y
        self.p = keep @ self.p @ keep.T + gain @ r @ gain.T  # Joseph form: stays positive definite despite rounding
        self._check("update")

    def _check(self, step: str) -> None:
        self.p = (self.p + self.p.T) / 2
        if not (np.isfinite(self.x).all() and np.isfinite(self.p).all()):
            raise ValueError(f"the state is not finite after {step}")
        if (least := np.linalg.eigvalsh(self.p)[0]) <= 0:
            raise ValueError(f"the covariance is not positive definite after {step} (smallest eigenvalue {least:.3g})")


def distance(innovation: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
    """Squared Mahalanobis distance: how surprising the measurement is, given the uncertainty of both sides."""
    y, s, _ = innovation
    return float(y @ np.linalg.solve(s, y))
