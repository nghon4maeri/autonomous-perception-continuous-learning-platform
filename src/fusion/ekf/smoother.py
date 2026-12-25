"""The path of one object in recorded data, each moment estimated from the measurements before AND after it.

Not for the running vehicle, which has no later measurements. The Kalman filter of ``filter.py`` runs forward, then
its states are corrected backwards (Rauch, Tung, Striebel). State and frame are those of ``filter.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.fusion.ekf.filter import EKF


def smooth(
    times: Sequence[float], positions: np.ndarray, position_cov: np.ndarray, speed_std: float = 10.0,
    accel_density: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """States (n, 4) ``[x, y, vx, vy]`` and covariances (n, 4, 4) at ``times`` (seconds, increasing).

    ``positions`` (n, 2) in a fixed frame, all of the same object. A row of NaN is a moment without a measurement: it
    is filled in. The first and the last row must be measured. ``position_cov`` (2, 2) is that of every measurement.
    One density is enough here: later measurements show a maneuver at once, so nothing has to be guessed.
    """
    t, z = np.asarray(times, dtype=float), np.asarray(positions, dtype=float)
    if t.ndim != 1 or len(t) == 0 or z.shape != (len(t), 2):
        raise ValueError(f"expected n times and (n, 2) positions, got {t.shape} and {z.shape}")
    if not (np.isfinite(t).all() and (np.diff(t) > 0).all()):
        raise ValueError("the times must be finite and increasing")
    if not (0 < speed_std < np.inf and 0 < accel_density < np.inf):
        raise ValueError("speed_std and accel_density must be positive numbers")
    missing = np.isnan(z).all(axis=1)
    if missing[0] or missing[-1] or not np.isfinite(z[~missing]).all():
        raise ValueError("the first and last position must be measured, the others measured or NaN in both values")

    ekf = EKF(z[0], position_cov, speed_std, accel_density)
    states, covs, before = [ekf.x], [ekf.p], []  # before: state and covariance just before each measurement
    for i, dt in enumerate(np.diff(t), start=1):
        ekf.predict(dt)
        before.append((ekf.x, ekf.p))
        if not missing[i]:
            ekf.update(ekf.position_innovation(z[i], position_cov))
        states.append(ekf.x)
        covs.append(ekf.p)
    for i in range(len(t) - 2, -1, -1):
        f = np.eye(4)
        f[0, 2] = f[1, 3] = t[i + 1] - t[i]
        x, p = before[i]
        gain = np.linalg.solve(p, f @ covs[i]).T
        states[i] = states[i] + gain @ (states[i + 1] - x)
        cov = covs[i] + gain @ (covs[i + 1] - p) @ gain.T
        covs[i] = (cov + cov.T) / 2
        if np.linalg.eigvalsh(covs[i])[0] <= 0:
            raise ValueError(f"the covariance at {t[i]} s is not positive definite")
    return np.array(states), np.array(covs)
