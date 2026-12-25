"""Backward smoothing (src/fusion/ekf/smoother.py)."""

import numpy as np
import pytest

from src.fusion.ekf.smoother import smooth

R = np.eye(2) * 0.2**2


def test_equals_the_least_squares_solution():
    """The smoothed path is the most likely one given all measurements, which can be solved for in one step."""
    t, rng = np.array([0.0, 0.1, 0.35, 0.4, 0.9]), np.random.default_rng(0)
    z = rng.normal(0, 1, (5, 2))
    z[2] = np.nan
    n = 4 * len(t)
    info, rhs = np.zeros((n, n)), np.zeros(n)
    info[:4, :4] = np.diag([0, 0, 1 / 100, 1 / 100])  # start: velocity 0 with std 10
    for i in range(5):
        if not np.isnan(z[i, 0]):
            info[4 * i : 4 * i + 2, 4 * i : 4 * i + 2] += np.linalg.inv(R)
            rhs[4 * i : 4 * i + 2] += np.linalg.inv(R) @ z[i]
    for i, dt in enumerate(np.diff(t)):
        q = np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2))
        row = np.zeros((4, n))
        row[:, 4 * i : 4 * i + 4] = -(np.eye(4) + np.diag([dt, dt], 2))
        row[:, 4 * i + 4 : 4 * i + 8] = np.eye(4)
        info += row.T @ np.linalg.inv(q) @ row
    states, covs = smooth(t, z, R)
    np.testing.assert_allclose(states, np.linalg.solve(info, rhs).reshape(5, 4), atol=1e-6)
    all_covs = np.linalg.inv(info)
    for i in range(5):
        np.testing.assert_allclose(covs[i], all_covs[4 * i : 4 * i + 4, 4 * i : 4 * i + 4], atol=1e-6)


def test_gap_is_filled_and_less_certain():
    t = np.arange(30) * 0.1
    truth = np.stack([10 * t, 2 * t], axis=1)
    z = truth + np.random.default_rng(1).normal(0, 0.2, truth.shape)
    z[10:18] = np.nan
    states, covs = smooth(t, z, R)
    assert np.abs(states[10:18, :2] - truth[10:18]).max() < 0.4
    assert covs[14, 0, 0] > covs[5, 0, 0]


def test_one_measurement_is_returned_as_it_is():
    states, covs = smooth([3.0], [[1.0, 2.0]], R)
    np.testing.assert_allclose(states, [[1, 2, 0, 0]])
    np.testing.assert_allclose(covs[0, :2, :2], R)


@pytest.mark.parametrize("times, positions", [
    ([], np.zeros((0, 2))), ([0, 0], np.zeros((2, 2))), ([1, 0], np.zeros((2, 2))), ([0, 1], np.zeros((2, 3))),
    ([0, 1], [[np.nan, np.nan], [0, 0]]), ([0, 1], [[0, 0], [np.nan, np.nan]]), ([0, 1, 2], [[0, 0], [np.nan, 1], [0, 0]]),
    ([0, 1, 2], [[0, 0], [np.inf, 1], [0, 0]]),
])  # fmt: skip
def test_unusable_input_is_refused(times, positions):
    with pytest.raises(ValueError):
        smooth(times, positions, R)


@pytest.mark.parametrize("bad", [{"accel_density": -1.0}, {"accel_density": np.nan}, {"speed_std": 0.0}])
def test_unusable_parameters_are_refused(bad):
    with pytest.raises(ValueError, match="positive"):
        smooth([0, 1], np.zeros((2, 2)), R, **bad)
