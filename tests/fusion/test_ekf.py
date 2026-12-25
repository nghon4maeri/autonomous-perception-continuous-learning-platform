import math

import numpy as np
import pytest

from src.fusion.ekf.filter import EKF, distance, wrap


def make(position=(10.0, 0.0), std=0.2, **kw):
    return EKF(np.array(position), np.eye(2) * std**2, **{"speed_std": 10.0, "accel_density": 4.0, **kw})


def test_uncertainty_grows_with_time_and_shrinks_with_a_measurement():
    f = make()
    start = np.trace(f.p)
    f.predict(0.1)
    later = np.trace(f.p)
    f.update(f.position_innovation([10, 0], np.eye(2) * 0.04))
    assert later > start and np.trace(f.p) < later


def test_many_small_steps_equal_one_large_step():
    a, b = make(), make()
    a.x[2:] = b.x[2:] = 3, -1
    a.predict(1.0)
    for _ in range(10):
        b.predict(0.1)
    assert np.allclose(a.x, b.x) and np.allclose(a.p, b.p)


def test_velocity_is_learned_from_positions():
    f = make((0, 0))
    for i in range(1, 31):
        f.predict(0.1)
        f.update(f.position_innovation([0.8 * i, -0.2 * i], np.eye(2) * 0.04))
    assert np.allclose(f.x, [24, -6, 8, -2], atol=0.05)


def test_covariance_stays_positive_definite_over_a_long_run_with_very_different_sensors():
    f, rng = make(), np.random.default_rng(0)
    for i in range(2000):
        f.predict(0.05)
        if i % 2:
            f.update(f.position_innovation(f.x[:2] + rng.normal(0, 0.01, 2), np.eye(2) * 1e-4))
        else:
            f.update(f.bearing_innovation(math.atan2(f.x[1], f.x[0] + 50), 1e-5, [-50, 0]))
    assert np.linalg.eigvalsh(f.p)[0] > 0


def test_direction_sharpens_across_the_line_of_sight_only():
    f = make((20, 0), std=1.0)
    f.update(f.bearing_innovation(0.0, 0.005, [0, 0]))
    assert f.p[0, 0] == pytest.approx(1.0) and f.p[1, 1] < 0.011


def test_jacobian_of_the_direction_matches_a_numerical_one():
    f, sensor, step = make((12, -7)), np.array([1.5, 0.3]), 1e-6
    h = f.bearing_innovation(0.0, 0.01, sensor)[2][0]
    for axis in (0, 1):
        moved = make((12, -7))
        moved.x[axis] += step
        change = f.bearing_innovation(0.0, 0.01, sensor)[0] - moved.bearing_innovation(0.0, 0.01, sensor)[0]
        assert change[0] / step == pytest.approx(h[axis], abs=1e-6)


def test_directions_on_both_sides_of_the_cut_behind_the_sensor_are_near():
    f = make((-20, 0.01))
    assert abs(f.bearing_innovation(-math.pi + 0.001, 0.01, [0, 0])[0][0]) < 0.01
    assert wrap(3 * math.pi) == pytest.approx(-math.pi)


def test_errors_agree_with_the_covariance_the_filter_reports():
    """Mean normalised squared error over many objects is the number of states (4) when the filter is honest."""
    rng, errors, dt, density = np.random.default_rng(1), [], 0.1, 4.0
    q = np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2)) * density
    f_true = np.eye(4) + np.diag([dt, dt], 2)
    for _ in range(300):
        truth = np.array([30, 5, *rng.normal(0, 5, 2)])
        f = make(truth[:2] + rng.normal(0, 0.2, 2), speed_std=5.0)
        for _ in range(20):
            truth = f_true @ truth + rng.multivariate_normal(np.zeros(4), q)
            f.predict(dt)
            f.update(f.position_innovation(truth[:2] + rng.normal(0, 0.2, 2), np.eye(2) * 0.04))
            f.update(f.bearing_innovation(math.atan2(truth[1], truth[0]) + rng.normal(0, 0.005), 0.005, [0, 0]))
        errors.append((f.x - truth) @ np.linalg.solve(f.p, f.x - truth))
    assert 3.5 < np.mean(errors) < 4.5  # standard error of the mean: sqrt(2 * 4 / 300) = 0.16


def test_impossible_steps_are_refused():
    f = make()
    for dt in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="predict"):
            f.predict(dt)
    with pytest.raises(ValueError, match="too near"):
        f.bearing_innovation(0.0, 0.01, [10, 0.5])
    with pytest.raises(ValueError, match="positive definite"):
        make(std=0.0)
    with pytest.raises(ValueError, match="not finite"):
        f.update(f.position_innovation([float("nan"), 0], np.eye(2)))


def test_distance_counts_in_standard_deviations():
    f = make((0, 0), std=0.3)
    assert distance(f.position_innovation([1.0, 0], np.eye(2) * 0.16)) == pytest.approx(4.0)
