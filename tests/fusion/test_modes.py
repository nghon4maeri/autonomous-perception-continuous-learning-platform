"""Two-mode filter (src/fusion/ekf/modes.py) alone and in the tracker."""

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame
from src.fusion.ekf.filter import EKF
from src.fusion.ekf.modes import TwoModeFilter
from src.fusion.tracker import Detection3D, FusionConfig, FusionTracker

R = np.eye(2) * 0.2**2


def _filter(steady=0.3, maneuver=30.0):
    return TwoModeFilter(*(EKF(np.zeros(2), R, 10.0, q) for q in (steady, maneuver)), steady_s=5, maneuver_s=1)


def _step(f, z, dt=0.1):
    f.predict(dt)
    f.update([m.position_innovation(z, R) for m in f.modes])


def _path(kind, seed):
    """Position every 0.1 s of a car at 15 m/s that after 3 s goes on, brakes with 8 m/s^2 or turns with 0.5 rad/s."""
    rng, p, v = np.random.default_rng(seed), np.zeros(2), np.array([15.0, 0.0])
    for i in range(700):
        if i % 10 == 0:
            yield p + rng.normal(0, 0.2, 2)
        if i >= 300 and kind == "brake":
            v = v * max(0.0, 1 - 0.08 / max(np.linalg.norm(v), 1e-9))
        elif i >= 300 and kind == "turn":
            c, s = np.cos(0.005), np.sin(0.005)
            v = np.array([[c, -s], [s, c]]) @ v
        p = p + v * 0.01


def test_equal_modes_are_one_filter():
    two, one = _filter(4.0, 4.0), EKF(np.zeros(2), R, 10.0, 4.0)
    for z in _path("turn", 0):
        _step(two, z)
        one.predict(0.1)
        one.update(one.position_innovation(z, R))
    np.testing.assert_allclose(two.x, one.x, atol=1e-8)
    np.testing.assert_allclose(two.p, one.p, atol=1e-8)


def test_measurements_choose_the_mode():
    f, share = _filter(), []
    for z in _path("brake", 0):
        _step(f, z)
        share.append(f.weights[1])
    assert np.mean(share[15:30]) < 0.3 and max(share[30:45]) > 0.6
    assert f.weights.sum() == pytest.approx(1)


def test_mode_weights_do_not_depend_on_the_steps():
    a, b = _filter(), _filter()
    a.weights = b.weights = np.array([1.0, 0.0])
    a.predict(0.4)
    for _ in range(4):
        b.predict(0.1)
    np.testing.assert_allclose(a.weights, b.weights)
    before = a.weights.copy()
    a.predict(0.0)
    np.testing.assert_array_equal(a.weights, before)


def test_impossible_measurement_leaves_a_valid_state():
    f = _filter()
    _step(f, np.array([1e5, -1e5]))
    assert np.isfinite(f.x).all() and np.linalg.eigvalsh(f.p)[0] > 0 and np.isfinite(f.weights).all()


def test_combined_is_a_copy():
    f = _filter()
    whole, x = f.combined(), f.x
    whole.predict(1.0)
    whole.x += 5
    np.testing.assert_array_equal(f.x, x)


@pytest.mark.parametrize("kind", ["brake", "turn"])
def test_hard_maneuver_keeps_the_object(kind):
    """A single filter as precise as the steady mode loses it (more than one id per run)."""

    def ids(config):
        count = 0
        for seed in range(10):
            tracker, seen = FusionTracker(config), set()
            for i, z in enumerate(_path(kind, seed)):
                box = BoundingBox3D(z[0], z[1], 0, 4, 2, 1.5, 0, CoordinateFrame.EGO)
                seen |= {t.track_id for t in tracker.add_lidar(i * 0.1, [Detection3D("Car", 1.0, box)], np.eye(4))}
            count += len(seen)
        return count

    assert ids(FusionConfig()) <= 11
    assert ids(FusionConfig(maneuver_accel_density=0.31)) > 20


def _car(x, y):
    return Detection3D("Car", 1.0, BoundingBox3D(x, y, 0, 4, 2, 1.5, 0, CoordinateFrame.EGO))


def _parked(*cars):
    tracker = FusionTracker()
    for i in range(20):
        tracker.add_lidar(i * 0.1, [_car(*c) for c in cars], np.eye(4))
    return tracker


def test_new_object_does_not_push_a_parked_car_off_its_place():
    """Car 2 is not seen for once and something new appears on the other side of car 1."""
    tracks = _parked((20, 0), (20, -1.8)).add_lidar(2.0, [_car(20, 0), _car(20, 1.8)], np.eye(4))
    np.testing.assert_allclose([t.position for t in tracks], [[20, 0], [20, -1.8]], atol=0.01)
    np.testing.assert_allclose([t.velocity for t in tracks], 0, atol=0.01)


def test_hidden_parked_car_does_not_take_the_next_lane():
    (track,) = _parked((20, 0)).add_lidar(2.4, [_car(20, 3)], np.eye(4))
    np.testing.assert_allclose(track.position, [20, 0], atol=0.01)


def test_modes_must_differ_in_the_right_direction():
    with pytest.raises(ValueError, match="smaller"):
        FusionConfig(steady_accel_density=5, maneuver_accel_density=1)
