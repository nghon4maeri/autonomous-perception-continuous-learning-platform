"""Heading and size of an object (src/fusion/ekf/shape.py) alone and in the tracker."""

import math

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, FusedTrack
from src.fusion.ekf.filter import wrap
from src.fusion.ekf.shape import ShapeFilter
from src.fusion.tracker import Detection3D, FusionTracker

SIZE = (4.2, 1.8, 1.5)


def _filter(heading, size=SIZE):
    return ShapeFilter(heading, size, heading_std=0.1, size_std=0.2, turn_rate_std=0.5, turn_density=0.2)


@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_noise_and_reversed_boxes_are_filtered(rate):
    """A car, also in a bend across the jump from pi to -pi; one box in ten has front and back mixed up."""
    rng, errors, sizes = np.random.default_rng(0), [], []
    for _ in range(20):
        f = None
        for i in range(60):
            truth = 3.0 + rate * i * 0.1
            z = wrap(truth + rng.normal(0, 0.1) + math.pi * (rng.random() < 0.1 and i > 0))
            size = SIZE + rng.normal(0, 0.2, 3)
            if f is None:
                f = _filter(z, size)
                continue
            f.predict(0.1)
            f.update(z, size)
            if i > 10:
                errors.append(wrap(f.heading - truth))
        sizes.append(f.size - SIZE)
    assert np.abs(errors).max() < 0.3 and np.std(errors) < 0.07
    assert np.std(sizes) < 0.05


def test_wrong_front_of_the_first_box_is_corrected():
    f = _filter(math.pi)
    for _ in range(3):
        f.predict(0.1)
        f.update(0.0, SIZE)
    assert wrap(f.heading) == pytest.approx(0, abs=1e-6)


def test_one_box_with_a_wrong_axis_does_not_turn_a_parked_car():
    f = _filter(0.0)
    for i in range(20):
        f.predict(0.1)
        f.update(0.0 if i < 19 else math.radians(89), SIZE)
    f.predict(0.5)  # hidden for a while
    assert f.heading == pytest.approx(0, abs=1e-6)


def test_new_axis_is_taken_over_when_the_boxes_agree_on_it():
    f = _filter(0.0)
    for i in range(20):
        f.predict(0.1)
        f.update(0.0 if i < 10 else 1.2, SIZE)
    assert f.heading == pytest.approx(1.2, abs=0.05)


def test_no_heading_while_the_boxes_disagree():
    rng, f, known = np.random.default_rng(0), _filter(0.0), []
    for _ in range(300):
        f.predict(0.1)
        f.update(rng.uniform(-math.pi, math.pi), SIZE)
        known.append(f.heading is not None)
        assert abs(f._x[1]) <= 1.0
    assert np.mean(known[20:]) < 0.05
    for _ in range(30):
        f.predict(0.1)
        f.update(0.5, SIZE)
    assert f.heading == pytest.approx(0.5, abs=0.05)


def test_uncertainty_grows_without_measurements():
    f = _filter(0.0)
    before = f.heading_std
    f.predict(0.5)
    assert f.heading_std > before


def _box(yaw, size=SIZE):
    return BoundingBox3D(20, 0, 0, *size, yaw, CoordinateFrame.EGO)


def test_track_heading_is_in_the_fixed_frame():
    """The ego vehicle has turned by 90 degrees, so an object along its axis points along Y."""
    pose = np.eye(4)
    pose[:2, :2] = [[0, -1], [1, 0]]
    tracker = FusionTracker()
    for i in range(4):
        tracks = tracker.add_lidar(i * 0.1, [Detection3D("Car", 1.0, _box(0.1))], pose)
    assert tracks[0].heading == pytest.approx(math.pi / 2 + 0.1)
    assert tracks[0].size == pytest.approx(SIZE)


@pytest.mark.parametrize("box", [_box(math.nan), _box(0, (0, 1, 1)), _box(0, (1, math.inf, 1)), _box(0, (1, 1, -1))])
def test_unusable_box_is_refused(box):
    with pytest.raises(ValueError):
        Detection3D("Car", 1.0, box)


@pytest.mark.parametrize("bad", [{"heading": math.nan}, {"size": (1, 2)}, {"size": (1, 0, 1)}])
def test_track_refuses_unusable_values(bad):
    with pytest.raises(ValueError):
        FusedTrack("1", "Car", np.zeros(2), np.zeros(2), np.eye(4), 0.0, **bad)
