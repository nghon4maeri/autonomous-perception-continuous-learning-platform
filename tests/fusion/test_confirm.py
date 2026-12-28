"""A person needs both sensors; without a picture the LiDAR score decides alone."""

from __future__ import annotations

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection
from src.fusion.calibration.camera import Camera
from src.fusion.confirm import CameraCheck, confirm, in_picture
from src.fusion.live import LiveConfig, LiveFusion, VehicleState
from src.fusion.tracker import Detection3D

CAMERA = Camera(
    np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]]),
    np.array([[0, 0, 1, 1.0], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]]), 1200, 360,
)
CHECK = CameraCheck()


def lidar(confidence: float, x: float = 15.0, y: float = 2.0, name: str = "pedestrian") -> Detection3D:
    return Detection3D(name, confidence, BoundingBox3D(x, y, 0.9, 0.8, 0.6, 1.8, 0.3, CoordinateFrame.EGO))


def seen(obj: Detection3D, confidence: float = 0.6, name: str = "pedestrian", shift: float = 0.0) -> Detection:
    x0, y0, x1, y1 = in_picture(obj, CAMERA)
    return Detection(1, name, confidence, (x0 + shift, y0, x1 + shift, y1))


def test_weak_person_is_believed_only_when_the_camera_sees_a_person_there():
    weak = lidar(0.25)
    (kept,) = confirm([weak], [seen(weak)], CAMERA, CHECK)
    assert kept.box == weak.box and 0.25 < kept.confidence < 1
    assert confirm([weak], [], CAMERA, CHECK) == []
    assert confirm([weak], [seen(weak, name="cyclist")], CAMERA, CHECK) == []
    assert confirm([weak], [seen(weak, shift=60)], CAMERA, CHECK) == []


def test_strong_person_does_not_need_the_camera_but_a_middling_one_does():
    assert len(confirm([lidar(0.7)], [], CAMERA, CHECK)) == 1
    assert confirm([lidar(0.46)], [], CAMERA, CHECK) == []


@pytest.mark.parametrize("confidence, kept", [(0.44, 0), (0.46, 1)])
def test_only_the_lidar_score_counts_without_a_picture_outside_it_and_for_other_classes(confidence, kept):
    assert len(confirm([lidar(confidence)], None, CAMERA, CHECK)) == kept
    assert len(confirm([lidar(confidence, x=3.0, y=20.0)], [], CAMERA, CHECK)) == kept  # beside the picture
    assert len(confirm([lidar(confidence, x=-10.0)], [], CAMERA, CHECK)) == kept  # behind the vehicle
    car = lidar(confidence, name="car")
    assert confirm([car], [seen(car, name="car")], CAMERA, CHECK) == [car] * kept


def test_the_rectangle_in_the_picture_follows_the_turn_of_the_box_and_ends_at_the_border():
    long = BoundingBox3D(20.0, 0.0, 0.8, 4.0, 1.0, 1.6, 0.0, CoordinateFrame.EGO)
    across = BoundingBox3D(20.0, 0.0, 0.8, 4.0, 1.0, 1.6, np.pi / 2, CoordinateFrame.EGO)
    ahead, side = (in_picture(Detection3D("car", 0.9, b), CAMERA) for b in (long, across))
    assert side[2] - side[0] > 2 * (ahead[2] - ahead[0])
    assert in_picture(lidar(0.9, x=5.0, y=3.3), CAMERA)[0] == 0


@pytest.mark.parametrize("wrong", [{"min_both": 0}, {"min_lidar": 1.0}, {"bias": float("nan")}, {"classes": frozenset({"Pedestrian"})}])
def test_bad_settings_are_refused(wrong):
    with pytest.raises(ValueError):
        CameraCheck(**wrong)


def drive(check: CameraCheck | None, pictures: bool = True, camera_lag: float = 0.0, late: int = 0) -> list[int]:
    """Tracks after each scan. A standing person that the 3D detector is unsure about, and that the camera sees."""
    live, scenes = LiveFusion(CAMERA, CoordinateFrame.MAP, LiveConfig(check=check)), []
    person = lidar(0.25)
    for i in range(8):
        t = i / 10
        scenes += live.add_lidar(t, [person])
        if pictures and i >= late:  # its message comes ``late`` scans after the scan
            scenes += live.add_camera(t - late / 10 + camera_lag, [seen(person)])
        scenes += live.add_state(VehicleState(t, np.eye(4), np.zeros(2), CoordinateFrame.MAP))
    scenes += live.flush()
    assert (live.unchecked > 0) == (check is not None and (not pictures or late > 1))
    return [len(s.tracks) for s in scenes if s.sensor == "lidar"]


def test_live_fusion_uses_the_picture_of_the_same_moment():
    assert drive(CHECK)[-1] == 1
    assert drive(CHECK, camera_lag=0.05)[-1] == 1  # the picture before the scan is as near as the one after it
    assert drive(None)[-1] == 1  # without the check everything is believed


def test_live_fusion_without_a_camera_falls_back_to_the_lidar_score():
    assert drive(CHECK, pictures=False)[-1] == 0
    assert drive(CHECK, late=3)[-1] == 0  # the pictures come after the longest wait


def test_an_old_picture_is_not_used():
    live = LiveFusion(CAMERA, CoordinateFrame.MAP, LiveConfig(check=CHECK))
    live._picture = (1.0, [])
    assert live._picture_at(1.05) == [] and live._picture_at(1.2) is None


def test_a_drive_that_starts_again_forgets_the_last_picture():
    live = LiveFusion(CAMERA, CoordinateFrame.MAP, LiveConfig(check=CHECK))
    still = lambda t: VehicleState(t, np.eye(4), np.zeros(2), CoordinateFrame.MAP)  # noqa: E731
    live.add_state(still(100.0))
    live.add_camera(100.0, [])
    live.add_state(still(100.1))
    live.flush()
    assert live._picture is not None
    for i in range(3):
        live.add_state(still(i / 10))
    assert live._picture is None
