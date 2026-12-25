import math

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection
from src.fusion.tracker import Detection3D, FusionConfig, FusionTracker
from tests.fusion.test_camera import make_camera

CAMERA = make_camera(1.5, 0.0, 1.5)


def lidar(x, y, name="Car", frame=CoordinateFrame.EGO):
    return Detection3D(name, 0.9, BoundingBox3D(x, y, 0.8, 4.0, 1.8, 1.6, 0.0, frame))


def box(x, y, name="Car", shift=0.0):
    (u, v), = CAMERA.project([[x, y, 0.8]])[0]
    return Detection(2, name, 0.9, (u - 30 + shift, v - 20, u + 30 + shift, v + 20))


def pose(x=0.0, y=0.0, yaw=0.0):
    m = np.eye(4)
    m[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    m[:2, 3] = x, y
    return m


def to_ego(point, ego):
    return (np.linalg.inv(ego) @ [*point, 0.0, 1.0])[:2]


def test_parked_car_stands_still_while_we_drive_a_curve():
    tracker = FusionTracker()
    for i in range(30):
        ego = pose(0.8 * i, 0.1 * i, 0.01 * i)
        x, y = to_ego((40, 5), ego)
        tracker.add_lidar(0.1 * i, [lidar(x, y)], ego)
        tracks = tracker.add_camera(0.1 * i + 0.03, [box(x, y)], CAMERA, ego)
    (track,) = tracks
    assert np.allclose(track.position, [40, 5], atol=0.05) and np.allclose(track.velocity, 0, atol=0.1)
    assert track.coordinate_frame == CoordinateFrame.ODOM and track.track_id == "1"


def test_crossing_cars_keep_their_identity():
    tracker = FusionTracker()
    for i in range(40):
        t = 0.1 * i
        found = [lidar(20, -8 + 4 * t), lidar(23, 8 - 4 * t)]
        tracks = tracker.add_lidar(t, found[:: 1 if i % 2 else -1], pose())
    # the first frame came in reverse order, so "1" is the car that started on the left
    assert {t.track_id: round(float(t.velocity[1])) for t in tracks} == {"1": -4, "2": 4}


def test_camera_makes_the_position_better_than_lidar_alone():
    rng, errors = np.random.default_rng(3), {True: [], False: []}
    for _ in range(40):
        noise = rng.normal(0, 0.2, (30, 2))
        pixels = rng.normal(0, 5.0, 30)
        for with_camera in errors:
            tracker = FusionTracker()
            for i in range(30):
                x, y = 25 + 0.5 * i, 3.0
                tracks = tracker.add_lidar(0.1 * i, [lidar(x + noise[i, 0], y + noise[i, 1])], pose())
                if with_camera:
                    tracks = tracker.add_camera(0.1 * i, [box(x, y, shift=pixels[i])], CAMERA, pose())
            errors[with_camera].append(tracks[0].position[1] - 3.0)
    assert np.std(errors[True]) < 0.95 * np.std(errors[False])


def test_object_is_reported_after_three_hits_and_never_started_by_the_camera():
    tracker = FusionTracker()
    assert tracker.add_camera(0.0, [box(20, 0)], CAMERA, pose()) == []
    counts = [len(tracker.add_lidar(0.1 * i, [lidar(20, 0)], pose())) for i in range(1, 4)]
    assert counts == [0, 0, 1]


def _seen_three_times(**config):
    tracker = FusionTracker(FusionConfig(**config))
    for i in range(3):
        tracker.add_lidar(0.1 * i, [lidar(20, 0)], pose())
    return tracker


def test_lost_object_is_dropped_and_gets_a_new_name():
    tracker = _seen_three_times()
    assert len(tracker.add_lidar(0.6, [], pose())) == 1
    assert tracker.add_lidar(0.8, [], pose()) == []
    for i in range(3):
        tracks = tracker.add_lidar(0.9 + 0.1 * i, [lidar(20, 0)], pose())
    assert [t.track_id for t in tracks] == ["2"]


def test_camera_alone_keeps_an_object_only_while_the_distance_is_known_well_enough():
    tracker, alive = _seen_three_times(), 0
    while tracker.add_camera(0.3 + 0.1 * alive, [box(20, 0)], CAMERA, pose()):
        alive += 1
    assert 5 < alive < 40


@pytest.mark.parametrize("rate", [2.5, 10])
def test_slow_lidar_also_finds_objects(rate):
    tracker = FusionTracker()
    for i in range(6):
        tracks = tracker.add_lidar(i / rate, [lidar(20 + 5 * i / rate, 3)], pose())
    assert [t.track_id for t in tracks] == ["1"]
    assert tracks[0].velocity[0] == pytest.approx(5, abs=0.3)


def test_camera_does_not_keep_an_object_that_the_lidar_saw_only_once():
    tracker = FusionTracker()
    tracker.add_lidar(0.0, [lidar(20, 0)], pose())
    for i in range(1, 8):
        tracker.add_lidar(0.1 * i, [], pose())
        tracker.add_camera(0.1 * i, [box(20, 0)], CAMERA, pose())
    for i in range(8, 10):  # something else, 25 m further away in the same direction
        assert tracker.add_lidar(0.1 * i, [lidar(45, 0)], pose()) == []
    (track,) = tracker.add_lidar(1.0, [lidar(45, 0)], pose())
    assert track.track_id == "2"


def test_other_class_or_far_away_is_another_object():
    tracker = _seen_three_times()
    before = tracker.tracks()[0].last_update_timestamp
    tracker.add_camera(0.21, [box(20, 0, "Pedestrian"), box(20, 6)], CAMERA, pose())
    assert tracker.tracks()[0].last_update_timestamp == before
    tracker.add_lidar(0.22, [lidar(20, 0, "Cyclist"), lidar(30, 0)], pose())
    assert len(tracker._tracks) == 3


def _sideways_std(tracker, i=0):
    return tracker.tracks()[i].covariance[1, 1] ** 0.5


def test_camera_is_not_used_when_two_objects_are_in_the_same_direction():
    tracker = FusionTracker()
    for i in range(3):
        tracker.add_lidar(0.1 * i, [lidar(20, 0), lidar(26, 0)], pose())
    before = _sideways_std(tracker)
    tracker.add_camera(0.2, [box(20, 0)], CAMERA, pose())
    assert _sideways_std(tracker) == before


def test_new_object_in_the_same_direction_makes_the_box_unclear_too():
    tracker = _seen_three_times()
    tracker.add_lidar(0.3, [lidar(20, 0), lidar(26, 0)], pose())
    before = _sideways_std(tracker)
    tracker.add_camera(0.3, [box(20, 0)], CAMERA, pose())
    assert _sideways_std(tracker) == before


def test_box_cut_off_at_the_side_of_the_picture_is_not_used():
    tracker = _seen_three_times()
    before = _sideways_std(tracker)
    for x0, x1 in ((0, 1190), (10, 1199)):
        tracker.add_camera(0.2, [Detection(2, "Car", 0.9, (x0, 160, x1, 200))], CAMERA, pose())
    assert _sideways_std(tracker) == before
    tracker.add_camera(0.2, [box(20, 0)], CAMERA, pose())
    assert _sideways_std(tracker) < before


def test_wide_box_counts_less():
    stds = []
    for half in (30, 300):
        tracker = _seen_three_times()
        tracker.add_camera(0.2, [Detection(2, "Car", 0.9, (600 - half, 160, 600 + half, 200))], CAMERA, pose())
        stds.append(_sideways_std(tracker))
    assert stds[0] < stds[1]


def test_object_next_to_the_camera_is_left_to_the_lidar():
    tracker = FusionTracker()
    for i in range(3):
        tracker.add_lidar(0.1 * i, [lidar(1.6, 0.2)], pose())
    assert len(tracker.add_camera(0.25, [Detection(2, "Car", 0.9, (10, 0, 900, 300))], CAMERA, pose())) == 1


def test_wrong_frame_old_measurement_and_bad_settings_are_refused():
    for frame in (CoordinateFrame.CAMERA, CoordinateFrame.CARLA_WORLD, CoordinateFrame.LIDAR):
        with pytest.raises(ValueError, match="ego frame"):
            lidar(1, 1, frame=frame)
    with pytest.raises(ValueError, match="not finite"):
        lidar(float("nan"), 1)
    tracker = _seen_three_times()
    with pytest.raises(ValueError, match="older"):
        tracker.add_lidar(0.1, [], pose())
    with pytest.raises(ValueError, match="ego_pose"):
        tracker.add_lidar(0.3, [], np.zeros((4, 4)))
    with pytest.raises(ValueError, match="max_age_s"):
        FusionConfig(max_age_s=0)
