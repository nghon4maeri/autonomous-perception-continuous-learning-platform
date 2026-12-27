"""Kinds of messages that overtake each other give the same scenes as measurements in the right order."""

from __future__ import annotations

import math

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection
from src.fusion.calibration.camera import Camera
from src.fusion.live import LiveConfig, LiveFusion, VehicleState
from src.fusion.risk.assessment import RiskLevel
from src.fusion.tracker import Detection3D

MAP = CoordinateFrame.MAP
CAMERA = Camera(
    np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]]),
    np.array([[0, 0, 1, 1.0], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]]), 1200, 360,
)
SPEED = 10.0  # of the ego vehicle, along X


def state(t: float, frame: CoordinateFrame = MAP) -> VehicleState:
    pose = np.eye(4)
    pose[0, 3] = SPEED * t
    return VehicleState(t, pose, np.array([SPEED, 0.0]), frame)


def car(x: float, y: float) -> Detection3D:
    return Detection3D("car", 0.9, BoundingBox3D(x, y, 0.8, 4.0, 1.8, 1.6, 0.0, CoordinateFrame.EGO))


def box_of(x: float, y: float) -> Detection:
    (u, v), = CAMERA.project(np.array([[x, y, 0.8]]))[0]
    return Detection(0, "car", 0.9, (u - 20, v - 20, u + 20, v + 20))


def drive(steps: int = 20, car_x: float = 60.0) -> list[tuple[str, float, object]]:
    """A parked car at ``car_x`` in the lane of the ego vehicle: LiDAR and camera at 10 Hz, 50 ms apart, state at 20 Hz."""
    messages = [("state", i / 20, state(i / 20)) for i in range(2 * steps + 1)]
    for i in range(steps):
        t = i / 10
        messages.append(("lidar", t, [car(car_x - SPEED * t, 0.0)]))
        messages.append(("camera", t + 0.05, [box_of(car_x - SPEED * (t + 0.05), 0.0)]))
    return sorted(messages, key=lambda m: (m[1], m[0] != "state"))


def run(messages, **config) -> tuple[LiveFusion, list]:
    live, scenes = LiveFusion(CAMERA, MAP, LiveConfig(**config)), []
    for kind, t, value in messages:
        scenes += live.add_state(value) if kind == "state" else getattr(live, f"add_{kind}")(t, value)
    return live, scenes + live.flush()


def test_a_parked_car_ahead_becomes_dangerous():
    live, scenes = run(drive(steps=45))
    assert not live.dropped
    assert [s.timestamp for s in scenes] == sorted(s.timestamp for s in scenes) and len(scenes) == 90
    last = scenes[-1]
    assert last.coordinate_frame == MAP
    assert last.tracks[0].position == pytest.approx([60, 0], abs=0.3)  # it stands still in the map
    assert np.hypot(*last.tracks[0].velocity) < 0.5
    levels = [s.risks[0].level for s in scenes if s.risks]
    assert levels[-1] == RiskLevel.DANGER and RiskLevel.WARNING in levels
    # 60 m - 45 m driven - half of both cars, at 10 m/s
    assert last.risks[0].ttc_s == pytest.approx((60 - 44.5 - 4.5) / SPEED, abs=0.1)


@pytest.mark.parametrize("lags", [(0.09, 0, 0), (0, 0.09, 0), (0, 0, 0.09), (0.03, 0.09, 0), (0.09, 0.06, 0.02)])
def test_messages_that_overtake_each_other_change_nothing(lags):
    messages = drive()
    late = dict(zip(("state", "lidar", "camera"), lags, strict=True))
    shuffled = sorted(messages, key=lambda m: m[1] + late[m[0]])
    (_, expected), (live, scenes) = run(messages), run(shuffled)
    assert not live.dropped and len(scenes) == len(expected)
    for a, b in zip(scenes, expected, strict=True):
        assert (a.timestamp, a.sensor) == (b.timestamp, b.sensor)
        for x, y in zip(a.tracks, b.tracks, strict=True):
            np.testing.assert_allclose(x.position, y.position)
            np.testing.assert_allclose(x.covariance, y.covariance)


def test_waits_only_as_long_as_needed():
    live = LiveFusion(CAMERA, MAP)
    live.add_state(state(0.0))
    assert not live.add_lidar(0.0, [car(20, 0)])  # a camera picture of the same or an earlier time may still come
    assert not live.add_state(state(0.05))
    assert [s.sensor for s in live.add_camera(0.05, [])] == ["lidar"]  # all three have come to 0.0 ...
    assert not live.add_state(state(0.1))
    assert [s.sensor for s in live.add_lidar(0.1, [])] == ["camera"]  # ... and now to 0.05


def test_a_silent_camera_does_not_stop_the_rest():
    messages = [m for m in drive() if m[0] != "camera"]
    live, scenes = run(messages)
    assert len(scenes) == 20 and not live.dropped


def test_what_comes_too_late_is_dropped_and_counted():
    live, _ = run([m for m in drive() if m[0] != "camera"])
    assert live.add_camera(0.55, [box_of(50, 0)]) == [] and live.dropped == {"late": 1}


def test_without_the_motion_of_the_vehicle_a_scan_is_not_used():
    messages = [m for m in drive() if not (m[0] == "state" and 0.4 < m[1] < 1.0)]
    live, scenes = run(messages)
    assert live.dropped["no_state"] > 0
    assert not [s for s in scenes if 0.4 < s.timestamp < 1.0]
    assert scenes[-1].tracks  # it goes on afterwards


def test_the_pose_between_two_states_is_interpolated():
    live = LiveFusion(CAMERA, MAP)
    turned = np.eye(4)
    turned[:2, :2] = [[0, -1], [1, 0]]  # 90 degrees to the left
    turned[:3, 3] = [2, 4, 0]
    live.add_state(VehicleState(1.0, np.eye(4), np.array([0.0, 0.0]), MAP))
    live.add_state(VehicleState(1.2, turned, np.array([2.0, 0.0]), MAP))
    middle = live._state_at(1.1)
    assert middle.heading == pytest.approx(math.pi / 4)
    np.testing.assert_allclose(middle.pose[:3, 3], [1, 2, 0])
    np.testing.assert_allclose(middle.velocity, [1, 0])


def test_memory_stays_bounded():
    live, _ = run(drive(steps=100, car_x=500))
    assert len(live._states) <= 2 and not live._waiting
    live, _ = run([("state", i / 100, state(i / 100)) for i in range(3000)])  # no sensor at all
    assert len(live._states) == 1000


def positions(scenes) -> list:
    return [(s.timestamp, s.sensor, [t.position.tolist() for t in s.tracks]) for s in scenes]


@pytest.mark.parametrize("kind", ["state", "lidar", "camera"])
@pytest.mark.parametrize("wrong", [1.7e9, -50.0])
def test_one_wrong_clock_does_not_disturb_the_drive(kind, wrong):
    """The vehicle state comes a little later than the sensors, so nothing may be released too early."""
    messages = sorted(drive(), key=lambda m: m[1] + (0.03 if m[0] == "state" else 0))
    _, expected = run(messages)
    bad = (kind, wrong, state(wrong) if kind == "state" else [])
    for at in (0, 5, 20):
        live, scenes = run([*messages[:at], bad, *messages[at:]])
        assert live.dropped["wrong_time"] >= 1
        if kind == "state" and at == 0:  # the clock itself was wrong: three right states are needed to see it
            assert len(scenes) >= len(expected) - 5
            assert scenes[-1].tracks[0].position == pytest.approx([60, 0], abs=0.3)
        else:
            assert positions(scenes) == positions(expected)


def test_a_wrong_clock_before_the_first_vehicle_state_is_forgotten():
    messages = sorted(drive(), key=lambda m: m[1] + (0.06 if m[0] == "lidar" else 0))
    _, expected = run(messages)
    live, scenes = run([("lidar", 1.7e9, []), *messages])
    assert positions(scenes) == positions(expected) and live.dropped == {"wrong_time": 1}


def test_one_wrong_state_that_is_sent_again_is_no_jump():
    messages = drive()
    _, expected = run(messages)
    live, scenes = run([*messages[:20], *[("state", 1.7e9, state(1.7e9))] * 5, *messages[20:]])
    assert positions(scenes) == positions(expected) and live.dropped == {"wrong_time": 5}


def test_a_drive_that_is_played_again_starts_anew():
    live, first = run(drive(steps=40))
    second = []
    for kind, t, value in drive(steps=40):
        second += live.add_state(value) if kind == "state" else getattr(live, f"add_{kind}")(t, value)
    second += live.flush()
    assert len(second) >= len(first) - 5 and second[-1].timestamp == first[-1].timestamp
    names = [{t.track_id for s in scenes for t in s.tracks} for scenes in (first, second)]
    assert names[0] and names[1] and not names[0] & names[1]


def test_a_scan_that_comes_twice_counts_once():
    messages = drive(steps=2)
    once, _ = run(messages)
    twice, scenes = run([m for m in messages for _ in range(3)])
    assert len(scenes) == 4 and twice.dropped["duplicate"] + twice.dropped["late"] == 8
    assert [t.track_id for t in scenes[-1].tracks] == []  # three different scans are needed to believe in an object


def test_waiting_measurements_are_bounded():
    live = LiveFusion(CAMERA, MAP)
    for i in range(1000):  # the vehicle state never comes
        live.add_lidar(i / 10, [])
    assert len(live._waiting) == 200 and live.dropped["no_state"] == 800


def test_a_measurement_that_breaks_the_tracker_costs_only_itself(monkeypatch):
    messages = drive()
    live, seen = LiveFusion(CAMERA, MAP), []
    original = type(live._tracker).add_lidar

    def add_lidar(self, timestamp, objects, pose):
        if timestamp == 0.5:
            raise ValueError("broken")
        return original(self, timestamp, objects, pose)

    monkeypatch.setattr(type(live._tracker), "add_lidar", add_lidar)
    for kind, t, value in messages:
        seen += live.add_state(value) if kind == "state" else getattr(live, f"add_{kind}")(t, value)
    seen += live.flush()
    assert live.dropped == {"failed": 1} and len(seen) == 39
    assert seen[-1].tracks


@pytest.mark.parametrize("stopped", ["lidar", "camera", "state"])
def test_source_that_stops_or_never_starts_is_noticed(stopped):
    live, name = LiveFusion(CAMERA, MAP), {"state": "vehicle"}.get(stopped, stopped)

    def play(first, last, without=None):
        for i in range(first, last):
            for kind, value in (("state", state(i / 10)), ("lidar", []), ("camera", [])):
                if kind != without:
                    live.add_state(value) if kind == "state" else getattr(live, f"add_{kind}")(i / 10, value)

    assert live.silent() == frozenset()
    play(0, 10, without=stopped)
    assert live.silent() == frozenset()  # it may still come
    play(10, 13, without=stopped)
    assert live.silent() == {name}
    play(13, 14)
    assert live.silent() == frozenset()
    play(14, 26, without=stopped)
    assert live.silent() == {name}


@pytest.mark.parametrize("lag", [4, 8])
def test_lidar_whose_results_always_come_too_late_counts_as_silent(lag):
    live = LiveFusion(CAMERA, MAP)
    for i in range(60):
        live.add_state(state(i / 10))
        live.add_camera(i / 10, [])
        if i >= lag:
            live.add_lidar((i - lag) / 10, [])
    assert live.silent() == {"lidar"} and live.dropped["late"] > 40


def test_rejects_wrong_input():
    live = LiveFusion(CAMERA, MAP)
    with pytest.raises(ValueError, match="this drive is in"):
        live.add_state(state(0.0, CoordinateFrame.ODOM))
    with pytest.raises(ValueError, match="finite"):
        live.add_lidar(math.nan, [])
    with pytest.raises(ValueError, match="odom or map"):
        state(0.0, CoordinateFrame.EGO)
    with pytest.raises(ValueError, match="positive"):
        LiveConfig(delay_s=0)
    with pytest.raises(ValueError, match="shorter than max_jump_s"):
        LiveConfig(silent_s=2)


def in_a_circle(t: float, rate: float, start: float = 0.0) -> VehicleState:
    angle, radius = start + rate * t, SPEED / rate
    pose = np.eye(4)
    pose[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    pose[:2, 3] = radius * (math.sin(angle) - math.sin(start)), radius * (math.cos(start) - math.cos(angle))
    return VehicleState(t, pose, SPEED * np.array([math.cos(angle), math.sin(angle)]), MAP)


@pytest.mark.parametrize("rate", [0.4, -0.4])
@pytest.mark.parametrize("start", [0.0, 3.0])  # from 3.0 the heading passes pi, where it jumps
def test_a_car_parked_along_a_bend_is_no_danger(rate, start, monkeypatch):
    """The vehicle drives a circle of 25 m. A car stands 20 m ahead, where only a vehicle without the bend would hit it."""
    def last_level() -> tuple[float, RiskLevel]:
        live, scenes = LiveFusion(CAMERA, MAP), []
        end = in_a_circle(2.0, rate, start)
        parked = end.pose @ [20.0, 0.0, 0.0, 1.0]
        for i in range(41):
            now = in_a_circle(i / 20, rate, start)
            scenes += live.add_state(now)
            if i % 2 == 0:
                x, y = (np.linalg.inv(now.pose) @ parked)[:2]
                yaw = end.heading - now.heading
                box = BoundingBox3D(x, y, 0.8, 4.0, 1.8, 1.6, yaw, CoordinateFrame.EGO)
                scenes += live.add_lidar(now.timestamp, [Detection3D("car", 0.9, box)])
        last = (scenes + live.flush())[-1]
        return last.timestamp, last.risks[0].level

    assert last_level() == (2.0, RiskLevel.NONE)
    monkeypatch.setattr(LiveFusion, "_turn_rate", lambda self, state: 0.0)
    assert last_level() == (2.0, RiskLevel.DANGER)


def test_turn_rate_is_none_at_the_start_and_after_a_gap():
    live = LiveFusion(CAMERA, MAP)
    assert live._turn_rate(in_a_circle(0.0, 0.4)) == 0 and live._turn_rate(in_a_circle(0.1, 0.4)) == 0
    assert live._turn_rate(in_a_circle(0.3, 0.4)) == pytest.approx(0.4)
    assert live._turn_rate(in_a_circle(9.0, 0.4)) == 0
