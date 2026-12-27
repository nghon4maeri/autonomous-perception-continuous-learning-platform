import math

import numpy as np
import pytest

from src.common.types import CoordinateFrame, FusedTrack
from src.fusion.risk.assessment import EgoState, RiskConfig, RiskLevel, assess_risk
from src.fusion.tracker import FusionTracker
from tests.fusion.test_fusion_tracker import lidar, pose

CONFIG = RiskConfig()


def track(position, velocity=(0, 0), name="Car", std=0.05, frame=CoordinateFrame.ODOM, heading=None, size=None):
    return FusedTrack("1", name, position, velocity, np.eye(4) * std**2, 0.0, frame, heading, size)


def ego(velocity=(0, 0), heading=0.0, position=(0, 0)):
    return EgoState(position, heading, velocity)


def one(obj, vehicle=None):
    (risk,) = assess_risk([obj], vehicle or ego())
    return risk


def gaps_over_time(times, position, velocity, vehicle, radius):
    """Independent check: move both in the fixed frame and measure the space between the outlines at every step."""
    offset = position[..., None, :] + velocity[..., None, :] * times[:, None] - (
        vehicle.position + vehicle.velocity * times[:, None]
    )
    ahead = np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)])
    left = np.array([-ahead[1], ahead[0]])
    x, y = offset @ ahead, offset @ left
    dx = np.maximum(np.maximum(x - CONFIG.ego_front_m, -CONFIG.ego_rear_m - x), 0)
    dy = np.maximum(np.abs(y) - CONFIG.ego_width_m / 2, 0)
    return np.hypot(dx, dy) - radius


def test_standing_still():
    risk = one(track((10, 0)))
    assert risk.ttc_s is None and risk.time_to_closest_s == 0 and risk.level == RiskLevel.NONE
    assert risk.closest_gap_m == pytest.approx(10 - 2.5 - 1.5) and risk.probability == 0


def test_same_velocity_and_nearly_the_same_velocity():
    for difference in (0.0, 1e-12, 0.05):
        risk = one(track((8, 0), (15 - difference, 0)), ego((15, 0)))
        assert risk.ttc_s is None and risk.time_to_closest_s == 0 and risk.level == RiskLevel.NONE
        assert risk.closest_gap_m == pytest.approx(8 - 2.5 - 1.5)


@pytest.mark.parametrize(
    ("position", "gap"),
    [((-4.5, 0), 0.5), ((0, -3.0), 0.5), ((0, 3.0), 0.5), ((-20, -19), math.hypot(17.5, 18) - 1.5), ((5, 3), 1.7016)],
)
def test_no_relative_motion_on_every_side(position, gap):
    for speed in (0, 10):
        risk = one(track(position, (speed, 0)), ego((speed, 0)))
        assert risk.ttc_s is None and risk.time_to_closest_s == 0
        assert risk.closest_gap_m == pytest.approx(gap, abs=1e-3)
    for touching in ((2.6, 0), (0, -1.5), (3.4, 1.9)):  # front, side, round corner
        assert one(track(touching)).ttc_s == 0


def test_motion_along_one_axis_only():
    assert one(track((0, -12.5), (0, 5))).ttc_s == pytest.approx(2.0)
    assert one(track((-8.0, -2.4), (2, 0))).ttc_s == pytest.approx((8 - 2.5 - math.sqrt(1.5**2 - 1.4**2)) / 2)
    assert one(track((-8.0, -2.6), (2, 0))).ttc_s is None


def test_moving_apart():
    risk = one(track((10, 0), (5, 0)))
    assert risk.ttc_s is None and risk.time_to_closest_s == 0 and risk.level == RiskLevel.NONE


def test_overlapping_already():
    for velocity in ((0, 0), (30, 0)):  # also when it is about to leave
        risk = one(track((3, 0), velocity))
        assert risk.ttc_s == 0 and risk.closest_gap_m == 0 and risk.level == RiskLevel.DANGER


def test_head_on_and_from_behind():
    ahead = one(track((24.0, 0)), ego((10, 0)))
    behind = one(track((-24.0, 0), (20, 0)), ego((10, 0)))
    for risk in (ahead, behind):
        assert risk.ttc_s == pytest.approx(2.0) and risk.time_to_closest_s == pytest.approx(2.0)
        assert risk.level == RiskLevel.DANGER
    assert one(track((-24.0, 0), (5, 0)), ego((10, 0))).level == RiskLevel.NONE  # behind and left behind


def test_crossing_paths():
    hit = one(track((30, -30), (0, 10), "Cyclist"), ego((10, 0)))
    assert 2 < hit.ttc_s < 3 and hit.level == RiskLevel.WARNING
    late = one(track((30, -60), (0, 10), "Cyclist"), ego((10, 0)))
    assert late.ttc_s is None and late.level == RiskLevel.NONE and late.closest_gap_m > 5


def test_the_next_lane_is_not_a_collision():
    risk = one(track((30, 3.5)), ego((10, 0)))
    assert risk.ttc_s is None and risk.closest_gap_m == pytest.approx(3.5 - 1.0 - 1.5)
    assert risk.level == RiskLevel.NONE


def test_uncertainty_raises_the_level_of_a_near_miss():
    sure = one(track((20, 2.6), std=0.01), ego((10, 0)))
    unsure = one(track((20, 2.6), std=0.6), ego((10, 0)))
    assert sure.ttc_s is None and sure.probability == 0 and sure.level == RiskLevel.NONE
    assert unsure.ttc_s is None and 0.4 <= unsure.probability < 0.9 and unsure.level == RiskLevel.WARNING


def test_tracked_car_alongside_in_the_next_lane_does_not_warn():
    tracker = FusionTracker()
    for i in range(10):
        tracks = tracker.add_lidar(0.1 * i, [lidar(0, 3.5)], pose(1.0 * i))  # as fast as we are
    (risk,) = assess_risk(tracks, ego((10, 0), position=(9, 0)))
    assert risk.level == RiskLevel.NONE and risk.probability > 0  # not certain, but not likely enough


def test_distances_and_times_match_a_simulation_in_small_steps():
    rng, step, horizon = np.random.default_rng(7), 0.002, 12.0
    times = np.arange(0, horizon, step)
    touching = missing = 0
    for _ in range(600):
        vehicle = ego(rng.uniform(-10, 10, 2), rng.uniform(-math.pi, math.pi), rng.uniform(-50, 50, 2))
        name = str(rng.choice(["Car", "Pedestrian", "Truck"]))
        position = vehicle.position + rng.uniform(-30, 30, 2)
        aimed = vehicle.velocity + (vehicle.position - position) / rng.uniform(1, 8) + rng.normal(0, 1.5, 2)
        velocity = aimed if rng.random() < 0.6 else rng.uniform(-10, 10, 2)
        risk = one(track(position, velocity, name), vehicle)
        speed = np.linalg.norm(velocity - vehicle.velocity)
        gaps = gaps_over_time(times, position, velocity, vehicle, CONFIG.radius_m[name.lower()])
        if risk.time_to_closest_s < horizon:
            assert max(gaps.min(), 0) == pytest.approx(risk.closest_gap_m, abs=speed * step + 1e-9)
            at = gaps_over_time(np.array([risk.time_to_closest_s]), position, velocity, vehicle, CONFIG.radius_m[name.lower()])
            assert max(at[0], 0) == pytest.approx(risk.closest_gap_m, abs=1e-6)
        else:
            assert gaps.min() >= risk.closest_gap_m - 1e-9
        if (gaps <= 0).any():
            touching += 1
            assert risk.ttc_s == pytest.approx(times[np.argmax(gaps <= 0)], abs=step)
        elif gaps.min() > speed * step:  # a graze can fall between two steps
            missing += 1
            assert risk.ttc_s is None or risk.ttc_s >= horizon - step
    assert touching > 100 and missing > 100  # both kinds of case were really tried


CAR = (4.4, 1.8, 1.5)


def box_gaps(times, position, velocity, heading, size, vehicle):
    """Independent check: points along both outlines in the fixed frame, and how far they are from the other rectangle."""
    def outline(front, rear, half_width):
        x, y = np.linspace(-rear, front, 90), np.linspace(-half_width, half_width, 40)
        sides = [np.stack(np.broadcast_arrays(x, s * half_width), axis=1) for s in (-1, 1)]
        return np.concatenate(sides + [np.stack(np.broadcast_arrays(e, y), axis=1) for e in (-rear, front)])

    def place(points, center, angle):
        c, s = math.cos(angle), math.sin(angle)
        return points @ np.array([[c, s], [-s, c]]) + center

    def outside(points, center, angle, front, rear, half_width):
        c, s = math.cos(angle), math.sin(angle)
        q = (points - center) @ np.array([[c, -s], [s, c]])
        dx, dy = np.maximum(np.maximum(q[:, 0] - front, -rear - q[:, 0]), 0), np.maximum(np.abs(q[:, 1]) - half_width, 0)
        return np.hypot(dx, dy).min()

    me = CONFIG.ego_front_m, CONFIG.ego_rear_m, CONFIG.ego_width_m / 2
    it = size[0] / 2, size[0] / 2, size[1] / 2
    out = []
    for t in times:
        a, b = vehicle.position + vehicle.velocity * t, position + velocity * t
        out.append(min(outside(place(outline(*it), b, heading), a, vehicle.heading, *me),
                       outside(place(outline(*me), a, vehicle.heading), b, heading, *it)))
    return np.array(out)


def test_known_shape_replaces_the_circle():
    ahead = one(track((20, 0), heading=0.0, size=CAR), ego((10, 0)))
    assert ahead.ttc_s == pytest.approx((20 - 2.5 - 2.2) / 10)
    across = one(track((20, 0), heading=math.pi / 2, size=CAR), ego((10, 0)))
    assert across.ttc_s == pytest.approx((20 - 2.5 - 0.9) / 10)
    beside = one(track((0, 3.5), heading=math.pi, size=CAR))
    assert beside.closest_gap_m == pytest.approx(3.5 - 1.0 - 0.9) and beside.ttc_s is None
    only_one = [track((20, 0), heading=0.0), track((20, 0), size=CAR)]  # half of the shape is no shape
    assert all(one(t, ego((10, 0))).ttc_s == pytest.approx((20 - 2.5 - 1.5) / 10) for t in only_one)


def test_long_truck_across_the_road_is_hit_where_a_circle_is_missed():
    truck = {"name": "Truck", "heading": math.pi / 2, "size": (16.0, 2.5, 3.5)}
    assert one(track((30, 6), **truck), ego((10, 0))).ttc_s == pytest.approx((30 - 2.5 - 1.25) / 10)
    assert one(track((30, 6), name="Truck"), ego((10, 0))).ttc_s is None


def test_turned_rectangles_match_a_simulation_in_small_steps():
    rng, horizon = np.random.default_rng(3), 6.0
    times = np.linspace(0, horizon, 241)
    touching = missing = 0
    for _ in range(120):
        vehicle = ego(rng.uniform(-10, 10, 2), rng.uniform(-math.pi, math.pi), rng.uniform(-50, 50, 2))
        position, heading = vehicle.position + rng.uniform(-25, 25, 2), rng.uniform(-math.pi, math.pi)
        velocity = vehicle.velocity + (vehicle.position - position) / rng.uniform(1, 5) + rng.normal(0, 1.5, 2)
        size = (rng.uniform(1.5, 14), rng.uniform(0.6, 2.6), 1.5)
        risk = one(track(position, velocity, heading=heading, size=size), vehicle)
        gaps = box_gaps(times, position, velocity, heading, size, vehicle)
        allowed = np.linalg.norm(velocity - vehicle.velocity) * (times[1] - times[0]) + 0.1  # one step, and the points on the outline
        if risk.time_to_closest_s < horizon:
            assert gaps.min() == pytest.approx(risk.closest_gap_m, abs=allowed)
            at = box_gaps([risk.time_to_closest_s], position, velocity, heading, size, vehicle)[0]
            assert at == pytest.approx(risk.closest_gap_m, abs=0.1)
        if risk.ttc_s is not None and risk.ttc_s < horizon:
            touching += 1
            before = times[times < risk.ttc_s - 1e-6]
            assert not len(before) or box_gaps(before, position, velocity, heading, size, vehicle).min() > 0
        elif gaps.min() > allowed:
            missing += 1
    assert touching > 30 and missing > 15


def test_shape_and_result_turn_with_the_fixed_frame():
    angle = 1.3
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    a = one(track((20, 4), (-4, -1), heading=2.0, size=CAR), ego((8, 0), 0.2))
    b = one(track(turn @ [20, 4], turn @ [-4, -1], heading=2.0 + angle, size=CAR), ego(turn @ [8, 0], 0.2 + angle))
    assert (b.ttc_s, b.closest_gap_m, b.time_to_closest_s) == pytest.approx((a.ttc_s, a.closest_gap_m, a.time_to_closest_s))


def test_probability_matches_a_separate_sampling():
    rng = np.random.default_rng(11)
    times = np.arange(0, CONFIG.warning_ttc_s, 0.01)
    seen = []
    for _ in range(20):
        a = rng.normal(0, 0.5, (4, 4))
        covariance = a @ a.T + np.eye(4) * 0.05
        vehicle = ego((8, 1), rng.uniform(-0.3, 0.3))
        position = np.array([rng.uniform(10, 25), rng.uniform(-8, 8)])
        velocity = rng.uniform(-3, 3, 2)
        risk = one(FusedTrack("1", "Car", position, velocity, covariance, 0.0), vehicle)
        states = rng.multivariate_normal([*position, *velocity], covariance, 3000)
        gaps = gaps_over_time(times, states[:, :2], states[:, 2:], vehicle, CONFIG.radius_m["car"])
        expected = float(np.mean((gaps <= 0).any(axis=1)))
        assert risk.probability == pytest.approx(expected, abs=0.05)
        seen.append(expected)
    assert any(0.1 < p < 0.9 for p in seen)


def test_the_result_does_not_depend_on_where_the_fixed_frame_is():
    obj, vehicle = track((20, 4), (-3, -1), std=1.0), ego((8, 0), 0.2)
    angle, shift = 2.1, np.array([300.0, -40.0])
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    moved = one(
        FusedTrack("1", "Car", turn @ obj.position + shift, turn @ obj.velocity, obj.covariance, 0.0),
        ego(turn @ vehicle.velocity, vehicle.heading + angle, shift),
    )
    first = one(obj, vehicle)
    assert moved.ttc_s == pytest.approx(first.ttc_s) and moved.level == first.level
    assert moved.probability == pytest.approx(first.probability, abs=0.04)  # other random states


def test_output_of_the_tracker():
    tracker = FusionTracker()
    for i in range(10):
        tracks = tracker.add_lidar(0.1 * i, [lidar(30 - i, 0)], pose())  # comes closer at 10 m/s
    (risk,) = assess_risk(tracks, ego())
    assert risk.track_id == "1" and risk.level == RiskLevel.DANGER
    assert risk.ttc_s == pytest.approx((21 - 2.5 - 1.5) / 10, abs=0.1)
    assert assess_risk([], ego()) == []


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="map"):
        assess_risk([track((10, 0), frame=CoordinateFrame.MAP)], ego())
    for frame in (CoordinateFrame.EGO, CoordinateFrame.CARLA_WORLD):
        with pytest.raises(ValueError, match="odom or map"):
            EgoState((0, 0), 0.0, (0, 0), frame)
    for bad in (((math.nan, 0), 0.0, (0, 0)), ((0, 0), math.inf, (0, 0)), ((0, 0), 0.0, (0, math.inf))):
        with pytest.raises(ValueError, match="finite"):
            EgoState(*bad)
    for position, velocity in (((math.nan, 0), (0, 0)), ((10, 0), (math.inf, 0))):
        with pytest.raises(ValueError, match="not finite"):
            assess_risk([track(position, velocity)], ego())
    assert RiskConfig(radius_m={"truck": 4.0}).radius_m["car"] == 1.5  # the other classes keep their size
    for bad in ({"radius_m": {"Car": 2.0}}, {"danger_ttc_s": 9.0}, {"warning_probability": 1.5}, {"radius_m": {"car": 0.0}}, {"samples": 0}):
        with pytest.raises(ValueError):
            RiskConfig(**bad)


def drive_a_bend(vehicle, turn_rate, times):
    """Independent check: place and heading of the ego vehicle in small steps, its turn fading away."""
    dt = np.diff(times, prepend=times[0])
    angle = np.cumsum(turn_rate * np.exp(-times / CONFIG.turn_fade_s) * dt)
    vx, vy = vehicle.velocity
    speed = np.stack([np.cos(angle) * vx - np.sin(angle) * vy, np.sin(angle) * vx + np.cos(angle) * vy], axis=1)
    return vehicle.position + np.cumsum(speed * dt[:, None], axis=0), vehicle.heading + angle


def test_a_bend_matches_a_simulation_in_small_steps():
    rng = np.random.default_rng(3)
    times = np.arange(0, CONFIG.warning_ttc_s, 0.002)
    touched = 0
    for _ in range(150):
        heading, speed, rate = rng.uniform(-3, 3), rng.uniform(3, 12), rng.uniform(0.05, 0.6) * rng.choice([-1, 1])
        vehicle = EgoState(rng.uniform(-50, 50, 2), heading, speed * np.array([math.cos(heading), math.sin(heading)]),
                           turn_rate=rate)
        places, headings = drive_a_bend(vehicle, rate, times)
        velocity = rng.uniform(-3, 3, 2)
        meet = rng.integers(len(times))  # somewhere near the way of the vehicle, so that some of them touch
        start = places[meet] + rng.uniform(-6, 6, 2) - velocity * times[meet]
        offset = start + velocity * times[:, None] - places
        x = offset[:, 0] * np.cos(headings) + offset[:, 1] * np.sin(headings)
        y = offset[:, 1] * np.cos(headings) - offset[:, 0] * np.sin(headings)
        dx = np.maximum(np.maximum(x - CONFIG.ego_front_m, -CONFIG.ego_rear_m - x), 0)
        gaps = np.hypot(dx, np.maximum(np.abs(y) - CONFIG.ego_width_m / 2, 0)) - CONFIG.radius_m["car"]
        risk = one(track(start, velocity), vehicle)
        if gaps.min() < -0.1:
            touched += 1
            assert risk.closest_gap_m == 0 and risk.ttc_s == pytest.approx(times[np.argmax(gaps <= 0)], abs=0.15)
        elif gaps.min() > 0.1:
            assert risk.ttc_s is None or risk.ttc_s > CONFIG.warning_ttc_s - 0.1
            assert risk.closest_gap_m < gaps.min() + 0.1  # it may come closer later
    assert 30 < touched < 120


def test_car_parked_along_a_bend_is_no_danger_and_one_in_the_way_is():
    straight, bend = (EgoState((0, 0), 0.0, (8, 0), turn_rate=rate) for rate in (0.0, 0.5))
    parked = track((12, -1.5))
    assert one(parked, straight).level == RiskLevel.DANGER and one(parked, bend).level == RiskLevel.NONE
    places, _ = drive_a_bend(bend, 0.5, np.arange(0, 2, 0.01))
    in_the_way = track(places[-1])
    assert one(in_the_way, bend).level == RiskLevel.DANGER and one(in_the_way, straight).ttc_s is None


def test_a_tiny_turn_gives_the_same_as_none_and_both_directions_are_mirror_images():
    near = RiskConfig(min_turn_rate=1e-9)
    obj = track((25, 0.5), (2, 0), heading=0.1, size=(4.2, 1.8, 1.5))
    vehicle = ego((10, 0))
    (a,), (b,) = (assess_risk([obj], EgoState((0, 0), 0.0, (10, 0), turn_rate=rate), near) for rate in (0.0, 1e-8))
    assert a.level == b.level and a.ttc_s == pytest.approx(b.ttc_s, abs=1e-5) and a.probability == b.probability
    assert one(obj, vehicle).ttc_s == a.ttc_s
    left = one(track((15, 6)), EgoState((0, 0), 0.0, (8, 0), turn_rate=0.4))
    right = one(track((15, -6)), EgoState((0, 0), 0.0, (8, 0), turn_rate=-0.4))
    assert left.ttc_s == pytest.approx(right.ttc_s) and left.closest_gap_m == pytest.approx(right.closest_gap_m)


def test_turn_rate_must_be_finite():
    with pytest.raises(ValueError, match="turn rate"):
        EgoState((0, 0), 0.0, (0, 0), turn_rate=math.nan)


def test_a_standing_vehicle_does_not_turn():
    """Its measured turn rate is noise."""
    creeping = track((3.2 + 0.4, 0), (-0.08, 0), "Pedestrian")
    noisy = EgoState((0, 0), 0.0, (0, 0), turn_rate=0.03)
    assert one(creeping, noisy).ttc_s is None and one(creeping, noisy).closest_gap_m == one(creeping).closest_gap_m


def test_turned_rectangles_in_a_bend_match_a_simulation_in_small_steps():
    rng = np.random.default_rng(5)
    times = np.arange(0, CONFIG.warning_ttc_s, 0.004)
    along = np.linspace(-0.5, 0.5, 41)
    border = np.array([(a, b) for a in along for b in (-0.5, 0.5)] + [(a, b) for a in (-0.5, 0.5) for b in along])
    touched = 0
    for _ in range(60):
        rate, heading, length = rng.uniform(0.2, 0.6) * rng.choice([-1, 1]), rng.uniform(-3, 3), rng.uniform(8, 14)
        vehicle = EgoState((0, 0), 0.0, (rng.uniform(5, 12), 0), turn_rate=rate)
        places, headings = drive_a_bend(vehicle, rate, times)
        meet = rng.integers(len(times) // 4, len(times))
        velocity = rng.uniform(-2, 2, 2)
        start = places[meet] + rng.uniform(-9, 9, 2) - velocity * times[meet]
        cos, sin = math.cos(heading), math.sin(heading)
        outline = border * [length, 2.5] @ np.array([[cos, sin], [-sin, cos]])
        offset = (start + velocity * times[:, None] - places)[:, None] + outline
        c, s = np.cos(headings)[:, None], np.sin(headings)[:, None]
        x, y = offset[..., 0] * c + offset[..., 1] * s, offset[..., 1] * c - offset[..., 0] * s
        dx = np.maximum(np.maximum(x - CONFIG.ego_front_m, -CONFIG.ego_rear_m - x), 0)
        gaps = np.hypot(dx, np.maximum(np.abs(y) - CONFIG.ego_width_m / 2, 0)).min(axis=1)  # 0 while a point lies inside
        if gaps[0] == 0:
            continue
        risk = one(track(start, velocity, "Truck", heading=heading, size=(length, 2.5, 3.0)), vehicle)
        if gaps.min() == 0:
            touched += 1
            assert risk.ttc_s == pytest.approx(times[np.argmax(gaps == 0)], abs=0.2)
        elif gaps.min() > 0.2:
            assert risk.ttc_s is None or risk.ttc_s > CONFIG.warning_ttc_s - 0.1
    assert 15 < touched < 55
