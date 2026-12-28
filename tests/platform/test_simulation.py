"""Scenario files, the reading of recordings, and the rules, without CARLA."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from datasets.adapters.carla.adapter import CARLAAdapter
from datasets.adapters.transforms import carla_to_ros_pose
from datasets.adapters.validation import validate_sensor_frame
from src.common.types import Detection
from src.platform.fusion.rig import Rig
from src.platform.simulation import judge as rules
from src.platform.simulation.scenario import (
    Mover,
    Outage,
    Scenario,
    outer_box,
    outline,
    points_in_box,
    touching,
)
from tests.helpers import write_bin, write_png

REPO = Path(__file__).resolve().parents[2]
RIG = Rig.load(REPO / "configs/fusion/carla_ego.yaml")
FILES = sorted((REPO / "configs/carla/scenarios").glob("*.yaml"))


def record(root: Path, name: str, contact: float | None = None) -> rules.Recording:
    """What scripts/record_carla.py writes for a scenario file, with made-up sizes and without pictures of the world."""
    scenario = Scenario.load(REPO / f"configs/carla/scenarios/{name}.yaml")
    folder, turn = root / name / rules.RECORDING, math.radians(30)  # the road runs 30 degrees clockwise from CARLA's X axis

    def label(role: str, mover: Mover, t: float) -> dict:
        (x, y), (vx, vy) = mover.at(t)
        walker = mover.blueprint.startswith("walker")
        yaw = turn - math.radians(mover.heading_deg)
        pose = np.eye(4)
        pose[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        # road frame (Y left) -> CARLA world (Y right)
        pose[:2, 3] = x * math.cos(turn) + y * math.sin(turn), x * math.sin(turn) - y * math.cos(turn)
        height = 0.93 if walker else 0.75
        return {
            "id": 1, "role": role, "type": "Walker" if walker else "Vehicle", "pose": pose.tolist(), "lidar_points": 50,
            "location": {"x": pose[0, 3], "y": pose[1, 3], "z": height}, "rotation": {"yaw": math.degrees(yaw)},
            "extent": {"x": 0.2, "y": 0.2, "z": height} if walker else {"x": 2.1, "y": 0.9, "z": height},
            "velocity": {"x": vx * math.cos(turn) + vy * math.sin(turn), "y": vx * math.sin(turn) - vy * math.cos(turn)},
        }

    def with_picture_box(actor: dict, ego: dict) -> dict:
        extent = [actor["extent"][k] for k in "xyz"]
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * extent
        pose = np.linalg.inv(rules._ego({"ego": ego})) @ rules.box_pose(actor)
        pixels, _, inside = RIG.to_camera().project(corners @ pose[:3, :3].T + pose[:3, 3])
        return actor | {"picture_box": [*pixels.min(axis=0).tolist(), *pixels.max(axis=0).tolist()] if inside.all() else None}

    end = contact if contact is not None else scenario.duration_s
    for i in range(round(end / 0.1) + 1):
        t = round(i * 0.1, 6)
        write_png(folder / "rgb" / f"{i:08d}.png", 64, 48)
        write_bin(folder / "lidar" / f"{i:08d}.bin")
        (folder / "labels").mkdir(exist_ok=True)
        ego = label("ego", scenario.ego, t)
        (folder / "labels" / f"{i:08d}.json").write_text(json.dumps({
            "timestamp": t, "ego": ego, "actors": [with_picture_box(label(role, mover, t), ego) for role, mover in scenario.actors.items()],
        }))
    (folder / "metadata.json").write_text(json.dumps({
        "scenario": name, "dangerous": scenario.dangerous, "outages": [o.model_dump() for o in scenario.outages], "contact_s": contact, "camera": RIG.camera.model_dump(), "carla_version": "0",
        "lidar_position": list(RIG.lidar.position)}))
    return rules.Recording.load(folder)


def perfect(recording: rules.Recording, names=("Car", "Pedestrian")) -> rules.Detector:
    def detect(pictures):
        out = []
        for label in recording.labels:
            boxes = [(a["type"], a["picture_box"]) for a in label["actors"]]
            out.append([Detection(0, names[kind == "Walker"], 0.9, tuple(b)) for kind, b in boxes if b is not None])
        return out

    return detect


def blind(pictures):
    return [[] for _ in pictures]


# --------------------------------------------------------------------------- files and motion


def test_every_required_scenario_has_a_file_that_loads():
    assert {f.stem for f in FILES} == set(rules.SCENARIOS)
    assert all(Scenario.load(f).name == f.stem for f in FILES)


def test_scenario_mistakes_are_refused():
    good = Scenario.load(FILES[0]).model_dump()
    for change in ({"dangerous": "nobody"}, {"speed": 3}, {"actors": {}}, {"name": "../x"}):
        with pytest.raises(ValidationError):
            Scenario.model_validate(good | change)
    with pytest.raises(ValidationError, match="before start"):
        Mover(blueprint="x", start_s=2, brake={"at_s": 1, "decel": 3})
    with pytest.raises(ValidationError, match="not after"):
        Outage(sensor="lidar", from_s=2, to_s=2)


def test_motion_brakes_to_a_stop_and_starts_late():
    car = Mover(blueprint="x", ahead_m=30, speed=14, brake={"at_s": 3, "decel": 7})
    for t, x, v in ((0, 30, 14), (3, 72, 14), (4, 82.5, 7), (5, 86, 0), (9, 86, 0)):
        position, velocity = car.at(t)
        assert position == pytest.approx([x, 0]) and velocity == pytest.approx([v, 0])
    person = Mover(blueprint="x", ahead_m=50, left_m=-5, heading_deg=90, speed=2, start_s=1)
    assert person.at(0.5)[0] == pytest.approx([50, -5]) and person.at(0.5)[1] == pytest.approx([0, 0])
    assert person.at(3)[0] == pytest.approx([50, -1]) and person.at(3)[1] == pytest.approx([0, 2])


def test_touching_outlines():
    a = outline(np.array([0, 0]), 0, 4, 2)
    assert touching(a, outline(np.array([3.9, 0]), 0, 4, 2)) and not touching(a, outline(np.array([4.1, 0]), 0, 4, 2))
    corner = outline(np.array([2.9, 1.9]), math.pi / 4, 2, 2)  # the boxes around them overlap, they do not
    assert not touching(a, corner) and touching(a, outline(np.array([2.6, 1.6]), math.pi / 4, 2, 2))


def test_outer_box_of_what_is_seen():
    mask = np.zeros((10, 20), dtype=bool)
    assert outer_box(mask) is None
    mask[3:7, 5:9] = mask[8, 12] = True
    assert outer_box(mask) == [5, 3, 13, 9]


def test_points_in_a_turned_box():
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [10, 0, 1]
    points = np.array([[10, 1.9, 1], [11.9, 0, 1], [10, 0, 2.5]])  # only the first is inside: 4 m long along Y
    assert points_in_box(points, pose, (2, 1, 1)) == 1


# --------------------------------------------------------------------------- recordings


def test_the_adapter_reads_time_mount_and_pose(tmp_path):
    record(tmp_path, "clear_highway")
    frames = list(CARLAAdapter(tmp_path, split="train", profile="local-dev").iter_frames(f"clear_highway/{rules.RECORDING}"))
    frame = frames[10]
    assert frame.timestamp == 1.0
    assert frame.cameras["rgb"].extrinsic_matrix == RIG.camera.to_ego
    pose, lead = np.array(frame.ego_pose), frame.annotations[0].bbox_3d
    assert pose[:2, 3] == pytest.approx([14 * math.cos(math.pi / 6), -14 * math.sin(math.pi / 6)])  # Y left
    in_ego = np.linalg.inv(pose) @ [lead.center_x, lead.center_y, lead.center_z, 1]
    assert in_ego[:3] == pytest.approx([28, 0, 0.75])
    assert lead.yaw == pytest.approx(math.atan2(pose[1, 0], pose[0, 0]))
    issues = validate_sensor_frame(frame, allow_ingestion_frames=True)
    assert not issues, issues


def test_pose_conversion_is_its_own_inverse():
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [1, 2, 3]  # 90 degrees to the right in CARLA
    turned = np.array(carla_to_ros_pose(pose.tolist()))
    assert turned[:3, 3].tolist() == [1, -2, 3] and turned[1, 0] == -1 and np.linalg.det(turned[:3, :3]) == pytest.approx(1)
    np.testing.assert_array_equal(carla_to_ros_pose(turned.tolist()), pose)


def test_the_hash_depends_on_pictures_and_truth(tmp_path):
    recording = record(tmp_path, "clear_highway")
    before = recording.sha256()
    assert recording.sha256() == before
    write_png(recording.pictures[3], 64, 48, shade=99)
    assert recording.sha256() != before


# --------------------------------------------------------------------------- rules


@pytest.mark.parametrize(("name", "contact"), [
    ("sudden_brake", 6.5), ("pedestrian_crossing", 5.0), ("pedestrian_crossing_child", 5.0),
    ("pedestrian_crossing_man", 5.0), ("clear_highway", None), ("dense_traffic", 6.0), ("heavy_rain", 6.0), ("night", 6.0),
    ("sensor_failure", 6.0)])
def test_a_perfect_detector_passes(tmp_path, name, contact):
    recording = record(tmp_path, name, contact)
    verdict = rules.judge(recording, perfect(recording), RIG)
    assert verdict.passed, verdict.failures
    if contact is not None:
        assert verdict.numbers["camera_found"] == 1
        assert verdict.numbers["danger_before_contact_s"] < verdict.numbers["warning_before_contact_s"]


def test_a_blind_or_confused_camera_fails(tmp_path):
    recording = record(tmp_path, "pedestrian_crossing", 5.0)
    for detect in (blind, perfect(recording, names=("Car", "Car")), perfect(recording, names=("Car", "Tram"))):
        verdict = rules.judge(recording, detect, RIG)
        assert verdict.numbers["camera_found"] == 0
        assert any("the camera finds the person in 0 of" in f for f in verdict.failures)


def test_a_missing_warning_fails(tmp_path):
    recording = record(tmp_path, "sudden_brake", 6.5)
    for label in recording.labels:
        for actor in label["actors"]:
            actor["lidar_points"] = 4  # too few for a box, and the camera alone starts no object
    verdict = rules.judge(recording, perfect(recording), RIG)
    assert any(f.startswith("warning_before_contact_s is missing") for f in verdict.failures)


def test_nothing_is_used_of_a_sensor_that_is_out(tmp_path):
    recording = record(tmp_path, "sensor_failure", 6.0)
    out = [2 <= label["timestamp"] < 3 for label in recording.labels]
    assert sum(out) == 10

    def detect(pictures):
        return [[] if away else found for away, found in zip(out, perfect(recording)(pictures), strict=True)]

    assert rules.judge(recording, detect, RIG) == rules.judge(recording, perfect(recording), RIG)
    assert rules.judge(recording, detect, RIG).numbers["camera_found"] == 1
    recording.metadata["outages"] = [{"sensor": "lidar", "from_s": 0, "to_s": 9}]
    verdict = rules.judge(recording, perfect(recording), RIG)
    assert any(f.startswith("warning_before_contact_s is missing") for f in verdict.failures)


def test_a_false_alarm_fails(tmp_path):
    recording = record(tmp_path, "sudden_brake", 6.5)
    recording.metadata.update(dangerous=None, contact_s=None)
    verdict = rules.judge(recording, perfect(recording), RIG)
    assert verdict.numbers["false_dangers"] > 0 and "danger for an object that is none" in verdict.failures[0]


def test_a_false_alarm_right_after_the_start_is_not_counted(tmp_path, monkeypatch):
    recording = record(tmp_path, "sudden_brake", 6.5)
    recording.metadata.update(dangerous=None, contact_s=None)
    monkeypatch.setattr(rules, "WARM_UP_S", 7)  # the danger comes after 4 s
    assert rules.judge(recording, perfect(recording), RIG).passed


def test_a_warning_must_last_until_contact():
    class At:
        def __init__(self, t):
            self.timestamp = t

    danger, none = rules.RiskLevel.DANGER, rules.RiskLevel.NONE
    levels = [(At(t), [("lead", level)]) for t, level in ((1, danger), (2, none), (3, danger), (4, danger))]
    assert rules._lead(levels, "lead", {danger}, 5) == 2
    assert rules._lead([*levels, (At(4.5), [])], "lead", {danger}, 5) is None
    short = [(At(t), [("lead", level)]) for t, level in ((3, danger), (3.1, none), (3.2, none), (3.3, danger), (4.9, danger))]
    assert rules._lead(short, "lead", {danger}, 5) == 2
    assert rules._lead([*short[:3], (At(3.21), []), *short[3:]], "lead", {danger}, 5) == pytest.approx(1.7)


def test_a_recording_with_another_camera_is_refused(tmp_path):
    recording = record(tmp_path, "clear_highway")
    recording.metadata["camera"]["width"] += 1
    with pytest.raises(ValueError, match="another camera"):
        rules.judge(recording, blind, RIG)


def test_pictures_and_labels_must_belong_together(tmp_path):
    recording = record(tmp_path, "clear_highway")
    recording.pictures[0].unlink()
    with pytest.raises(ValueError, match="50 pictures and 51 labels"):
        rules.judge(recording, blind, RIG)


def test_the_camera_is_compared_with_what_is_seen(tmp_path):
    """The 3D box stays the same, the person stretches out an arm."""
    recording = record(tmp_path, "pedestrian_crossing", 5.0)
    detect = perfect(recording)
    before = detect(recording.pictures)
    for label in recording.labels:
        if (box := label["actors"][0]["picture_box"]) is not None:
            box[2] += 2 * (box[2] - box[0])
    assert rules.judge(recording, lambda _: before, RIG).numbers["camera_found"] == 0
    assert rules.judge(recording, detect, RIG).numbers["camera_found"] == 1


def test_a_recording_of_the_old_rules_is_refused(tmp_path):
    recording = record(tmp_path, "pedestrian_crossing", 5.0)
    del recording.labels[0]["actors"][0]["picture_box"]
    with pytest.raises(ValueError, match="record it again"):
        rules.judge(recording, blind, RIG)


def test_a_hidden_object_counts_as_not_found(tmp_path):
    recording = record(tmp_path, "pedestrian_crossing", 5.0)
    detect = perfect(recording)
    before = detect(recording.pictures)
    for label in recording.labels[:40]:  # contact is at picture 50, the last 30 before it are asked
        label["actors"][0]["picture_box"] = None
    share = rules.judge(recording, lambda _: before, RIG).numbers["camera_found"]
    assert 0 < share < rules.MIN_FOUND


# --------------------------------------------------------------------------- a real 3D detector


def true_lidar(recording: rules.Recording) -> rules.Detector3D:
    """Gives the true boxes, scan after scan."""
    labels = iter(recording.labels)

    def detect(points):
        label = next(labels)
        return rules.lidar_boxes(label, rules._ego(label), np.random.default_rng(1))

    return detect


def test_the_3d_detector_decides_whether_there_is_a_warning(tmp_path):
    recording = record(tmp_path, "sudden_brake", 6.5)
    camera = rules.true_camera(recording)
    assert rules.judge(recording, camera, RIG, true_lidar(recording)).passed
    verdict = rules.judge(recording, camera, RIG, lambda points: [])
    assert verdict.numbers["camera_found"] == 1
    assert any(f.startswith("warning_before_contact_s is missing") for f in verdict.failures)


def test_a_scan_is_turned_to_the_ego_frame(tmp_path):
    path = tmp_path / "scan.bin"
    np.array([[10, 2, -1, 0.5]], dtype="<f4").tofile(path)  # 2 m to the right in CARLA
    x, y, z = RIG.lidar.position
    np.testing.assert_allclose(rules.scan_in_ego(path, RIG), [[10 + x, -2 + y, -1 + z, 0.5]])


def test_scans_must_fit_the_labels_and_the_vehicle(tmp_path):
    recording = record(tmp_path, "clear_highway")
    before = recording.sha256(with_scans=True)
    assert before != recording.sha256()
    recording.metadata["lidar_position"] = [0, 0, 1]
    with pytest.raises(ValueError, match="LiDAR at another place"):
        rules.judge(recording, blind, RIG, lambda points: [])
    np.ones((3, 4), dtype="<f4").tofile(recording.scans[0])
    assert recording.sha256(with_scans=True) != before
    recording.scans[0].unlink()
    with pytest.raises(ValueError, match="50 scans and 51 labels"):
        rules.judge(recording, blind, RIG, lambda points: [])
