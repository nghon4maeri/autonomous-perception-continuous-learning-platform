"""Does the perception chain warn in time? Judged on recorded CARLA scenarios.

For every picture the detector under test gives the camera boxes; the boxes of the LiDAR are the true ones with noise, so
that a camera model does not fail for a mistake of the 3D detector. Both go through live fusion and the risk assessment, as on the vehicle. The true
motion says what should have happened. The vehicle does not react: this judges the perception, not the driving.

What a pass says about the detector: its camera finds the dangerous object, with boxes that are steady enough. The times of
the warnings depend on it less, because only LiDAR starts an object and the LiDAR boxes come from the truth. But camera
boxes that jump sideways can delay a warning or let one break off. A warning that shows in one step out of three still
counts as unbroken (``MAX_BREAK_S``). Boxes that the detector sees where nothing is are not counted.

``detect_3d`` puts a real 3D detector in the place of the true boxes. That judges the LiDAR, or the whole chain. It is
another question than the one of the promotion gate, so it has its own name, ``CHAIN_RULES``.

While a sensor is out (scenario file, ``outages``) nothing of it is used, and the camera is not asked to find anything.

The rules were set before the first model was judged. Changing them needs a new ``RULES`` name.
v3: persons move their legs (in v2 they glided like statues), and a man and a child cross the road too. The camera is
compared with what is seen of the object. v2 used the corners of its 3D box, which is much narrower than a walking man and
wider than a child: even a perfect camera would have failed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from datasets.adapters.schema import BoundingBox3D
from datasets.adapters.transforms import carla_to_ros_pose
from src.common.types import CoordinateFrame, Detection
from src.fusion.live import LiveFusion, Scene, VehicleState
from src.fusion.risk.assessment import RiskLevel
from src.fusion.tracker import Detection3D
from src.platform.fusion.rig import Rig

RULES = "apcl-carla-scenarios-v3"
CHAIN_RULES = f"{RULES}-real-lidar"  # the same limits, but the 3D boxes come from a detector
RECORDING = "run_002"  # the recording of every scenario that counts for the gate
SCENARIOS = (  # all of them must pass
    "clear_highway", "dense_traffic", "heavy_rain", "night", "pedestrian_crossing", "pedestrian_crossing_child",
    "pedestrian_crossing_man", "sensor_failure", "sudden_brake")
RIG = "configs/fusion/carla_ego.yaml"  # in the repository
MIN_CONFIDENCE = 0.25
LOOK_S = 3.0  # before contact, in which the camera must find the dangerous object ...
MIN_FOUND = 0.8  # ... in this share of the pictures
MIN_IOU = 0.5
WARNING_S, DANGER_S = 2.0, 1.0  # before contact, at the latest
MAX_BREAK_S = 0.2  # a warning that is gone for this long at most did not break off
WARM_UP_S = 1.0  # false alarms before are not counted: a recording starts among objects that the tracker sees for the first time
MIN_LIDAR_POINTS = 5  # an object with fewer points gets no LiDAR box
NOISE_M, NOISE_SIZE, NOISE_YAW = 0.1, 0.05, math.radians(2)  # standard deviations of the LiDAR boxes
MATCH_M = 3.0  # a tracked object further away from a true one is a different object
CLASS_OF = {"Vehicle": "car", "Walker": "pedestrian"}

Detector = Callable[[Sequence[Path]], list[list[Detection]]]
Detector3D = Callable[[np.ndarray], list[Detection3D]]  # points (n, 4) in the ego frame -> objects in the ego frame


@dataclass
class Verdict:
    scenario: str
    failures: list[str] = field(default_factory=list)
    numbers: dict[str, float | None] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class Recording:
    """One folder written by scripts/record_carla.py. Poses are turned to right-handed axes (map, Y left)."""

    folder: Path
    metadata: dict
    labels: list[dict]

    @classmethod
    def load(cls, folder: Path) -> Recording:
        labels = [json.loads(p.read_text()) for p in sorted((folder / "labels").glob("*.json"))]
        return cls(folder, json.loads((folder / "metadata.json").read_text()), labels)

    @property
    def pictures(self) -> list[Path]:
        return sorted((self.folder / "rgb").glob("*.png"))

    @property
    def scans(self) -> list[Path]:
        return sorted((self.folder / "lidar").glob("*.bin"))

    def sha256(self, with_scans: bool = False) -> str:
        """Of the pictures and the truth, and of the LiDAR scans if they are used."""
        total = hashlib.sha256()
        scans = self.scans if with_scans else []
        for path in (self.folder / "metadata.json", *sorted((self.folder / "labels").iterdir()), *self.pictures, *scans):
            total.update(hashlib.sha256(path.read_bytes()).digest())
        return total.hexdigest()


def box_pose(actor: dict) -> np.ndarray:
    """4x4, box to map: origin in the middle of the box, X along the object."""
    where, yaw = actor["location"], math.radians(actor["rotation"]["yaw"])
    pose = np.eye(4)
    pose[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    pose[:3, 3] = where["x"], where["y"], where["z"]
    return np.array(carla_to_ros_pose(pose.tolist()))


def in_picture(actor: dict, ego_pose: np.ndarray, rig: Rig) -> bool:
    """Whether all of the true box is in the picture."""
    extent = [actor["extent"][k] for k in "xyz"]
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * extent
    pose = np.linalg.inv(ego_pose) @ box_pose(actor)
    _, _, inside = rig.to_camera().project(corners @ pose[:3, :3].T + pose[:3, 3])
    return bool(inside.all())


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def lidar_boxes(label: dict, ego_pose: np.ndarray, rng: np.random.Generator) -> list[Detection3D]:
    """The true boxes with noise, in the ego frame, of every object with enough LiDAR points."""
    out = []
    for actor in label["actors"]:
        move, scale, turn = rng.normal(0, NOISE_M, 3), rng.normal(1, NOISE_SIZE, 3), rng.normal(0, NOISE_YAW)
        if actor["lidar_points"] < MIN_LIDAR_POINTS:
            continue
        pose = np.linalg.inv(ego_pose) @ box_pose(actor)
        center = pose[:3, 3] + move
        size = 2 * np.array([actor["extent"][k] for k in "xyz"]) * scale.clip(0.5, 1.5)
        yaw = math.atan2(pose[1, 0], pose[0, 0]) + turn
        out.append(Detection3D(
            CLASS_OF[actor["type"]], 0.9, BoundingBox3D(*center.tolist(), *size.tolist(), yaw, CoordinateFrame.EGO)))
    return out


def scan_in_ego(path: Path, rig: Rig) -> np.ndarray:
    """Points (n, 4) of a recorded scan in the ego frame. The file has the axes of CARLA (Y right) at the LiDAR."""
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
    points[:, 1] *= -1
    points[:, :3] += np.array(rig.lidar.position, dtype=np.float32)
    return points


def true_camera(recording: Recording) -> Detector:
    """A camera that finds everything that is seen, to judge the LiDAR alone."""
    names = {"Vehicle": "Car", "Walker": "Pedestrian"}

    def detect(pictures: Sequence[Path]) -> list[list[Detection]]:
        return [
            [Detection(0, names[a["type"]], 1.0, tuple(a["picture_box"])) for a in label["actors"] if a["picture_box"] is not None]
            for label in recording.labels
        ]

    return detect


def judge(recording: Recording, detect: Detector, rig: Rig, detect_3d: Detector3D | None = None) -> Verdict:
    """Without ``detect_3d`` the LiDAR boxes are the true ones with noise."""
    meta, labels = recording.metadata, recording.labels
    if meta["camera"] != rig.camera.model_dump():
        raise ValueError(f"{recording.folder} was recorded with another camera than the one of the rig file")
    pictures = recording.pictures
    if len(pictures) != len(labels) or not labels:
        raise ValueError(f"{recording.folder}: {len(pictures)} pictures and {len(labels)} labels")
    if any("picture_box" not in actor for actor in labels[0]["actors"]):
        raise ValueError(f"{recording.folder} is older than rules v3 and has no picture_box; record it again")
    boxes = [
        [Detection(d.class_id, rig.classes[d.class_name], d.confidence, d.bbox) for d in found
         if d.class_name in rig.classes and d.confidence >= MIN_CONFIDENCE]
        for found in detect(pictures)
    ]
    outages = meta.get("outages", [])
    measured = None
    if detect_3d is not None:
        if len(recording.scans) != len(labels):
            raise ValueError(f"{recording.folder}: {len(recording.scans)} scans and {len(labels)} labels")
        if meta["lidar_position"] != list(rig.lidar.position):
            raise ValueError(f"{recording.folder} was recorded with the LiDAR at another place than in the rig file")
        measured = [detect_3d(scan_in_ego(path, rig)) for path in recording.scans]
    scenes = _drive(labels, boxes, rig, outages, measured)
    verdict = Verdict(meta["scenario"])
    danger, contact = meta["dangerous"], meta["contact_s"]
    levels = [(scene, _by_role(scene, labels)) for scene in scenes]

    false_alarms = sum(
        level == RiskLevel.DANGER for scene, roles in levels if scene.timestamp >= WARM_UP_S for role, level in roles if role != danger)
    verdict.numbers["false_dangers"] = false_alarms
    if false_alarms:
        verdict.failures.append(f"{false_alarms} times danger for an object that is none")
    if danger is None:
        return verdict

    seen = [
        (found, _actor(label, danger)["picture_box"]) for label, found in zip(labels, boxes, strict=True)
        if contact - LOOK_S <= label["timestamp"] < contact and _works("camera", label["timestamp"], outages)
        and in_picture(_actor(label, danger), _ego(label), rig)
    ]
    kind = CLASS_OF[_actor(labels[0], danger)["type"]]
    hits = sum(  # an object that is hidden completely (no box) counts as not found
        box is not None and any(d.class_name == kind and iou(d.bbox, box) >= MIN_IOU for d in found) for found, box in seen)
    share = hits / len(seen) if seen else 0.0
    verdict.numbers["camera_found"] = share
    if share < MIN_FOUND:
        verdict.failures.append(f"the camera finds the {danger} in {hits} of {len(seen)} pictures, needs {MIN_FOUND:.0%}")
    for name, wanted, needed in (
        ("warning_before_contact_s", {RiskLevel.WARNING, RiskLevel.DANGER}, WARNING_S),
        ("danger_before_contact_s", {RiskLevel.DANGER}, DANGER_S),
    ):
        lead = _lead(levels, danger, wanted, contact)
        verdict.numbers[name] = lead
        if lead is None or lead < needed - 1e-6:
            verdict.failures.append(f"{name} is {'missing' if lead is None else f'{lead:.1f}'}, needs {needed}")
    return verdict


def _works(sensor: str, t: float, outages: list[dict]) -> bool:
    return not any(o["sensor"] == sensor and o["from_s"] - 1e-6 <= t < o["to_s"] - 1e-6 for o in outages)


def _drive(
    labels: list[dict], boxes: list[list[Detection]], rig: Rig, outages: list[dict],
    measured: list[list[Detection3D]] | None = None,
) -> list[Scene]:
    fusion, rng, scenes = LiveFusion(rig.to_camera(), CoordinateFrame.MAP, rig.live_config()), np.random.default_rng(0), []
    for i, (label, found) in enumerate(zip(labels, boxes, strict=True)):
        t, pose, velocity = label["timestamp"], _ego(label), label["ego"]["velocity"]
        state = VehicleState(t, pose, np.array([velocity["x"], -velocity["y"]]), CoordinateFrame.MAP)
        # The noise is drawn also in an outage, so that the one of the later boxes stays the same.
        lidar = lidar_boxes(label, pose, rng) if measured is None else measured[i]
        scenes += fusion.add_state(state)
        if _works("lidar", t, outages):
            scenes += fusion.add_lidar(t, lidar)
        if _works("camera", t, outages):
            scenes += fusion.add_camera(t, found)
    scenes += fusion.flush()
    if fusion.dropped:
        raise ValueError(f"measurements were not used: {dict(fusion.dropped)}")
    return scenes


def _ego(label: dict) -> np.ndarray:
    return np.array(carla_to_ros_pose(label["ego"]["pose"]))


def _actor(label: dict, role: str) -> dict:
    return next(a for a in label["actors"] if a["role"] == role)


def _by_role(scene: Scene, labels: list[dict]) -> list[tuple[str | None, RiskLevel]]:
    """(role of the true object, level) of every tracked object; the role is None when there is nothing."""
    label = min(labels, key=lambda x: abs(x["timestamp"] - scene.timestamp))
    out = []
    for track, risk in zip(scene.tracks, scene.risks, strict=True):
        near = [(float(np.linalg.norm(box_pose(a)[:2, 3] - track.position)), a["role"]) for a in label["actors"]]
        distance, role = min(near)
        out.append((role if distance <= MATCH_M else None, risk.level))
    return out


def _lead(levels: list, role: str, wanted: set[RiskLevel], contact: float) -> float | None:
    """Time from the start of the last stretch of these levels to the contact, None if it broke off before."""
    start = last = None
    for scene, roles in levels:
        if scene.timestamp >= contact:
            break
        if any(r == role and level in wanted for r, level in roles):
            start, last = scene.timestamp if start is None else start, scene.timestamp
        elif last is not None and scene.timestamp - last > MAX_BREAK_S + 1e-6:
            start = None
    return None if start is None else contact - start
