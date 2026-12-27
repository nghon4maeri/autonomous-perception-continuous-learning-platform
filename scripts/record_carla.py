#!/usr/bin/env python
"""Record a scenario from a running CARLA server, in the folders that the CARLA adapter reads.

    python scripts/record_carla.py configs/carla/scenarios/sudden_brake.yaml --run run_002

Writes <out>/<scenario>/<run>/: pictures, LiDAR scans, labels with the true boxes, what is seen of each
object in the picture (``picture_box``) and the motion of the ego vehicle, and metadata.json. Files keep CARLA's left-handed axes (Y right). The adapter turns the boxes and poses, not the LiDAR points. A run is one sequence: it belongs
to one split as a whole.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import signal
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.simulation.scenario import Scenario, outer_box, outline, points_in_box, touching  # noqa: E402

STEP_S = 0.1  # one picture and one full LiDAR turn
LIDAR = {"channels": 64, "range": 100, "points_per_second": 1_200_000, "upper_fov": 3, "lower_fov": -25}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--run", required=True, help="name of this recording")
    ap.add_argument("--rig", type=Path, default=REPO_ROOT / "configs/fusion/carla_ego.yaml")
    ap.add_argument("--out", type=Path, default=None, help="default: $APCL_DATA_ROOT/carla")
    ap.add_argument("--port", type=int, default=2000)
    args = ap.parse_args(argv)
    out = args.out or Path(os.environ.get("APCL_DATA_ROOT", "data")) / "carla"

    import carla

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the server is put back in order

    scenario, rig = Scenario.load(args.scenario), Rig.load(args.rig)
    _check_camera(rig)
    folder = out / scenario.name / args.run
    if folder.exists():
        ap.error(f"{folder} exists; a recording is never overwritten")
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(60)
    world = client.get_world()
    if not world.get_map().name.endswith(scenario.map):
        world = client.load_world(scenario.map)
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    before = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, STEP_S
    world.apply_settings(settings)
    actors: list = []
    try:
        summary = _record(carla, client, world, scenario, rig, partial, actors)
    finally:
        try:
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in reversed(actors)], True)
        finally:
            world.apply_settings(before)  # else the server waits for ticks for ever
    partial.rename(folder)
    print(json.dumps({"folder": str(folder), **summary}, indent=2))
    return 0


def _check_camera(rig: Rig) -> None:
    """CARLA's camera has square pixels and its optical axis in the middle of the picture; this one looks straight ahead."""
    c = rig.camera
    (fx, skew, cx), (_, fy, cy), _ = c.intrinsic
    straight = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    if fx != fy or skew or (cx, cy) != (c.width / 2, c.height / 2) or [row[:3] for row in c.to_ego[:3]] != straight:
        raise ValueError("the camera of the rig cannot be recorded: it needs fx = fy, its center in the middle, no rotation")


def _record(carla, client, world, scenario: Scenario, rig: Rig, folder: Path, actors: list) -> dict:
    for name in ("rgb", "lidar", "labels"):
        (folder / name).mkdir(parents=True)
    world.set_weather(getattr(carla.WeatherParameters, scenario.weather))
    library, road = world.get_blueprint_library(), world.get_map()
    start = _straight_road(road, scenario)

    def place(mover, t: float):
        """Where an actor is at ``t``, as a CARLA transform (Y right, yaw clockwise)."""
        (x, y), _ = mover.at(t)
        at = start.transform.location + x * start.transform.get_forward_vector() - y * start.transform.get_right_vector()
        ground = road.get_waypoint(at).transform.location.z
        return carla.Transform(
            carla.Location(at.x, at.y, ground + above_road.get(mover.blueprint, 0.0)), carla.Rotation(yaw=start.transform.rotation.yaw - mover.heading_deg))

    movers = {"ego": scenario.ego, **scenario.actors}
    above_road: dict[str, float] = {}  # the origin of a person is in the middle of the body, that of a car on the road
    placed = {}
    dark = "Night" in scenario.weather
    driving = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
    for role, mover in movers.items():
        blueprint = library.find(mover.blueprint)
        if dark and not mover.blueprint.startswith("walker.") and not blueprint.get_attribute("has_lights").as_bool():
            raise ValueError(f"{mover.blueprint} has no lights, {scenario.name} needs them")
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role)
        where = place(mover, 0.0)
        # a little above the road, else CARLA reports a collision with it
        actor = world.spawn_actor(blueprint, carla.Transform(where.location + carla.Location(z=1.0), where.rotation))
        actors.append(actor)
        placed[role] = actor
        actor.set_simulate_physics(False)
        if dark and not actor.type_id.startswith("walker."):
            actor.set_light_state(carla.VehicleLightState(driving))
        above_road[mover.blueprint] = actor.bounding_box.extent.z - actor.bounding_box.location.z

    camera_file, sensors = rig.camera, {}
    to_ego = np.array(camera_file.to_ego)
    fov = 2 * math.degrees(math.atan(camera_file.width / (2 * camera_file.intrinsic[0][0])))
    mounts = {}
    for name, kind, more in (("rgb", "rgb", {"motion_blur_intensity": 0}), ("objects", "instance_segmentation", {})):
        blueprint = library.find(f"sensor.camera.{kind}")
        for key, value in {"image_size_x": camera_file.width, "image_size_y": camera_file.height, "fov": fov, "sensor_tick": 0, **more}.items():
            blueprint.set_attribute(key, str(value))
        mounts[name] = (blueprint, to_ego[:3, 3])
    blueprint = library.find("sensor.lidar.ray_cast")
    for key, value in {**LIDAR, "rotation_frequency": 1 / STEP_S}.items():
        blueprint.set_attribute(key, str(value))
    mounts["lidar"] = (blueprint, rig.lidar.position)
    for name, (blueprint, (x, y, z)) in mounts.items():
        sensor = world.spawn_actor(blueprint, carla.Transform(carla.Location(x, -y, z)), attach_to=placed["ego"])
        actors.append(sensor)
        sensors[name] = queue.Queue()
        sensor.listen(sensors[name].put)

    def walk(mover, t: float):
        """Moves the legs and arms at the speed of ``mover``. It changes no place: without physics only the transform does."""
        along, left = mover.at(t)[1]
        way = along * start.transform.get_forward_vector() - left * start.transform.get_right_vector()
        speed = math.hypot(along, left)
        return carla.WalkerControl(way / speed if speed else carla.Vector3D(), speed, False)

    def step(t: float):
        # one call that waits: single set_transform calls may arrive after the tick
        moves = [carla.command.ApplyTransform(placed[role].id, place(mover, t)) for role, mover in movers.items()]
        moves += [
            carla.command.ApplyWalkerControl(placed[role].id, walk(mover, t))
            for role, mover in movers.items() if placed[role].type_id.startswith("walker.")]
        moves += [
            carla.command.SetVehicleLightState(placed[role].id, carla.VehicleLightState(driving | carla.VehicleLightState.Brake))
            for role, mover in movers.items() if dark and mover.brake is not None and t >= mover.brake.at_s]
        if failed := [r.error for r in client.apply_batch_sync(moves, False) if r.has_error()]:
            raise RuntimeError(f"actors were not moved: {failed}")
        number = world.tick()
        return number, {name: _of_frame(q, number) for name, q in sensors.items()}

    for _ in range(10):  # light and textures settle
        step(0.0)
    contact, hit, frames = None, set(), 0
    for i in range(round(scenario.duration_s / STEP_S) + 1):
        t = round(i * STEP_S, 6)
        number, data = step(t)
        snapshot = world.get_snapshot()
        if snapshot.frame != number:
            raise RuntimeError(f"the world is at {snapshot.frame}, the sensors at {number}")
        points = np.frombuffer(data["lidar"].raw_data, dtype=np.float32).reshape(-1, 4)
        to_world = np.array(data["lidar"].transform.get_matrix())
        in_world = points[:, :3] @ to_world[:3, :3].T + to_world[:3, 3]
        blue_green = np.frombuffer(data["objects"].raw_data, dtype=np.uint8).reshape(camera_file.height, camera_file.width, 4)[..., :2]
        seen = blue_green[..., 0].astype(int) * 256 + blue_green[..., 1]  # number of the actor at each pixel
        labels = []
        for role, actor in placed.items():
            pose = np.array(snapshot.find(actor.id).get_transform().get_matrix())
            wanted = place(movers[role], t).location
            if (error := math.dist(pose[:3, 3], (wanted.x, wanted.y, wanted.z))) > 0.01:
                raise RuntimeError(f"{role} is {error:.2f} m away from its place at {t} s")
            labels.append(_label(actor, role, movers[role], start, pose, in_world, t) | {"picture_box": outer_box(seen == actor.id % 65536)})
        name = f"{i:08d}"
        data["rgb"].save_to_disk(str(folder / "rgb" / f"{name}.png"))
        points.tofile(folder / "lidar" / f"{name}.bin")
        ego, others = labels[0], labels[1:]
        (folder / "labels" / f"{name}.json").write_text(json.dumps({"timestamp": t, "ego": ego, "actors": others}))
        frames += 1
        if hit := {o["role"] for o in others if touching(_ground(ego), _ground(o))}:
            contact = t
            break
    if hit != ({scenario.dangerous} - {None}):
        raise RuntimeError(f"the scenario expects contact with {scenario.dangerous}, got {sorted(hit)} at {contact}")
    metadata = {
        "scenario": scenario.name, "weather": scenario.weather, "map": scenario.map, "dangerous": scenario.dangerous,
        "outages": [o.model_dump() for o in scenario.outages],
        "contact_s": contact, "step_s": STEP_S, "carla_version": client.get_server_version(), "lidar": LIDAR,
        "camera": {"width": camera_file.width, "height": camera_file.height, "intrinsic": camera_file.intrinsic,
                   "to_ego": camera_file.to_ego},  # right-handed ego frame, Y left
        "lidar_position": list(rig.lidar.position),
        "road": {"location": [start.transform.location.x, start.transform.location.y], "id": start.road_id},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"frames": frames, "contact_s": contact}


def _straight_road(road, scenario: Scenario):
    """The first place with enough straight, flat road ahead for everybody."""
    need = 10 + max(m.at(scenario.duration_s)[0][0] for m in (scenario.ego, *scenario.actors.values()))
    for first in road.generate_waypoints(20):
        last = first
        for _ in range(int(need / 5)):
            ahead = last.next(5)
            if len(ahead) != 1 or ahead[0].is_junction:
                break
            last = ahead[0]
            turn = (last.transform.rotation.yaw - first.transform.rotation.yaw + 180) % 360 - 180
            if abs(turn) > 0.5 or abs(last.transform.location.z - first.transform.location.z) > 0.3:
                break
        else:
            left = first.get_left_lane()
            if left is not None and str(left.lane_type) == "Driving" and left.lane_id * first.lane_id > 0:
                return first
    raise RuntimeError(f"{scenario.map} has no straight road of {need:.0f} m with a lane to the left")


def _of_frame(q: queue.Queue, number: int):
    while True:
        data = q.get(timeout=20)
        if data.frame == number:
            return data
        if data.frame > number:
            raise RuntimeError(f"the data of frame {number} is lost")


def _label(actor, role: str, mover, start, pose: np.ndarray, points: np.ndarray, t: float) -> dict:
    """The true state of an actor in CARLA world axes (Y right, angles clockwise in degrees). ``pose``: 4x4, actor to world."""
    box = actor.bounding_box
    center = np.eye(4)
    center[:3, 3] = box.location.x, box.location.y, box.location.z
    center = pose @ center
    yaw = math.degrees(math.atan2(pose[1, 0], pose[0, 0]))
    along, left = mover.at(t)[1]
    forward, right = start.transform.get_forward_vector(), start.transform.get_right_vector()
    extent = box.extent.x, box.extent.y, box.extent.z
    return {
        "id": actor.id, "role": role, "type": "Walker" if actor.type_id.startswith("walker.") else "Vehicle",
        "blueprint": actor.type_id, "pose": pose.tolist(),
        "location": dict(zip("xyz", center[:3, 3].tolist(), strict=True)),
        "extent": dict(zip("xyz", extent, strict=True)),
        "rotation": {"yaw": yaw},
        "velocity": {"x": along * forward.x - left * right.x, "y": along * forward.y - left * right.y},
        "lidar_points": points_in_box(points, center, extent),
    }


def _ground(label: dict) -> np.ndarray:
    where, size = label["location"], label["extent"]
    return outline(np.array([where["x"], where["y"]]), math.radians(label["rotation"]["yaw"]), 2 * size["x"], 2 * size["y"])


if __name__ == "__main__":
    raise SystemExit(main())
