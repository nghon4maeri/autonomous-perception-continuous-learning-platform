#!/usr/bin/env python
"""Record the training drives of configs/training/sim_to_real.yaml from a running CARLA server.

    python scripts/record_carla_drives.py --arm plain --out <folder>              # goes on where it stopped
    python scripts/record_carla_drives.py --arm randomized --out <folder> --only 3  # to try it
    ... --restart "docker compose -f configs/docker/carla-compose.yml up -d --force-recreate"      # for many drives

A vehicle drives by itself through the traffic of the simulator. Writes <out>/<drive>/: rgb/<picture>.png, labels/<picture>.txt in the
format of YOLO (classes of KITTI), and metadata.json with the drive of the plan and the blueprints that were on the road.
Scenarios of the gate are recorded by record_carla.py; their maps, persons and vehicles are not used here, and that is checked.

The camera has a fixed place, so only a vehicle that is lower than the camera carries it. Each drive keeps the hash of this script and the
rig: drives of two versions are never mixed. A box surrounds the visible pixels of an object. Parked cars that belong to the map are switched off, trucks, buses and motorcycles are
not used: none of them would have a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import queue
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.record_carla import STEP_S, _check_camera, _of_frame  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.perception.domain.randomizer import (  # noqa: E402
    DomainRandomizer,
    Drive,
    Recording,
    check_apart,
    gate_blueprints,
    gate_scenarios,
    plain_name,
    set_weather,
)
from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.simulation.scenario import outer_box  # noqa: E402

SETTINGS = REPO_ROOT / "configs/training/sim_to_real.yaml"
GATE = REPO_ROOT / "configs/carla/scenarios"
LEAST_PX = {"Car": 8, "Pedestrian": 12, "Cyclist": 12}  # as in datasets/adapters/zod: lower objects get no label
ROAD_USERS = (12, 13, 14, 15, 16, 19)  # tags of persons, riders, cars, trucks and buses (some vans may have these) and bicycles, not of the map
BICYCLES = 0.2  # share of the vehicles
TRIES, START_TRIES = 5, 24
DRIVE_S, CLEAN_UP_S = 900, 30
MOST_STANDING = 6  # pictures in a row, one minute: longer than a red light
OFF_ROAD_M = 4  # from the middle of the nearest lane
WARM_UP_S, APART_M, LONGEST_WAIT_S = 5, 4, 10  # a picture every 4 m, or every 10 s while the vehicle stands


class BadDrive(Exception):
    """The drive ended well, but its pictures are of no use."""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=["plain", "randomized"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rig", type=Path, default=REPO_ROOT / "configs/fusion/carla_ego.yaml")
    ap.add_argument("--only", type=int, default=None, help="the first drives of the plan")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--restart", help="command that starts the server again: it sometimes ends when the map changes, and its memory grows")
    args = ap.parse_args(argv)
    settings, scenarios, rig = Recording.load(SETTINGS), gate_scenarios(GATE), Rig.load(args.rig)
    drives = DomainRandomizer(settings).plan(args.arm)[: args.only]
    check_apart(scenarios, settings.maps, names=[d.name for d in drives])
    _check_camera(rig)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the server is put back in order
    recorder = recorder_hash(args.rig)  # of the code that runs, also when the file changes later
    for old in finished(args.out):
        if json.loads(old.read_text())["made_by"].get("recorder_sha256") != recorder:
            raise ValueError(f"{old.parent} was recorded with another recorder or rig: use a new folder")
    for drive in drives:
        if (args.out / drive.name).exists():
            continue
        start = 0
        for left in reversed(range(TRIES)):
            try:
                count = alone(record_one, drive, rig, args.out, settings.pictures_per_drive, gate_blueprints(scenarios), recorder, args.port, start)
                break
            except BadDrive as e:  # the same place would give the same drive
                if not left:
                    raise
                start += 1
                print(f"{drive.name}: {e}; it starts at another place", file=sys.stderr, flush=True)
            except (RuntimeError, TimeoutError, queue.Empty) as e:
                if not (left and args.restart):
                    raise
                print(f"{drive.name}: {e or type(e).__name__}; the server is started again", file=sys.stderr, flush=True)
                subprocess.run(shlex.split(args.restart), check=True)
        print(json.dumps({"drive": drive.name, "labels": count}), flush=True)
    return 0


def alone(work, *args):
    """In a process of its own: the traffic manager of a process keeps the first map, and on the next one all vehicles leave the road."""
    context = multiprocessing.get_context("fork")
    here, there = context.Pipe(duplex=False)
    process = context.Process(target=_answer, args=(there, work, args))
    process.start()
    there.close()
    try:
        if not here.poll(DRIVE_S):
            raise TimeoutError(f"no end after {DRIVE_S} s")
        ok, value = here.recv()
    except EOFError:
        raise RuntimeError("the process of the drive ended without an answer") from None
    finally:
        process.terminate()
        process.join(CLEAN_UP_S)
        if process.is_alive():  # inside the library of CARLA no signal is handled
            process.kill()
            process.join()
    if ok:
        return value
    raise value


def _answer(pipe, work, args) -> None:
    try:
        answer = True, work(*args)
    except Exception as e:  # raised again in the first process
        answer = False, e
    pipe.send(answer)


def finished(out: Path) -> list[Path]:
    return [m for m in sorted(out.glob("*/metadata.json")) if not m.parent.name.endswith(".partial")]


def record_one(drive: Drive, rig: Rig, out: Path, pictures: int, barred: set[str], recorder: str, port: int, start: int) -> dict[str, int]:
    import carla

    client = _connect(carla, port)
    made_by = {"recorder_sha256": recorder, "carla": client.get_server_version()}
    for old in finished(out):
        if json.loads(old.read_text())["made_by"] != made_by:
            raise ValueError(f"{old.parent} was recorded with another recorder, rig or CARLA: use a new folder")
    folder = out / drive.name
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    count = record(carla, client, drive, rig, partial, pictures, barred, made_by, start)
    partial.rename(folder)
    return count


def _connect(carla, port: int):
    """Waits for a server that has just been started. A client that was made before the server was there never reaches it."""
    for left in reversed(range(START_TRIES)):
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(5)
        try:
            client.get_server_version()
        except RuntimeError:
            if not left:
                raise
            time.sleep(5)
        else:
            client.set_timeout(60)
            return client


def recorder_hash(rig: Path) -> str:
    return hashlib.sha256(Path(__file__).read_bytes() + Path(rig).read_bytes()).hexdigest()


def kind_of(blueprint) -> str | None:
    """The class of what a blueprint makes, None when it must not be on the road."""
    if blueprint.id.startswith("walker.pedestrian."):
        return "Pedestrian"
    if not blueprint.has_attribute("base_type"):
        return None
    return {"car": "Car", "van": "Car", "bicycle": "Cyclist"}.get(blueprint.get_attribute("base_type").as_str())


def label_lines(seen: np.ndarray, kinds: dict[int, str]) -> list[str]:
    """``seen``: number of the road user at each pixel, 0 for none. ``kinds``: number -> class. -> lines of a YOLO label file"""
    height, width = seen.shape
    lines = []
    for number in np.unique(seen):
        if (kind := kinds.get(int(number))) is None:
            continue
        x0, y0, x1, y1 = outer_box(seen == number)
        if y1 - y0 >= LEAST_PX[kind]:
            lines.append(f"{YOLO_CLASSES.index(kind)} {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}")
    return lines


def road_users(raw: bytes, height: int, width: int) -> np.ndarray:
    """A picture of the instance camera (BGRA: number in blue and green, tag in red) -> number of the road user at each pixel, else 0"""
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    return np.where(np.isin(pixels[..., 2], ROAD_USERS), pixels[..., 0].astype(int) * 256 + pixels[..., 1], 0)


def record(carla, client, drive: Drive, rig: Rig, folder: Path, pictures: int, barred: set[str],
           made_by: dict[str, str], start: int = 0) -> dict[str, int]:
    """``start``: number of the starting place in the order of the drive, not 0 when a drive from the places before was bad"""
    for name in ("rgb", "labels"):
        (folder / name).mkdir(parents=True)
    world = client.load_world(drive.map)  # also when it is loaded: a drive must not start with what the last one left
    if plain_name(world.get_map().name) != plain_name(drive.map):
        raise RuntimeError(f"the server has {world.get_map().name}, not {drive.map}")
    world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    before, settings, traffic = world.get_settings(), world.get_settings(), client.get_trafficmanager()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, STEP_S
    actors, controllers = [], []
    try:
        world.apply_settings(settings)
        traffic.set_synchronous_mode(True)
        traffic.set_random_device_seed(drive.place_seed)
        world.set_pedestrians_seed(drive.place_seed)
        set_weather(carla, world, drive)
        ego, kinds, used = _populate(carla, world, traffic, drive, barred, rig.camera.to_ego[2][3], actors, controllers, start)
        sensors = _cameras(carla, world, rig, ego, actors)
        return _drive(world, ego, sensors, kinds, used, drive, rig, folder, pictures, made_by, start)
    finally:
        try:
            for controller in controllers:
                controller.stop()
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in (*controllers, *reversed(actors))], True)
        finally:
            traffic.set_synchronous_mode(False)
            world.apply_settings(before)  # else the server waits for ticks for ever


def _populate(carla, world, traffic, drive: Drive, barred: set[str], camera_z: float, actors: list, controllers: list, start: int = 0) -> tuple:
    rng, library = random.Random(drive.place_seed), world.get_blueprint_library()
    choice: dict[str, list] = {"Car": [], "Pedestrian": [], "Cyclist": []}
    for blueprint in sorted(library, key=lambda b: b.id):
        if (kind := kind_of(blueprint)) and blueprint.id not in barred:
            choice[kind].append(blueprint)
    if empty := [k for k, v in choice.items() if not v]:
        raise RuntimeError(f"no blueprints left for {empty}")
    places = world.get_map().get_spawn_points()
    rng.shuffle(places)
    places = places[start:] + places[:start]
    used, kinds = set(), {}

    def spawn(blueprint, where, kind: str):
        actor = world.try_spawn_actor(blueprint, where)
        if actor is not None:
            actors.append(actor)
            used.add(blueprint.id)
            kinds[actor.id % 65536] = kind
        return actor

    for blueprint in rng.sample(choice["Car"], len(choice["Car"])):
        role = blueprint.get_attribute("role_name").as_str()
        blueprint.set_attribute("role_name", "hero")  # the traffic manager removes any other vehicle that stands too long
        ego = spawn(blueprint, places[0], "Car")
        blueprint.set_attribute("role_name", role)  # other vehicles are made from it too
        if ego is None:
            continue
        if ego.bounding_box.location.z + ego.bounding_box.extent.z < camera_z:
            break
        actors.remove(ego)  # the camera would be inside
        used.remove(blueprint.id)
        del kinds[ego.id % 65536]
        ego.destroy()
        world.tick()  # its place is free only after this
    else:
        raise RuntimeError(f"{drive.name}: no vehicle that is lower than the camera, or no room for it")
    vehicles = [ego]
    for where in places[1 : drive.vehicles + 1]:  # a map may have fewer places than wanted
        kind = "Cyclist" if rng.random() < BICYCLES else "Car"
        if (actor := spawn(rng.choice(choice[kind]), where, kind)) is not None:
            vehicles.append(actor)
    world.tick()
    for actor in vehicles:
        actor.set_autopilot(True, traffic.get_port())
        if kinds[actor.id % 65536] == "Car":
            traffic.update_vehicle_lights(actor, True)
    controller = library.find("controller.ai.walker")
    for _ in range(drive.walkers):
        if (place := world.get_random_location_from_navigation()) is None:
            continue
        walker = spawn(rng.choice(choice["Pedestrian"]), carla.Transform(place + carla.Location(z=1)), "Pedestrian")
        if walker is not None:
            controllers.append(world.spawn_actor(controller, carla.Transform(), attach_to=walker))
    world.tick()  # the walkers must be there before they are told to go
    for c in controllers:
        c.start()
        if (target := world.get_random_location_from_navigation()) is not None:
            c.go_to_location(target)
        c.set_max_speed(rng.uniform(0.8, 2.0))
    if len(kinds) != len(actors):
        raise RuntimeError("two road users have the same number in the instance picture")
    return ego, kinds, used


def _cameras(carla, world, rig: Rig, ego, actors: list) -> dict[str, queue.Queue]:
    camera, library = rig.camera, world.get_blueprint_library()
    fov = 2 * math.degrees(math.atan(camera.width / (2 * camera.intrinsic[0][0])))
    x, y, z = (row[3] for row in camera.to_ego[:3])
    sensors = {}
    for name, kind, more in (("rgb", "rgb", {"motion_blur_intensity": 0}), ("objects", "instance_segmentation", {})):
        blueprint = library.find(f"sensor.camera.{kind}")
        for key, value in {"image_size_x": camera.width, "image_size_y": camera.height, "fov": fov, "sensor_tick": 0, **more}.items():
            blueprint.set_attribute(key, str(value))
        sensor = world.spawn_actor(blueprint, carla.Transform(carla.Location(x, -y, z)), attach_to=ego)
        actors.append(sensor)
        sensors[name] = queue.Queue()
        sensor.listen(sensors[name].put)
    return sensors


def _drive(world, ego, sensors: dict[str, queue.Queue], kinds: dict[int, str], used: set[str], drive: Drive, rig: Rig, folder: Path,
           pictures: int, made_by: dict[str, str], start: int) -> dict[str, int]:
    others = {n: k for n, k in kinds.items() if n != ego.id % 65536}  # its own bonnet is no car on the road
    count, last, waited, standing = dict.fromkeys(YOLO_CLASSES, 0), None, 0, 0
    for _ in range(round(WARM_UP_S / STEP_S)):
        _tick(world, sensors)
    road = world.get_map()
    for i in range(pictures):
        while True:
            data, waited = _tick(world, sensors), waited + 1
            at = ego.get_location()
            if last is None or at.distance(last) >= APART_M or waited >= round(LONGEST_WAIT_S / STEP_S):
                break
        if (off := at.distance(road.get_waypoint(at).transform.location)) > OFF_ROAD_M:
            raise BadDrive(f"the vehicle is {off:.0f} m from its lane at picture {i}")
        standing = standing + 1 if last is not None and at.distance(last) < APART_M else 0
        if standing > MOST_STANDING:
            raise BadDrive(f"the vehicle does not move any more at picture {i}")
        last, waited = at, 0
        lines = label_lines(road_users(data["objects"].raw_data, rig.camera.height, rig.camera.width), others)
        data["rgb"].save_to_disk(str(folder / "rgb" / f"{i:04d}.png"))
        (folder / "labels" / f"{i:04d}.txt").write_text("\n".join(lines))
        for line in lines:
            count[YOLO_CLASSES[int(line.split()[0])]] += 1
    (folder / "metadata.json").write_text(json.dumps({
        "drive": drive.model_dump(), "made_by": made_by, "ego": ego.type_id, "blueprints": sorted(used), "pictures": pictures, "labels": count,
        "road_users": len(kinds), "start": start, "size": [rig.camera.width, rig.camera.height]}, indent=1) + "\n")
    return count


def _tick(world, sensors: dict[str, queue.Queue]) -> dict:
    number = world.tick()
    return {name: _of_frame(q, number) for name, q in sensors.items()}


if __name__ == "__main__":
    raise SystemExit(main())
