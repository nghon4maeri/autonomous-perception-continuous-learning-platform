"""scripts/record_carla_drives.py against a stand-in for the CARLA server, and scripts/train_sim_to_real.py without a GPU."""

import json
import math
import os
import queue
import signal
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from scripts import record_carla_drives as rec
from scripts import train_sim_to_real as s2r
from src.perception.domain.randomizer import DomainRandomizer, Recording
from src.platform.fusion.rig import Rig

RIG = Rig.load(rec.REPO_ROOT / "configs/fusion/carla_ego.yaml")
CAR, PERSON = 14, 12
MADE_BY = {"recorder_sha256": "x", "carla": "0.9.16"}


class Place:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __add__(self, other):
        return Place(self.x + other.x, self.y + other.y, self.z + other.z)

    def distance(self, other):
        return math.dist((self.x, self.y, self.z), (other.x, other.y, other.z))


class Blueprint:
    def __init__(self, id, base_type=None):
        self.id, self.base_type, self.set = id, base_type, {}

    def has_attribute(self, name):
        return name == "base_type" and self.base_type is not None

    def get_attribute(self, name):  # str() of a real one gives a description, not the value
        value = self.base_type if name == "base_type" else self.set.get(name, "autopilot")
        return SimpleNamespace(as_str=lambda: value)

    def set_attribute(self, name, value):
        self.set[name] = value


class Library(list):
    def find(self, id):
        return next((b for b in self if b.id == id), Blueprint(id))


class Actor:
    def __init__(self, world, number, blueprint):
        self.world, self.id, self.blueprint, self.type_id, self.listener, self.log = world, number, blueprint, blueprint.id, None, []
        self.role = blueprint.set.get("role_name")
        top = 1.2 if blueprint.base_type == "van" else 0.7
        self.bounding_box = SimpleNamespace(location=Place(z=top), extent=Place(z=top))

    def destroy(self):
        self.world.actors.remove(self)

    def listen(self, call):
        self.listener = call

    def get_location(self):
        return Place(x=self.world.frame * self.world.metres_per_tick)

    def __getattr__(self, name):
        return lambda *a: self.log.append((name, *a))


class World:
    """Moves nothing by itself. The instance camera always shows the first other car, the first walker and a wall."""

    metres_per_tick, off_road, tries, made = 1.0, 0.0, 0, 0

    def __init__(self, map_name):
        self.name, self.frame, self.actors, self.settings, self.layers_off = map_name, 0, [], SimpleNamespace(synchronous_mode=False), []
        self.library = Library([
            Blueprint("vehicle.tesla.model3", "car"), Blueprint("vehicle.new.car", "car"), Blueprint("vehicle.new.van", "van"),
            Blueprint("vehicle.new.truck", "truck"), Blueprint("vehicle.new.motorcycle", "motorcycle"), Blueprint("vehicle.new.bike", "bicycle"),
            Blueprint("walker.pedestrian.0001"), Blueprint("walker.pedestrian.0030"), Blueprint("static.prop.bin")])

    def get_map(self):
        return SimpleNamespace(name=f"Carla/Maps/{self.name}", get_spawn_points=lambda: [Place(x=i) for i in range(60)],
                               get_waypoint=lambda at: SimpleNamespace(transform=SimpleNamespace(location=at + Place(y=self.off_road))))

    def get_settings(self):
        return SimpleNamespace(**vars(self.settings))

    def apply_settings(self, settings):
        self.settings = settings

    def get_blueprint_library(self):
        return self.library

    def spawn_actor(self, blueprint, where, attach_to=None):
        self.made += 1
        self.actors.append(Actor(self, 99 + self.made, blueprint))
        return self.actors[-1]

    def try_spawn_actor(self, blueprint, where):
        self.tries += 1
        return None if self.tries == 5 else self.spawn_actor(blueprint, where)  # one place is taken

    def get_random_location_from_navigation(self):
        return Place()

    def unload_map_layer(self, layer):
        self.layers_off.append(layer)

    def set_weather(self, weather):
        self.weather = weather

    def set_pedestrians_seed(self, seed):
        self.pedestrian_seed = seed

    def tick(self):
        self.frame += 1
        for a in self.actors:
            if a.listener:
                a.listener(SimpleNamespace(frame=self.frame, raw_data=self.picture(), save_to_disk=self.save))
        return self.frame

    def picture(self):
        height, width = RIG.camera.height, RIG.camera.width
        out = np.zeros((height, width, 4), np.uint8)
        ego, car = [a for a in self.actors if a.blueprint.base_type in ("car", "van")][:2]
        walker = next(a for a in self.actors if a.type_id.startswith("walker."))
        for actor, tag, (y0, y1, x0, x1) in ((car, CAR, (100, 200, 50, 250)), (walker, PERSON, (100, 180, 400, 430)), (ego, CAR, (350, 375, 0, 1242)),
                                             (car, 3, (0, 50, 0, 1242))):  # a house with the number of the car
            out[y0:y1, x0:x1] = [actor.id // 256, actor.id % 256, tag, 255]
        return out.tobytes()

    def save(self, path):
        cv2.imwrite(path, np.full((RIG.camera.height, RIG.camera.width, 3), 90, np.uint8))


class Client:
    def __init__(self, *_):
        self.worlds, self.destroyed, self.sync, self.seeds = [], [], [], []

    def set_timeout(self, seconds):
        pass

    def get_server_version(self):
        return "0.9.16"

    def load_world(self, name):
        self.worlds.append(World(name))
        return self.worlds[-1]

    def get_trafficmanager(self):
        return SimpleNamespace(set_synchronous_mode=self.sync.append, set_random_device_seed=self.seeds.append, get_port=lambda: 8000,
                               update_vehicle_lights=lambda actor, on: None)

    def apply_batch_sync(self, commands, tick):
        self.destroyed += commands


CARLA = SimpleNamespace(
    Client=Client, Location=Place, Transform=lambda place=None: place, MapLayer=SimpleNamespace(ParkedVehicles="parked"),
    WeatherParameters=lambda **values: values, command=SimpleNamespace(DestroyActor=lambda actor: actor.id))


@pytest.fixture
def small(tmp_path, monkeypatch):
    """The real settings with 4 drives of 3 pictures."""
    raw = yaml.safe_load(rec.SETTINGS.read_text())
    raw["recording"] |= {"drives_per_map": 1, "pictures_per_drive": 3}
    file = tmp_path / "settings.yaml"
    file.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(rec, "SETTINGS", file)
    monkeypatch.setattr(s2r, "SETTINGS", file)
    monkeypatch.setitem(__import__("sys").modules, "carla", CARLA)
    monkeypatch.setattr(rec.signal, "signal", lambda *_: None)
    return tmp_path


@pytest.fixture
def one(small):
    client, drive = Client(), DomainRandomizer(Recording.load(rec.SETTINGS)).plan("randomized")[0]
    count = rec.record(CARLA, client, drive, RIG, small / "d", 3, {"vehicle.tesla.model3", "walker.pedestrian.0001"}, MADE_BY)
    return client, client.worlds[0], drive, small / "d", count


def test_boxes_are_those_of_the_visible_road_users(one):
    _, _, _, folder, count = one
    lines = [[float(v) for v in line.split()] for line in (folder / "labels" / "0002.txt").read_text().splitlines()]
    car, person = ([0, 150 / 1242, 150 / 375, 200 / 1242, 100 / 375], [1, 415 / 1242, 140 / 375, 30 / 1242, 80 / 375])
    assert lines == [pytest.approx(car, abs=1e-5), pytest.approx(person, abs=1e-5)]  # not the house, not the own bonnet
    assert count == {"Car": 3, "Pedestrian": 3, "Cyclist": 0}
    assert len(list((folder / "rgb").glob("*.png"))) == 3


def test_only_road_users_with_a_label_and_not_those_of_the_gate_are_used(one):
    _, world, drive, folder, _ = one
    metadata = json.loads((folder / "metadata.json").read_text())
    assert set(metadata["blueprints"]) <= {"vehicle.new.car", "vehicle.new.van", "vehicle.new.bike", "walker.pedestrian.0030"}
    assert metadata["drive"]["name"] == drive.name and world.weather == drive.weather and world.layers_off == ["parked"]


def test_the_server_is_put_back_in_order(one):
    client, world, drive, _, _ = one
    assert not world.settings.synchronous_mode and client.sync == [True, False]
    assert sorted(client.destroyed) == sorted(a.id for a in world.actors)
    assert client.seeds == [drive.place_seed] == [world.pedestrian_seed]


def test_a_standing_vehicle_does_not_stop_the_recording(small, monkeypatch):
    monkeypatch.setattr(World, "metres_per_tick", 0.0)
    client, drive = Client(), DomainRandomizer(Recording.load(rec.SETTINGS)).plan("plain")[0]
    rec.record(CARLA, client, drive, RIG, small / "d", 3, {"vehicle.new.van"}, MADE_BY)
    ticks = client.worlds[0].frame
    assert ticks == 2 + rec.WARM_UP_S / rec.STEP_S + 1 + 2 * rec.LONGEST_WAIT_S / rec.STEP_S


def test_the_camera_is_never_inside_a_van(small):
    drives = DomainRandomizer(Recording.load(rec.SETTINGS)).plan("plain")
    destroyed = 0
    for drive in drives:
        client = Client()
        rec.record(CARLA, client, drive, RIG, small / drive.name, 3, {"vehicle.tesla.model3"}, MADE_BY)
        assert json.loads((small / drive.name / "metadata.json").read_text())["ego"] == "vehicle.new.car"
        destroyed += client.worlds[0].actors[0].id - 100
    assert destroyed > 0  # a van was tried first at least once
    with pytest.raises(RuntimeError, match="lower than the camera"):
        rec.record(CARLA, Client(), drives[0], RIG, small / "none", 3, {"vehicle.tesla.model3", "vehicle.new.car"}, MADE_BY)


def test_drives_of_two_recorders_are_not_mixed(small, monkeypatch):
    record_all(small / "drives", "plain")
    monkeypatch.setattr(rec, "recorder_hash", lambda rig: "changed")
    with pytest.raises(ValueError, match="another recorder"):
        record_all(small / "drives", "randomized")
    file = next((small / "drives").glob("*/metadata.json"))
    file.write_text(json.dumps(json.loads(file.read_text()) | {"made_by": {"carla": "0.9.15"}}))
    with pytest.raises(ValueError, match="one recorder"):
        s2r.pack(small / "drives", "plain", small / "in")


def test_a_failure_while_the_server_is_set_up_leaves_it_in_order(small, monkeypatch):
    monkeypatch.setattr(World, "set_weather", lambda *_: 1 / 0)
    client, drive = Client(), DomainRandomizer(Recording.load(rec.SETTINGS)).plan("plain")[0]
    with pytest.raises(ZeroDivisionError):
        rec.record(CARLA, client, drive, RIG, small / "d", 3, set(), MADE_BY)
    assert not client.worlds[0].settings.synchronous_mode and client.sync == [True, False]


def test_a_vehicle_that_left_the_road_gives_no_drive(small, monkeypatch):
    monkeypatch.setattr(World, "off_road", 9.0)
    with pytest.raises(rec.BadDrive, match="9 m from its lane"):
        record_all(small / "drives", "plain")
    assert not [d for d in (small / "drives").iterdir() if not d.name.endswith(".partial")]


def test_the_server_is_started_again_after_a_failure(small, monkeypatch):
    ready = small / "ready"
    load = Client.load_world

    def load_world(self, name):
        if not ready.exists():
            raise RuntimeError("time-out")
        return load(self, name)

    monkeypatch.setattr(Client, "load_world", load_world)
    with pytest.raises(RuntimeError, match="time-out"):
        record_all(small / "drives", "plain")
    assert rec.main(["--arm", "plain", "--out", str(small / "drives"), "--restart", f"touch {ready}"]) == 0
    assert len(list((small / "drives").iterdir())) == 4


def test_a_new_client_is_made_until_the_server_answers(monkeypatch):
    made = []

    class Late(Client):
        def __init__(self, *_):
            super().__init__()
            made.append(self)
            self.late = len(made) < 3

        def get_server_version(self):
            if self.late:
                raise RuntimeError("time-out")
            return "0.9.16"

    monkeypatch.setattr(rec.time, "sleep", lambda s: None)
    assert rec._connect(SimpleNamespace(Client=Late), 2000) is made[2]
    monkeypatch.setattr(rec, "START_TRIES", 1)
    made.clear()
    with pytest.raises(RuntimeError, match="time-out"):
        rec._connect(SimpleNamespace(Client=Late), 2000)


def test_only_the_recording_vehicle_is_kept_when_it_stands(one):
    _, world, _, _, _ = one
    roles = [a.role for a in world.actors if a.type_id.startswith("vehicle.")]
    assert roles[0] == "hero" and "hero" not in roles[1:] and len(roles) > 1  # the first one carries the camera


def test_a_bad_drive_starts_at_another_place(small, monkeypatch):
    drive = rec._drive

    def bad_at_the_first_two(world, ego, *rest):
        if rest[-1] < 2:
            raise rec.BadDrive("stuck")
        return drive(world, ego, *rest)

    monkeypatch.setattr(rec, "_drive", bad_at_the_first_two)
    record_all(small / "drives", "plain")
    assert {json.loads(m.read_text())["start"] for m in rec.finished(small / "drives")} == {2}


def test_a_vehicle_that_never_moves_gives_no_drive(small, monkeypatch):
    monkeypatch.setattr(World, "metres_per_tick", 0.0)
    drive = DomainRandomizer(Recording.load(rec.SETTINGS)).plan("plain")[0]
    with pytest.raises(rec.BadDrive, match="does not move"):
        rec.record(CARLA, Client(), drive, RIG, small / "d", rec.MOST_STANDING + 2, {"vehicle.new.van"}, MADE_BY)


def _hangs():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(60)


def _no_picture():
    raise queue.Empty


def test_a_process_that_hangs_or_dies_is_a_failure_that_can_be_tried_again(monkeypatch):
    monkeypatch.setattr(rec, "DRIVE_S", 0.3)
    monkeypatch.setattr(rec, "CLEAN_UP_S", 0.3)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        rec.alone(_hangs)
    assert time.monotonic() - began < 10
    monkeypatch.setattr(rec, "DRIVE_S", 10)
    with pytest.raises(RuntimeError, match="without an answer"):
        rec.alone(os._exit, 139)
    with pytest.raises(queue.Empty):
        rec.alone(_no_picture)


def test_the_tries_end(small, monkeypatch):
    calls = small / "calls"
    monkeypatch.setattr(Client, "load_world", lambda self, name: (_ for _ in ()).throw(queue.Empty))
    with pytest.raises(queue.Empty):
        rec.main(["--arm", "plain", "--out", str(small / "drives"), "--restart", f"sh -c 'echo x >> {calls}'"])
    assert calls.read_text().count("x") == rec.TRIES - 1


def test_small_and_unknown_objects_get_no_label():
    seen = np.zeros((100, 100), int)
    seen[0:11, 0:5], seen[20:28, 0:5], seen[40:90, 0:5] = 1, 2, 3
    assert [line.split()[0] for line in rec.label_lines(seen, {1: "Pedestrian", 2: "Car"})] == ["0"]


def record_all(out: Path, arm: str) -> None:
    assert rec.main(["--arm", arm, "--out", str(out)]) == 0


def test_a_second_call_goes_on_where_the_first_one_stopped(small, capsys):
    assert rec.main(["--arm", "plain", "--out", str(small / "drives"), "--only", "1"]) == 0
    record_all(small / "drives", "plain")
    assert capsys.readouterr().out.count('"drive"') == 4 and len(list((small / "drives").iterdir())) == 4


def test_a_map_of_the_gate_is_refused_before_anything_is_recorded(small):
    raw = yaml.safe_load(rec.SETTINGS.read_text())
    raw["recording"]["maps"].append("Town05_Opt")
    rec.SETTINGS.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Town05"):
        rec.main(["--arm", "plain", "--out", str(small / "drives")])
    assert not (small / "drives").exists()


def test_what_is_packed_comes_out_again(small):
    record_all(small / "drives", "randomized")
    content = s2r.pack(small / "drives", "randomized", small / "in")
    assert content == {"pictures": 12, "Car": 12, "Pedestrian": 12, "Cyclist": 0}
    count, first, made_by = s2r.unpack(small / "in" / "carla_randomized.tar", "randomized", small / "yolo")
    pictures = sorted((small / "yolo/images/train").iterdir())
    assert count == len(pictures) == 12 and cv2.imread(str(pictures[0])).shape == (375, 1242, 3)
    assert [p.stem for p in pictures] == sorted(p.stem for p in (small / "yolo/labels/train").iterdir())
    assert made_by["carla"] == "0.9.16"
    with pytest.raises(FileExistsError):
        s2r.pack(small / "drives", "randomized", small / "in")
    s2r.pack(small / "drives", "randomized", small / "again")
    assert s2r.sha256(small / "again/carla_randomized.tar") == s2r.sha256(small / "in/carla_randomized.tar") and len(first) == 16
    label = next((small / "drives").glob("*/labels/0000.txt"))
    label.write_text("")
    s2r.pack(small / "drives", "randomized", small / "changed")
    assert s2r.unpack(small / "changed/carla_randomized.tar", "randomized", small / "yolo2")[1] != first
    with pytest.raises(ValueError, match="other settings"):
        s2r.unpack(small / "in" / "carla_randomized.tar", "plain", small / "no")


def test_packing_stops_at_a_missing_picture_and_at_a_person_of_the_gate(small):
    record_all(small / "drives", "plain")
    drive = sorted((small / "drives").iterdir())[0]
    (drive / "rgb" / "0001.png").rename(small / "kept.png")
    with pytest.raises(ValueError, match="no picture 1"):
        s2r.pack(small / "drives", "plain", small / "in")
    (small / "kept.png").rename(drive / "rgb" / "0001.png")
    metadata = json.loads((drive / "metadata.json").read_text())
    (drive / "metadata.json").write_text(json.dumps(metadata | {"blueprints": ["walker.pedestrian.0001"]}))
    with pytest.raises(ValueError, match="gate"):
        s2r.pack(small / "drives", "plain", small / "in")
    assert not (small / "in" / "carla_plain.tar").exists()


def test_training_refuses_an_archive_with_a_person_of_the_gate(small):
    record_all(small / "drives", "plain")
    s2r.pack(small / "drives", "plain", small / "in")
    with tarfile.open(small / "in/carla_plain.tar") as tar:
        tar.extractall(small / "x", filter="data")
    plan = json.loads((small / "x/plan.json").read_text())
    (small / "x/plan.json").write_text(json.dumps(plan | {"blueprints": ["vehicle.audi.a2"]}))
    with tarfile.open(small / "bad.tar", "w") as tar:
        for name in ("images", "labels", "plan.json"):
            tar.add(small / "x" / name, name)
    with pytest.raises(ValueError, match="vehicle.audi.a2"):
        s2r.unpack(small / "bad.tar", "plain", small / "yolo")


def test_arms_and_seeds_are_those_of_the_settings(tmp_path):
    for arm, seed in (("carla_real", 42), ("carla", 44)):
        with pytest.raises(ValueError, match="has no training"):
            s2r.train(tmp_path, arm, seed, "w", tmp_path, None)


@pytest.mark.parametrize(("arm", "source", "dataset", "count"), [("carla", "carla", "carla", 12), ("carla_dr_real", "real", "kitti", 12 + 5 + 2)])
def test_each_arm_learns_from_its_pictures_and_is_scored_on_real_ones(small, monkeypatch, arm, source, dataset, count):
    record_all(small / "drives", "plain" if arm == "carla" else "randomized")
    s2r.pack(small / "drives", "plain" if arm == "carla" else "randomized", small / "in")
    (small / "in" / s2r.sel.LABELS).write_bytes(b"labels")
    (small / "in" / s2r.sel.PICKS).write_text(json.dumps({"people": ["a-1", "b-1"]}))
    raw = yaml.safe_load(s2r.SETTINGS.read_text())
    s2r.SETTINGS.write_text(yaml.safe_dump(raw | {"picks_sha256": s2r.sha256(small / "in" / s2r.sel.PICKS)}))
    monkeypatch.setattr(s2r.kf, "load", lambda path: {"train": {"a-1": None, "b-1": None}, "val": {"c-1": None}})
    monkeypatch.setattr(s2r, "resolve_dataset_root", lambda name: small / "kitti")
    monkeypatch.setattr(s2r.sel, "picture_root", lambda: small)
    monkeypatch.setattr(s2r, "split_hashes", lambda *a: ("t", "v", {"train": 5, "val": 7}))

    def dataset_of(kitti, yolo, *_):
        for i in range(5):
            for kind, end in (("images", "png"), ("labels", "txt")):
                (yolo / kind / "train").mkdir(parents=True, exist_ok=True)
                (yolo / kind / "train" / f"{i}.{end}").touch()
        return yolo / "dataset.yaml", False

    def write(frames, names, pictures, images, labels, prefix):
        images.mkdir(parents=True, exist_ok=True)
        for n in names:
            (images / f"{prefix}{n}.jpg").touch()

    monkeypatch.setattr(s2r, "ensure_dataset", dataset_of)
    monkeypatch.setattr(s2r.sel, "write_labels", write)
    monkeypatch.setattr(s2r, "resolve_weights", lambda *a: None)
    seen, scored = {}, []

    class Trainer:
        def __init__(self, **_):
            pass

        def train(self, dataset_yaml, **kwargs):
            seen.update(kwargs, pictures=len(list(Path(yaml.safe_load(dataset_yaml.read_text())["train"]).iterdir())))
            return SimpleNamespace(save_dir=small / "run", run_id="r")

    def score(weights, target, imgsz, work):
        scored.append(target.parent.name)
        pictures = 1 if target.parent.name == "bdd100k" else 7
        return {"mAP50": 0.5}, SimpleNamespace(stats=SimpleNamespace(images=range(pictures), save=lambda p: None))

    monkeypatch.setattr(s2r, "YOLOTrainer", Trainer)
    monkeypatch.setattr(s2r.sel, "score", score)
    monkeypatch.setattr(s2r.sel, "check_used", lambda cache, expected: seen.update(expected=expected, cache=cache))
    logged = {}
    monkeypatch.setattr(s2r, "mlflow", SimpleNamespace(
        start_run=lambda run_id: __import__("contextlib").nullcontext(), log_artifact=lambda p: None, log_metrics=logged.update))
    assert s2r.train(small / "in", arm, 42, "w", small / "work", None) == "r"
    assert seen["pictures"] == seen["expected"] == count and seen["cache"].parent.parent.name == ("carla" if arm == "carla" else "yolo")
    assert (seen["source"], seen["dataset"], seen["val_split_hash"]) == (source, dataset, "v")
    assert (seen["split_hash"] == "t") == (source == "real") and len(seen["data_params"]["carla_sha256"]) == 64
    if arm == "carla_dr_real":
        (small / "in" / s2r.sel.PICKS).write_text(json.dumps({"people": ["a-1"]}))
        with pytest.raises(ValueError, match="baseline learned"):
            s2r.train(small / "in", arm, 42, "w", small / "work2", None)
    assert scored == ["bdd100k", "yolo"] and logged == {"last_bdd100k_mAP50": 0.5, "last_kitti_mAP50": 0.5}
