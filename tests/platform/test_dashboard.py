"""The dashboard only shows what the data sets and MLflow say, to this machine only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from datasets.adapters.bdd100k import keyframes as kf
from src.platform.dashboard import sources
from src.platform.dashboard.app import create_app
from tests.helpers import write_kitti_tracking_seq

LEARNED = {"Car": "Car", "Van": "Car", "Pedestrian": "Pedestrian"}
LIMITS = {"min_precision": 0.8, "min_covered": 0.8, "epochs": 50}
QUALITY = {"Car": {"precision": 0.9, "recall": 0.8, "covered": 0.85}}
LOG = [{"ref": f"tracking/training/0000/{i:06d}", "score": s} for i, s in enumerate((0.2, 0.9, 0.5))]
LOG[1]["signals"] = {"camera_lidar": 0.9}
ARTIFACTS = {
    ("gate-1", "gate.json"): {"decision": "rejected", "reasons": ["CARLA scenario: not_run"], "pairs": [], "interval_pp": None, "split": "val"},
    ("teacher-1", "teacher.json"): {"model": "yolo11l", "quality": QUALITY},
    ("teacher-old", "teacher.json"): {"model": "yolo11m", "quality": {"Car": {"precision": 0.9, "recall": 0.8}}},
    ("pick-1", "content.json"): {"instability": {"pictures": 61, "night": 1}},
    ("pick-1", "picks.json"): {"instability": ["b-2", *(f"a-{i}" for i in range(60))]},
    ("log-1", "flywheel_manifest.json"): {"frames": LOG},
}  # fmt: skip
RUNS = {
    (sources.GATE_EXPERIMENT, "gate"): ["gate-1", "gate-archived", "gate-fixture"],
    (sources.TEACHER_EXPERIMENT, "teacher"): ["teacher-1", "teacher-old"],
    (sources.SELECTION_EXPERIMENT, "select"): ["pick-archived", "pick-1"],
    (sources.FLYWHEEL_EXPERIMENT, "select"): ["log-1"],
}


# Camera: X right, Y down, Z forward. LiDAR (= ego): X forward, Y left, Z up, at the same place.
CALIB = """P2: 700 0 32 0 0 700 24 0 0 0 1 0
R_rect 1 0 0 0 1 0 0 0 1
Tr_velo_cam 0 -1 0 0 0 0 -1 0 1 0 0 0
"""
# height width length, then the middle of the bottom: 2 m to the left, 1.5 m below the camera, 10 m ahead
LABELS = """1 7 Car 0 0 0 5 5 20 20 1.5 1.6 4 -2 1.5 10 -1.5708
1 -1 DontCare -1 -1 -10 1 1 2 2 -1 -1 -1 -1000 -1000 -1000 -10
"""


class FakeClient:
    down = False

    def get_experiment_by_name(self, name):
        if self.down:
            raise ConnectionError("http://user:secret@mlflow:5000 refused")
        return SimpleNamespace(experiment_id=name)

    def search_runs(self, ids, filter_string, order_by, max_results):
        step = filter_string.split("'")[1]
        assert "FINISHED" in filter_string
        tags = lambda r: {"source": "fixture" if "fixture" in r else "real", "archived": str("archived" in r).lower()}  # noqa: E731
        found = RUNS.get((ids[0], step), [])
        return [SimpleNamespace(info=SimpleNamespace(run_id=r, start_time=1), data=SimpleNamespace(tags=tags(r))) for r in found][:max_results]


def load_arrays(_run, name):
    names = np.array(["b-2", *(f"a-{i}" for i in range(60))])
    n = len(names)
    return {"names": names, "instability": np.linspace(1, 0, n), "novelty": np.full(n, np.nan), "brightness": np.full(n, 30.0)}


@pytest.fixture()
def world(tmp_path):
    tracking = tmp_path / "kitti" / "tracking"
    write_kitti_tracking_seq(tracking, "0000", 3)
    write_kitti_tracking_seq(tracking, "0017", 2)
    for folder, text in (("calib", CALIB), ("label_02", LABELS)):
        (tracking / "training" / folder).mkdir(parents=True, exist_ok=True)
        (tracking / "training" / folder / "0000.txt").write_text(text)
    picture = tmp_path / "bdd100k" / "images" / "train" / "b-2.jpg"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"jpeg")
    (picture.parent / "unlisted.jpg").write_bytes(b"secret")
    (tmp_path / "secret.jpg").write_bytes(b"secret")
    labels = tmp_path / "keyframes.json.gz"
    night = kf.Keyframe("clear", "night", (("Car", (0, 0, 9, 9)), ("Car", (1, 1, 9, 9))))
    day = kf.Keyframe("rainy", "daytime", (("Pedestrian", (0, 0, 9, 9)),))
    kf.save({"train": {"b-2": night, "a-0": day}, "val": {"b-9": night}}, labels)
    client = FakeClient()
    datasets = sources.Datasets(tmp_path, labels, learned=LEARNED)
    experiments = sources.Experiments(client, lambda run, name: ARTIFACTS[run, name], load_arrays, LIMITS)
    app = create_app(datasets, experiments)
    return SimpleNamespace(datasets=datasets, mlflow=client, get=TestClient(app, base_url="http://localhost", raise_server_exceptions=False).get)


def test_a_frame_has_boxes_in_the_ego_frame(world):
    body = world.get("/api/frames/0000/1").json()
    assert (body["split"], body["frame"], body["count"], body["detections"]) == ("train", "000001", 3, None)
    (car,) = body["objects"]  # DontCare is left out
    assert (car["track_id"], car["class"], car["box"]) == ("7", "Car", [5, 5, 20, 20])
    box = car["box3d"]
    assert box["coordinate_frame"] == "ego"
    assert [box[k] for k in ("x", "y", "z", "length", "width", "height")] == pytest.approx([10, 2, -0.75, 4, 1.6, 1.5], abs=1e-3)
    assert box["yaw"] == pytest.approx(0, abs=1e-3)  # it drives away from the camera


def test_the_model_sees_the_picture_of_the_frame(world):
    seen = []
    world.datasets.detect = lambda path: seen.append(path) or [SimpleNamespace(class_name="Car", confidence=0.5, bbox=(1, 2, 3, 4))]
    assert world.get("/api/frames/0017/1").json()["detections"] is None and not seen  # it costs time, so only when asked
    assert world.get("/api/frames/0017/1?model=true").json()["detections"] == [{"class": "Car", "confidence": 0.5, "box": [1, 2, 3, 4], "right": False}]
    assert seen[0].name == "000001.png" and seen[0].parent.name == "0017"


def test_the_labels_are_compared_with_the_model(world):
    found = [("Car", 0.9, (5, 5, 20, 20)), ("Car", 0.8, (5, 5, 20, 19)), ("Car", 0.7, (1, 1, 2, 2)), ("Pedestrian", 0.6, (5, 5, 20, 20))]
    world.datasets.detect = lambda _path: [SimpleNamespace(class_name=c, confidence=p, bbox=b) for c, p, b in found]
    body = world.get("/api/frames/0000/1?model=true").json()
    assert body["objects"][0]["found"] is True
    # right, a second box on the same car, on a DontCare area, the wrong class
    assert [d["right"] for d in body["detections"]] == [True, False, None, False]
    assert "found" not in world.get("/api/frames/0000/1").json()["objects"][0]


@pytest.mark.parametrize(("labels", "found", "expected"), [
    ([("Van", (0, 0, 10, 10))], [("Car", 0.5, (0, 0, 10, 10))], ([True], [True])),  # the model learned vans as cars
    ([("Truck", (0, 0, 10, 10))], [("Car", 0.5, (0, 0, 10, 10))], ([None], [None])),  # it never learned trucks
    ([("Car", (0, 0, 10, 10))], [("Car", 0.5, (0, 0, 10, 4))], ([False], [False])),  # not the same object
    ([("Car", (0, 0, 10, 10))], [("Car", 0.3, (0, 0, 10, 10)), ("Car", 0.9, (0, 0, 10, 8))], ([True], [False, True])),  # the surer box first
    ([], [], ([], [])),
])  # fmt: skip
def test_compare(labels, found, expected):
    assert sources.compare(labels, found, LEARNED) == expected


def test_a_sequence_says_when_and_how_far_each_object_is(world):
    body = world.get("/api/sequences/0000").json()
    assert (body["split"], body["count"]) == ("train", 3)
    assert body["tracks"] == [{"track_id": "7", "class": "Car", "frames": [1], "distance": [10.2]}]


def test_the_page_has_the_words_not_the_server(world):
    """It speaks two languages, so an answer in one of them would stay in that one."""
    texts = [world.get(p).text for p in ("/api/overview", "/api/datasets", "/api/queues", "/api/frames/0000/1")]
    assert all(t.isascii() and "\\u" not in t for t in texts)


@pytest.mark.parametrize("path", [
    "/api/frames/0000/3", "/api/frames/0000/-1", "/api/frames/..%2F0000/0", "/api/frames/9999/0", "/api/sequences/9999", "/api/sequences/..%2F0000", "/api/queues/bdd100k/nothing",
    "/api/pictures/bdd100k/..%2F..%2F..%2Fsecret", "/api/pictures/bdd100k/unlisted", "/api/pictures/bdd100k/a-0", "/api/pictures/bdd100k/b-9", "/api/nothing",
    "/api/queues/bdd100k/instability?start=-1", "/api/queues/bdd100k/instability?limit=0", "/api/queues/bdd100k/instability?limit=61",
])  # fmt: skip
def test_what_is_not_in_a_list_does_not_exist(world, path):
    answer = world.get(path)
    assert answer.status_code == 404 and "secret" not in answer.text.replace("..%2Fsecret", "").replace("../secret", "")


def test_pictures_are_served_from_the_lists(world):
    assert world.get("/api/pictures/bdd100k/b-2").content == b"jpeg"
    assert world.get("/api/pictures/kitti_tracking/0000/2").status_code == 200


def test_another_host_name_is_refused(world):
    assert world.get("/api/gates", headers={"Host": "evil.example"}).status_code == 400


def test_only_reading(world):
    app = create_app(world.datasets, sources.Experiments(FakeClient(), load_arrays, load_arrays, LIMITS))
    assert {m for r in app.routes for m in getattr(r, "methods", None) or ()} <= {"GET", "HEAD"}


def test_every_answer_forbids_foreign_scripts_and_frames(world):
    world.mlflow.down = True
    for path, status in (("/api/datasets", 200), ("/api/nothing", 404), ("/api/gates", 503)):
        answer = world.get(path)
        policy = answer.headers["content-security-policy"]
        assert answer.status_code == status
        assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy


def test_a_failure_does_not_tell_the_browser_why(world):
    world.mlflow.down = True
    answer = world.get("/api/gates")
    assert answer.status_code == 503 and "secret" not in answer.text
    world.mlflow.down = False
    assert world.get("/api/gates").status_code == 200  # a failure is not kept


def test_an_archived_newest_run_does_not_hide_the_older_one(world):
    assert {q["run"] for q in world.get("/api/queues").json()} == {"pick-1", "log-1"}


def test_archived_and_fixture_runs_are_not_shown(world):
    assert [g["run"] for g in world.get("/api/gates").json()] == ["gate-1"]


def test_overview(world, monkeypatch):
    monkeypatch.setattr(sources, "listening", lambda port: port == 5000)
    body = world.get("/api/overview").json()
    assert [s["name"] for s in body["services"] if s["up"]] == ["MLflow"]
    assert body["gate"]["run"] == "gate-1" and body["comparison"] is None
    assert [(t["run"], t["usable"]) for t in body["teachers"]] == [("teacher-1", True)]  # the old report has no "covered"


def test_a_weak_teacher_is_not_usable():
    weak = {"Car": {"precision": 0.9, "recall": 0.8, "covered": 0.6}}
    experiments = sources.Experiments(FakeClient(), lambda *_: {"model": "m", "quality": weak}, load_arrays, LIMITS)
    assert not any(t["usable"] for t in experiments.teachers())


def test_the_log_queue_is_hardest_first(world):
    items = world.get("/api/queues/kitti_tracking/log").json()["items"]
    assert [i["index"] for i in items] == [1, 2, 0]
    assert [i["signals"] for i in items] == [{"camera_lidar": 0.9}, {}, {}]  # sets of before have no signals


def test_a_queue_comes_in_pages(world):
    first, second, small = (world.get(f"/api/queues/bdd100k/instability?{q}").json() for q in ("", "start=60", "start=1&limit=7"))
    assert (len(first["items"]), len(second["items"]), first["matching"], second["start"]) == (60, 1, 61, 60)
    assert small["items"] == first["items"][1:8]
    top = first["items"][0]
    assert (top["name"], top["instability"], top["novelty"], top["timeofday"]) == ("b-2", 1.0, None, "night")
    assert top["boxes"] == [{"class": "Car", "box": [0, 0, 9, 9]}, {"class": "Car", "box": [1, 1, 9, 9]}] and top["size"] == [1280, 720]


def test_a_queue_can_be_filtered(world):
    ask = lambda q: world.get(f"/api/queues/bdd100k/instability?{q}").json()  # noqa: E731
    everything = ask("")
    assert (everything["matching"], everything["count"]) == (61, 61)
    assert everything["facets"] == {"timeofday": {"night": 1, "daytime": 1}, "weather": {"clear": 1, "rainy": 1}, "has": {"Car": 1, "Pedestrian": 1}}  # of the labelled ones
    for question, names in (("timeofday=night", ["b-2"]), ("weather=rainy", ["a-0"]), ("has=Pedestrian", ["a-0"]), ("timeofday=night&has=Pedestrian", [])):
        some = ask(question)
        assert ([i["name"] for i in some["items"]], some["matching"]) == (names, len(names))
        assert some["facets"] == everything["facets"]
    nothing = ask("weather=snowy")
    assert (nothing["items"], nothing["matching"]) == ([], 0)


def test_a_recording_in_both_splits_is_counted(world):
    split = world.datasets._bdd100k_split()
    assert split["shared"] == 1 and [s["pictures"] for s in split["splits"]] == [2, 1]


def test_cached_keeps_the_answer_for_a_while(monkeypatch):
    now, calls = [100.0], []
    monkeypatch.setattr(sources.time, "monotonic", lambda: now[0])
    cached = sources.Cached(lambda: calls.append(1) or len(calls), 15)
    assert (cached(), cached()) == (1, 1)
    now[0] += 16
    assert cached() == 2


def test_a_missing_data_set_is_left_out(world, tmp_path):
    body = world.get("/api/datasets").json()
    assert [d["id"] for d in body["datasets"]] == ["kitti_tracking", "bdd100k"]  # the fixture has no KITTI object
    assert {s["name"] for s in body["sequences"] if s["split"] == "val"} == {"0017", "0018", "0019", "0020"}
    assert body["model"] is False and body["sequences"][0] == {"name": "0000", "split": "train", "frames": 3}
    empty = sources.Datasets(tmp_path / "nothing")
    assert (empty.splits, empty.sequences) == ([], {})
