"""The camera detector between Kafka topics, with fakes for Kafka, the object store and the model."""

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from scripts import run_camera_detector
from src.common.types import Detection
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import validate_message
from src.platform.serving.camera_stream import (
    MAX_IMAGE_BYTES,
    CameraService,
    Lanes,
    StoreUnavailable,
    read_from,
)
from src.platform.serving.kserve import ModelUnavailable
from tests.helpers import FakeKafkaClient

PICTURE = cv2.imencode(".png", np.full((48, 64, 3), 100, dtype=np.uint8))[1].tobytes()
CAR = Detection(class_id=0, class_name="Car", confidence=0.9, bbox=(1.0, 2.0, 30.0, 40.0))


def message(**change):
    return {"schema_version": "1.0", "timestamp": 1.5, "dataset_id": "kitti", "sequence_id": "s", "frame_id": "7", "camera_id": "cam2",
            "object_uri": "s3://apcl-raw/a/7.png", "width": 64, "height": 48, "coordinate_frame": "camera"} | change


@pytest.fixture
def setup():
    client = FakeKafkaClient()
    service = CameraService(SensorProducer(client=client), lambda picture: [CAR], lambda uri: PICTURE, model="yolo11n", model_version="run")
    return service, client


def count(service, status):
    return service.metrics.registry.get_sample_value("apcl_camera_pictures_total", {"status": status})


def test_picture_in_and_result_and_log_out(setup):
    service, client = setup
    assert service.handle(TOPICS["camera"], message()) == "ok"
    ((key, result),), ((_, log),) = client.messages(TOPICS["inference"]), client.messages(TOPICS["logs"])
    validate_message(TOPICS["inference"], result)
    validate_message(TOPICS["logs"], log)
    assert (key, result["timestamp"], result["frame_id"], result["detections"][0]["class_name"]) == ("s", 1.5, "7", "Car")
    assert log["status"] == "ok" and log["image_stats"]["brightness"] == 100 and log["object_uri"] == "s3://apcl-raw/a/7.png"
    assert log["timestamp"] > 1e9  # the clock of the service: a replayed drive has times near zero
    assert client.total() == 2 and count(service, "ok") == 1


@pytest.mark.parametrize("change", [{"coordinate_frame": "ego"}, {"object_uri": "file:///etc/passwd"}])
def test_bad_message_goes_to_the_dead_letters_and_the_next_one_works(setup, change):
    service, client = setup
    assert service.handle(TOPICS["camera"], message(**change)) == "failed"
    assert service.handle(TOPICS["camera"], message()) == "ok"
    assert len(client.messages(TOPICS["dlq"])) == 1 and count(service, "failed") == 1


def test_file_that_is_no_picture_is_a_dead_letter(setup):
    service, client = setup
    for content in (b"", b"text"):
        service.read = lambda uri, content=content: content
        assert service.handle(TOPICS["camera"], message()) == "failed"
    assert len(client.messages(TOPICS["dlq"])) == 2 and not client.messages(TOPICS["inference"])


@pytest.mark.parametrize("error", [StoreUnavailable("s3"), BufferError("queue full")])
def test_store_or_kafka_away_is_not_the_fault_of_the_picture(setup, error, monkeypatch):
    service, client = setup

    def fail(*_):
        raise error

    if isinstance(error, BufferError):
        monkeypatch.setattr(service.producer, "publish_inference_result", fail)
    else:
        service.read = fail
    assert service.handle(TOPICS["camera"], message()) == "unavailable" and not client.messages(TOPICS["dlq"])


def test_a_picture_that_must_not_be_lost_is_done_only_when_kafka_has_its_result(setup, monkeypatch):
    service, client = setup
    service.tried_again, left = True, [1, 0]
    monkeypatch.setattr(client, "flush", lambda timeout=None: left.pop(0))
    assert [service.handle(TOPICS["camera"], message()) for _ in range(2)] == ["unavailable", "ok"]
    assert not client.messages(TOPICS["dlq"]) and len(client.messages(TOPICS["logs"])) == 1


def test_messages_that_do_not_arrive_are_counted_once(setup):
    service, _ = setup
    for errors in (2, 2, 3):
        service.producer.delivery_errors_total = errors
        service.count_undelivered()
    assert service.metrics.registry.get_sample_value("apcl_camera_undelivered_total") == 3


def test_model_that_is_away_costs_no_dead_letter_but_is_logged(setup):
    service, client = setup

    def away(picture):
        raise ModelUnavailable("no answer")

    service.detect = away
    assert service.handle(TOPICS["camera"], message()) == "unavailable"
    assert not client.messages(TOPICS["dlq"]) and not client.messages(TOPICS["inference"])
    assert client.messages(TOPICS["logs"])[0][1]["status"] == "error" and count(service, "unavailable") == 1


def test_only_the_raw_bucket_is_read():
    class Store:
        size = 3

        def get_object(self, Bucket, Key):  # noqa: N803 - the names of boto3
            assert (Bucket, Key) == ("apcl-raw", "a/7.png")
            return {"ContentLength": self.size, "Body": __import__("io").BytesIO(b"abc")}

    store = Store()
    assert read_from(store)("s3://apcl-raw/a/7.png") == b"abc"
    store.size = MAX_IMAGE_BYTES + 1
    with pytest.raises(ValueError, match="too large"):
        read_from(store)("s3://apcl-raw/a/7.png")
    with pytest.raises(ValueError, match="must be in the bucket"):
        read_from(store)("s3://apcl-models/a")


@pytest.mark.parametrize(("error", "kind"), [
    (ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject"), ValueError),
    (ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject"), StoreUnavailable),
    (EndpointConnectionError(endpoint_url="http://s3"), StoreUnavailable),
])
def test_missing_picture_and_missing_store_are_told_apart(error, kind):
    class Store:
        def get_object(self, **_):
            raise error

    with pytest.raises(kind):
        read_from(Store())("s3://apcl-raw/a")


@pytest.fixture
def program(setup, monkeypatch):
    """Runs the program with one picture. -> what it told the consumer, the service, and how to run it"""
    service, client = setup
    seen = {"done": []}

    class Consumer:
        connected, skipped = True, 0

        def __init__(self, **k):
            seen.update(k)

        def messages(self):
            yield TOPICS["camera"], message()
            seen["done"].append("7")
            end = time.monotonic() + 5  # it may be worked on in another thread
            while not any(count(service, s) for s in ("ok", "unavailable")) and time.monotonic() < end:
                time.sleep(0.005)
            self.skipped = 2
            yield None

    def service_of(*_, tried_again, **__):
        service.tried_again = tried_again
        return service

    monkeypatch.setattr(run_camera_detector, "SensorConsumer", Consumer)
    monkeypatch.setattr(run_camera_detector, "SensorProducer", lambda *a, **k: service.producer)
    monkeypatch.setattr(run_camera_detector, "get_client", lambda role: seen.update(store=role))
    monkeypatch.setattr(run_camera_detector, "read_from", lambda client: service.read)
    monkeypatch.setattr(run_camera_detector, "build_remote_predictor", lambda url, imgsz: (lambda p: service.detect(p), None))
    monkeypatch.setattr(run_camera_detector, "CameraService", service_of)
    return seen, service, lambda *a: run_camera_detector.main(["--isvc-url", "http://m/v2/models/m/infer", "--model-version", "run", *a])


@pytest.mark.parametrize(("arguments", "offset", "age"), [([], "latest", 1.0), (["--max-age-s", "0"], "earliest", None)])
def test_program_reads_the_present_or_everything(program, arguments, offset, age):
    seen, service, run = program
    assert run(*arguments) == 0
    assert (seen["auto_offset_reset"], seen["max_age_s"], seen["keep_until_done"]) == (offset, age, age is None)
    assert (seen["role"], seen["store"]) == ("camera", "reader")
    assert count(service, "ok") == 1 and count(service, "skipped") == 2


@pytest.mark.parametrize(("arguments", "tries", "results", "rows"), [([], 1, 0, 1), (["--max-age-s", "0"], 3, 1, 1)])
def test_a_recorded_drive_waits_for_the_model(program, setup, monkeypatch, arguments, tries, results, rows):
    seen, service, run = program
    calls = []

    def detect(picture):
        calls.append(1)
        if len(calls) <= 3:  # the first is the blank picture at the start
            raise ModelUnavailable("starting")
        return [CAR]

    service.detect = detect
    monkeypatch.setattr(run_camera_detector, "threading", SimpleNamespace(Event=lambda: type("E", (), {"wait": lambda *_: False, "is_set": lambda _: False})()))
    assert run(*arguments) == 0 and seen["done"] == ["7"]
    assert len(calls) - 1 == tries and len(setup[1].messages(TOPICS["inference"])) == results
    assert len(setup[1].messages(TOPICS["logs"])) == rows


def test_after_a_long_outage_the_program_ends_and_the_picture_is_not_done(program, monkeypatch):
    seen, service, run = program

    def away(_):
        raise ModelUnavailable("away")

    service.detect = away
    monkeypatch.setattr(run_camera_detector, "GIVE_UP_S", 0)
    assert run("--max-age-s", "0") == 1 and seen["done"] == []


@pytest.mark.parametrize(("during_work", "done"), [(False, ["7"]), (True, [])])
def test_stop_keeps_a_finished_picture_and_leaves_an_unfinished_one(program, monkeypatch, during_work, done):
    seen, service, run = program
    stop = run_camera_detector.threading.Event()
    monkeypatch.setattr(run_camera_detector, "threading", SimpleNamespace(Event=lambda: stop))

    def detect(picture):
        if picture.shape[0] == 48:  # not the blank one
            stop.set()
            if during_work:
                raise ModelUnavailable("away")
        return [CAR]

    service.detect = detect
    assert run("--max-age-s", "0") == 0 and seen["done"] == done


def test_a_model_with_other_classes_ends_the_program_before_a_picture_is_read(program):
    seen, service, run = program

    def wrong(_):
        raise ValueError("80 classes")

    service.detect = wrong
    with pytest.raises(ValueError, match="80 classes"):
        run()
    assert "role" not in seen


def test_vehicles_do_not_wait_for_each_other_and_a_new_picture_replaces_a_waiting_one():
    done, skipped, started, go = [], [], threading.Semaphore(0), threading.Event()

    def handle(topic, message):
        started.release()
        if message["frame_id"] == "1":
            assert go.wait(5)
        done.append((message["sequence_id"], message["frame_id"]))

    lanes = Lanes(handle, lambda: skipped.append(1), threads=3)
    for vehicle in "ab":
        lanes.add("t", {"sequence_id": vehicle, "frame_id": "1"})
    assert started.acquire(timeout=5) and started.acquire(timeout=5)  # both at the same time
    for frame in "234":
        lanes.add("t", {"sequence_id": "a", "frame_id": frame})  # a third thread is free, but "a" is being worked on
    lanes.add("t", {"sequence_id": "a", "frame_id": "2", "camera_id": "left"})  # another camera replaces nothing
    assert not started.acquire(timeout=0.1) and len(skipped) == 2
    go.set()
    assert started.acquire(timeout=5) and started.acquire(timeout=5)
    lanes.close()
    assert [f for v, f in done if v == "a"] == ["1", "4", "2"] and ("b", "1") in done


def test_close_finishes_the_picture_in_work_and_skips_the_waiting_one():
    done, skipped, started, go = [], [], threading.Event(), threading.Event()

    def handle(topic, message):
        started.set()
        go.wait(5)
        done.append(message["frame_id"])

    lanes = Lanes(handle, lambda: (skipped.append(1), go.set()), threads=1)
    lanes.add("t", {"sequence_id": "a", "frame_id": "1"})
    assert started.wait(5)
    lanes.add("t", {"sequence_id": "a", "frame_id": "2", "camera_id": "x"})
    lanes.close()
    assert done == ["1"] and skipped == [1]


def test_a_lane_goes_on_after_an_error_and_takes_any_message():
    seen, second = [], threading.Event()

    def handle(topic, message):
        seen.append(message)
        if len(seen) == 1:
            raise RuntimeError("once")
        second.set()

    lanes = Lanes(handle, lambda: None, threads=1)
    lanes.add("t", "not an object")
    lanes.add("t", {"sequence_id": "a"})
    assert second.wait(5)
    lanes.close()
    assert seen == ["not an object", {"sequence_id": "a"}]
