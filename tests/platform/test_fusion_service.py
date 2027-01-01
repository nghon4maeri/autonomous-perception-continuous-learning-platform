"""Live fusion between Kafka topics, with a recording fake instead of Kafka."""

from __future__ import annotations

import functools
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from datasets.adapters.schema import BoundingBox3D
from scripts import run_live_fusion
from src.common.types import CoordinateFrame, Detection
from src.fusion.confirm import in_picture
from src.fusion.live import VehicleState
from src.fusion.risk.assessment import RiskLevel
from src.fusion.tracker import Detection3D
from src.platform.fusion.rig import Rig
from src.platform.fusion.service import (
    INPUTS,
    FusionService,
    build_lidar_objects_message,
    build_vehicle_state_message,
)
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import build_inference_message, validate_message
from src.platform.observability.metrics import LiveFusionMetrics
from tests.helpers import FakeKafkaClient

RIG = Path(__file__).resolve().parents[2] / "configs/fusion/carla_ego.yaml"
SPEED = 10.0


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def setup():
    rig, client, clock = Rig.load(RIG), FakeKafkaClient(), Clock()
    service = FusionService(
        SensorProducer(client=client), rig.to_camera(), rig.classes, frame=rig.frame, config=rig.live_config(),
        max_drives=2, idle_s=10, clock=clock,
    )
    return service, client, clock


def messages(sequence_id: str = "run_1", steps: int = 20):
    """A parked car 40 m ahead in the lane of the ego vehicle."""
    camera = Rig.load(RIG).to_camera()
    for i in range(steps):
        t = i / 10
        pose = np.eye(4)
        pose[0, 3] = SPEED * t
        x = 40.0 - SPEED * t
        yield TOPICS["vehicle"], build_vehicle_state_message(
            sequence_id, VehicleState(t, pose, np.array([SPEED, 0.0]), CoordinateFrame.MAP))
        box = BoundingBox3D(x, 0.0, 0.8, 4.0, 1.8, 1.6, 0.0, CoordinateFrame.EGO)
        yield TOPICS["lidar_objects"], build_lidar_objects_message(
            sequence_id=sequence_id, frame_id=str(i), timestamp=t, model="m", model_version="1",
            objects=[Detection3D("Van", 0.9, box), Detection3D("Tram", 0.9, box)])
        (u, v), = camera.project(np.array([[x, 0.0, 0.8]]))[0]
        yield TOPICS["inference"], build_inference_message(
            sequence_id=sequence_id, frame_id=str(i), timestamp=t, model="m", model_version="1",
            detections=[Detection(0, "Car", 0.9, (u - 20, v - 20, u + 20, v + 20))])


def out(client) -> list[dict]:
    return [m for _, m in client.messages(TOPICS["fusion"])]


def test_three_topics_in_and_dangerous_objects_out(setup):
    service, client, _ = setup
    sent = sum(service.handle(*m) for m in messages(steps=33))
    service.close_idle(everything=True)
    scenes = out(client)
    assert sent <= len(scenes) == 66 and client.total() == 66  # nothing in the dead letters
    for m in scenes:
        validate_message(TOPICS["fusion"], m)
    last = scenes[-1]
    assert (last["level"], last["coordinate_frame"], last["sensor"]) == ("danger", "map", "camera")
    (car,) = last["objects"]  # "Van" of the LiDAR and "Car" of the camera are one object, a tram is not known here
    assert car["class_name"] == "car" and isinstance(car["tracking_id"], str)
    assert car["position"] == pytest.approx([40, 0], abs=0.3)
    assert {k for k, _ in client.messages(TOPICS["fusion"])} == {"run_1"}


def test_a_weak_person_needs_the_camera_and_scans_without_a_picture_are_counted(setup):
    """The names in the messages are the ones of the models, with a capital letter."""
    service, client, _ = setup
    camera = Rig.load(RIG).to_camera()
    person = Detection3D("Pedestrian", 0.25, BoundingBox3D(15.0, 2.0, 0.9, 0.8, 0.6, 1.8, 0.0, CoordinateFrame.EGO))
    for sequence_id, pictures in (("seen", True), ("dark", False)):
        for i in range(8):
            t = i / 10
            service.handle(TOPICS["vehicle"], build_vehicle_state_message(
                sequence_id, VehicleState(t, np.eye(4), np.zeros(2), CoordinateFrame.MAP)))
            service.handle(TOPICS["lidar_objects"], build_lidar_objects_message(
                sequence_id=sequence_id, frame_id=str(i), timestamp=t, model="m", model_version="1", objects=[person]))
            if pictures:
                service.handle(TOPICS["inference"], build_inference_message(
                    sequence_id=sequence_id, frame_id=str(i), timestamp=t, model="m", model_version="1",
                    detections=[Detection(1, "Pedestrian", 0.6, in_picture(person, camera))]))
    service.close_idle(everything=True)
    last = {m["sequence_id"]: m["objects"] for m in out(client)}
    assert [o["class_name"] for o in last["seen"]] == ["pedestrian"] and last["dark"] == []
    assert service.metrics.registry.get_sample_value("apcl_fusion_scans_unchecked_total") == 8


def test_drives_do_not_mix(setup):
    service, client, _ = setup
    for a, b in zip(messages("a"), messages("b"), strict=True):
        service.handle(*a)
        service.handle(*b)
    service.close_idle(everything=True)
    by_drive = {s: [m["objects"] for m in out(client) if m["sequence_id"] == s] for s in "ab"}
    assert by_drive["a"] == by_drive["b"] and by_drive["a"][-1]


def test_a_wrong_message_goes_to_the_dead_letters_and_the_drive_goes_on(setup):
    service, client, _ = setup
    items = list(messages())
    for n, (topic, message) in enumerate(items):
        if n == 6:
            assert service.handle(topic, {**message, "pose": np.zeros((4, 4)).tolist()}) == 0  # not a pose
            assert service.handle(topic, {"sequence_id": "run_1"}) == 0
        service.handle(topic, message)
    dead = [m for _, m in client.messages(TOPICS["dlq"])]
    assert len(dead) == 2 and dead[0]["original_topic"] == TOPICS["vehicle"]
    assert service.metrics.registry.get_sample_value("apcl_fusion_dropped_total", {"reason": "invalid"}) == 2
    assert out(client)[-1]["objects"]


@pytest.mark.parametrize("change", [
    {"timestamp": 10**400}, {"pose": [[10**400, 0, 0, 0]] * 4}, {"sequence_id": "\ud800"}, {"pose": "x" * 600_000},
    {"pose": [[1, 0, 0, 1e155], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
])
def test_no_message_stops_the_service(setup, change):
    service, client, _ = setup
    items = list(messages())
    for n, (topic, message) in enumerate(items):
        if n == 6:
            assert service.handle(topic, {**message, **change}) == 0
        service.handle(topic, message)
    (dead,) = (m for _, m in client.messages(TOPICS["dlq"]))
    assert len(str(dead)) < 150_000  # Kafka refuses about 1 MB
    assert out(client)[-1]["objects"]


def test_a_camera_message_with_a_strange_drive_name_does_not_stop_the_service(setup):
    service, client, _ = setup
    topic, message = next(m for m in messages() if m[0] == TOPICS["inference"])
    for bad in ({"sequence_id": "\ud800"}, {"timestamp": 10**400}):
        service.handle(topic, {**message, **bad})
    service.handle(topic, ["not", "an", "object"])
    service.close_idle(everything=True)


def test_a_broken_connection_does_not_stop_the_service(setup, monkeypatch):
    service, client, _ = setup

    def refuse(*_args, **_kwargs):
        raise BufferError("queue full")

    monkeypatch.setattr(client, "produce", refuse)
    for m in messages():
        service.handle(*m)
    service.handle(TOPICS["vehicle"], {})
    service.close_idle(everything=True)
    assert service.metrics.registry.get_sample_value("apcl_fusion_dropped_total", {"reason": "failed"}) == 40


def test_the_program_reads_until_it_is_told_to_stop(monkeypatch):
    client, closed = FakeKafkaClient(), []

    class Consumer:
        def __init__(self, **_):
            self.connected = False

        def messages(self):
            try:
                yield None
                contact.append(metrics.registry.get_sample_value("apcl_fusion_kafka_contact_timestamp_seconds"))
                self.connected = True
                yield from messages()
                os.kill(os.getpid(), signal.SIGTERM)
                yield None
                raise AssertionError("read on after the stop")
            finally:
                closed.append(True)

    metrics, contact = LiveFusionMetrics(), []
    monkeypatch.setattr(run_live_fusion, "FusionService", functools.partial(FusionService, metrics=metrics))
    monkeypatch.setattr(run_live_fusion, "SensorConsumer", Consumer)
    monkeypatch.setattr(run_live_fusion, "SensorProducer", lambda _, role: SensorProducer(client=client))
    before = [(n, signal.getsignal(n)) for n in (signal.SIGTERM, signal.SIGINT)]
    try:
        assert run_live_fusion.main(["--rig", str(RIG)]) == 0
    finally:
        for number, handler in before:
            signal.signal(number, handler)
    assert len(out(client)) == 40 and closed  # what still waited was used too
    contact.append(metrics.registry.get_sample_value("apcl_fusion_kafka_contact_timestamp_seconds"))
    assert contact == [0, pytest.approx(time.time(), abs=30)]


def test_dropped_measurements_are_counted_once(setup):
    service, _, _ = setup
    items = [m for m in messages() if m[0] != TOPICS["inference"]]
    for m in items:
        service.handle(*m)
    late = next(m for m in messages() if m[0] == TOPICS["lidar_objects"])
    for _ in range(3):
        service.handle(*late)
    assert service.metrics.registry.get_sample_value("apcl_fusion_dropped_total", {"reason": "late"}) == 3


def test_drives_without_lidar_are_counted_until_it_is_back_or_they_end(setup):
    service, _, clock = setup

    def silent():
        return service.metrics.registry.get_sample_value("apcl_fusion_silent_drives", {"source": "lidar"})

    items = list(messages(steps=30))
    for topic, m in items:
        if topic != TOPICS["lidar_objects"] or m["timestamp"] < 1:
            service.handle(topic, m)
    assert silent() == 1
    service.handle(*next(m for m in items if m[0] == TOPICS["lidar_objects"] and m[1]["timestamp"] == 2.9))
    assert silent() == 0
    for topic, m in items:
        if topic != TOPICS["lidar_objects"]:
            service.handle(topic, m | {"sequence_id": "other"})
    assert silent() == 1
    clock.now = 11
    service.close_idle()
    assert silent() == 0
    assert service.metrics.registry.get_sample_value("apcl_fusion_silences_total", {"source": "lidar"}) == 2


def test_an_old_drive_makes_room_for_a_new_one(setup):
    service, client, clock = setup
    first = next(messages())
    for name in ("a", "b", "c"):
        service.handle(first[0], {**first[1], "sequence_id": name})
    assert set(service._drives) == {"a", "b"}
    assert service.metrics.registry.get_sample_value("apcl_fusion_dropped_total", {"reason": "too_many_drives"}) == 1
    clock.now = 11
    service.handle(first[0], {**first[1], "sequence_id": "c"})
    assert set(service._drives) == {"c"}


def test_reads_exactly_the_three_topics():
    assert set(INPUTS) == {"apcl.inference.results", "apcl.lidar.objects", "apcl.vehicle.state"}


def test_rig_file_is_checked(tmp_path):
    text = RIG.read_text()
    (tmp_path / "a.yaml").write_text(text.replace("coordinate_frame: map", "coordinate_frame: ego"))
    (tmp_path / "b.yaml").write_text(text + "\nspeed: 3\n")
    for name in ("a.yaml", "b.yaml"):
        with pytest.raises(ValidationError):
            Rig.load(tmp_path / name)
    rig = Rig.load(RIG)
    camera = rig.to_camera()  # refuses a mirrored or turned mount that is not a rotation
    (pixel,), (depth,), (inside,) = camera.project(np.array([[21.0, 0.0, 1.65]]))
    assert inside and depth == pytest.approx(20) and pixel == pytest.approx([621, 187.5])
    assert camera.project(np.array([[21.0, 2.0, 1.65]]))[0][0, 0] < 621  # left of the vehicle is left in the picture


def test_every_risk_level_is_counted_from_zero():
    """Otherwise Prometheus misses the first dangerous scene: rate() needs a value before it."""
    registry = LiveFusionMetrics().registry
    for level in RiskLevel:
        assert registry.get_sample_value("apcl_fusion_scenes_total", {"level": level.value}) == 0
