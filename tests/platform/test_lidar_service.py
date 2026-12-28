"""The 3D detector between Kafka topics, with fakes for Kafka, the object store and the model."""

from __future__ import annotations

import functools
import io
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from datasets.adapters.schema import BoundingBox3D
from scripts import run_lidar_detector
from src.common.types import CoordinateFrame
from src.fusion.tracker import Detection3D
from src.platform.fusion.lidar import MAX_SCAN_BYTES, LidarService, points_of, read_from
from src.platform.fusion.rig import Rig
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import validate_message
from src.platform.observability.metrics import LidarDetectorMetrics
from tests.helpers import FakeKafkaClient

RIG = Path(__file__).resolve().parents[2] / "configs/fusion/carla_ego.yaml"
SCAN = np.tile(np.array([[10, 1, -1, 0.5], [20, 2, 0, 0.1]], dtype="<f4"), (60, 1))
CAR = Detection3D("Car", 0.9, BoundingBox3D(10, 1, 0.8, 4, 1.8, 1.6, 0.1, CoordinateFrame.EGO))


def message(**change):
    return {"schema_version": "1.0", "timestamp": 1.5, "dataset_id": "kitti", "sequence_id": "s", "frame_id": "7",
            "object_uri": "s3://apcl-raw/a/7.bin", "point_cloud_format": "kitti_bin", "coordinate_frame": "lidar"} | change


@pytest.fixture
def setup():
    client, seen = FakeKafkaClient(), []

    def detect(points):
        seen.append(points)
        return [CAR] if len(seen) == 1 else []

    service = LidarService(SensorProducer(client=client), detect, lambda uri: SCAN.tobytes(), position=(1.0, 0.0, 1.9),
                           model="pointpillars", model_version="run")
    return service, client, seen


def count(service, status):
    return service.metrics.registry.get_sample_value("apcl_lidar_scans_total", {"status": status})


def test_scan_in_and_objects_out(setup):
    service, client, seen = setup
    assert service.handle(TOPICS["lidar"], message()) and service.handle(TOPICS["lidar"], message(frame_id="8"))
    np.testing.assert_allclose(seen[0], SCAN + [1, 0, 1.9, 0])  # moved from the sensor to the vehicle
    (key, first), (_, empty) = client.messages(TOPICS["lidar_objects"])
    validate_message(TOPICS["lidar_objects"], first)
    assert (key, first["timestamp"], first["frame_id"], first["model_version"]) == ("s", 1.5, "7", "run")
    assert first["objects"][0]["class_name"] == "Car" and empty["objects"] == []  # nothing seen is a message too
    assert client.total() == 2 and count(service, "ok") == 2


@pytest.mark.parametrize("change", [{"point_cloud_format": "pcd"}, {"coordinate_frame": "carla_world"}, {"object_uri": "file:///etc/passwd"}])
def test_bad_message_goes_to_the_dead_letters_and_the_next_one_works(setup, change):
    service, client, _ = setup
    assert not service.handle(TOPICS["lidar"], message(**change)) and service.handle(TOPICS["lidar"], message())
    assert len(client.messages(TOPICS["dlq"])) == 1 and (count(service, "failed"), count(service, "ok")) == (1, 1)


def test_scan_that_cannot_be_read_or_used_does_not_stop_the_service(setup):
    service, client, _ = setup
    service.read = lambda uri: b"12345"
    assert not service.handle(TOPICS["lidar"], message())
    service.read = lambda uri: (_ for _ in ()).throw(OSError("store is down"))
    assert not service.handle(TOPICS["lidar"], message()) and count(service, "failed") == 2


def test_points_are_checked():
    broken = SCAN.copy()
    broken[0, 1] = np.nan
    np.testing.assert_array_equal(points_of(broken.tobytes()), SCAN[1:])
    broken[1, :3] = 0  # no echo
    np.testing.assert_array_equal(points_of(broken.tobytes()), SCAN[2:])
    for dead in (np.full_like(SCAN, np.nan), np.zeros_like(SCAN), SCAN[:99]):  # not a free road
        with pytest.raises(ValueError, match="usable points"):
            points_of(dead.tobytes())
    for content in (b"", b"123"):
        with pytest.raises(ValueError, match="16 bytes"):
            points_of(content)


def test_reads_only_the_raw_bucket_and_no_huge_file():
    asked = []

    def get_object(**where):
        asked.append(where)
        return {"ContentLength": MAX_SCAN_BYTES + ("huge" in where["Key"]), "Body": io.BytesIO(b"scan")}

    read = read_from(SimpleNamespace(get_object=get_object))
    assert read("s3://apcl-raw/kitti/7.bin") == b"scan" and asked == [{"Bucket": "apcl-raw", "Key": "kitti/7.bin"}]
    for uri in ("s3://apcl-mlflow/7.bin", "s3://apcl-raw/", "http://apcl-raw/7.bin"):
        with pytest.raises(ValueError, match="must be in the bucket"):
            read(uri)
    with pytest.raises(ValueError, match="too large"):
        read("s3://apcl-raw/huge.bin")


def test_the_program_reads_until_it_is_told_to_stop(monkeypatch):
    client, closed = FakeKafkaClient(), []

    class Consumer:
        def __init__(self, **options):
            assert options["topics"] == ["apcl.sensor.lidar"] and options["max_age_s"] == 0.5
            self.skipped, self.connected = 0, True

        def messages(self):
            try:
                yield None
                self.skipped = 3
                yield None
                yield TOPICS["lidar"], message()
                os.kill(os.getpid(), signal.SIGTERM)
                yield None
                raise AssertionError("read on after the stop")
            finally:
                closed.append(True)

    store = SimpleNamespace(get_object=lambda **_: {"ContentLength": SCAN.nbytes, "Body": io.BytesIO(SCAN.tobytes())})
    monkeypatch.setattr(run_lidar_detector, "SensorConsumer", Consumer)
    monkeypatch.setattr(run_lidar_detector, "SensorProducer", lambda _, role: SensorProducer(client=client))
    monkeypatch.setattr(run_lidar_detector, "get_client", lambda role: store)
    model = SimpleNamespace(names=("Car",), detect=lambda scan: None, min_score=0.1)
    monkeypatch.setattr(run_lidar_detector, "load_model", lambda *_: model)
    monkeypatch.setattr(run_lidar_detector, "ego_boxes", lambda model, points, camera, names, road_z: [CAR])
    metrics = LidarDetectorMetrics()
    monkeypatch.setattr(run_lidar_detector, "LidarService", functools.partial(LidarService, metrics=metrics))
    before = [(n, signal.getsignal(n)) for n in (signal.SIGTERM, signal.SIGINT)]
    try:
        assert run_lidar_detector.main(["--rig", str(RIG), "--run", "r"]) == 0
    finally:
        for number, handler in before:
            signal.signal(number, handler)
    assert len(client.messages(TOPICS["lidar_objects"])) == 1 and closed
    assert metrics.registry.get_sample_value("apcl_lidar_scans_total", {"status": "skipped"}) == 3
    assert metrics.registry.get_sample_value("apcl_lidar_kafka_contact_timestamp_seconds") > 0
    assert model.min_score == run_lidar_detector.WEAK_CONFIDENCE  # this vehicle has camera_check
    without = Rig.load(RIG).model_copy(update={"camera_check": False})
    assert run_lidar_detector.min_confidence(without) == run_lidar_detector.MIN_CONFIDENCE


def test_kitti_vehicle_is_the_one_of_the_calibration():
    rig = Rig.load(RIG.with_name("kitti_0926.yaml"))
    camera = rig.to_camera()
    (pixel,), (depth,), (inside,) = camera.project(np.array([[20.0, 0.0, 0.0]]))  # straight ahead at the height of the LiDAR
    assert inside and depth == pytest.approx(19.73, abs=0.01) and pixel == pytest.approx([611.8, 177.7], abs=0.1)
    assert rig.lidar.position == (0, 0, 0) and rig.road_z == -1.73 and rig.frame is CoordinateFrame.ODOM


@pytest.mark.parametrize("value", ["45", "nan", "0", "1"])
def test_threshold_that_would_blind_the_detector_is_refused(value):
    with pytest.raises(SystemExit):
        run_lidar_detector.main(["--rig", str(RIG), "--run", "r", "--min-confidence", value])
