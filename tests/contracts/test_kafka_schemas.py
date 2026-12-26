"""Kafka message contracts (Plan 13 task 1.1).

Part 1 tests the schema FILES directly with jsonschema (independent of any Python module).
Part 2 tests the interface in src/platform/ingestion/{schemas,kafka_producer}.py and
src/perception/detection/inference_publisher.py against those files.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from datasets.adapters.schema import CameraData, CoordinateFrame, LiDARData, SensorFrame
from datasets.adapters.uri import to_file_uri
from src.common.types import Detection, TrackedObject
from src.platform.ingestion.kafka_producer import TOPICS
from tests.helpers import FakeKafkaClient, FakeOnnxSession, write_png

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas" / "kafka"
ALL_TOPICS = sorted(TOPICS.values())
SENSOR_AND_INFERENCE = [
    "apcl.sensor.camera", "apcl.sensor.lidar", "apcl.inference.results",
    "apcl.vehicle.state", "apcl.lidar.objects", "apcl.fusion.objects",
]

INTRINSIC = [[721.5, 0.0, 609.6], [0.0, 721.5, 172.9], [0.0, 0.0, 1.0]]

GOOD: dict[str, dict] = {
    "apcl.sensor.camera": {
        "schema_version": "1.0",
        "timestamp": 1734424800.123,
        "dataset_id": "kitti",
        "sequence_id": "0001",
        "frame_id": "000000",
        "camera_id": "cam2",
        "object_uri": "s3://apcl-raw/kitti/replay/a3f2b1c4/000000.png",
        "width": 1242,
        "height": 375,
        "coordinate_frame": "camera",
        "intrinsic_matrix": INTRINSIC,
    },
    "apcl.sensor.lidar": {
        "schema_version": "1.0",
        "timestamp": 1734424800.123,
        "dataset_id": "kitti",
        "sequence_id": "0001",
        "frame_id": "000000",
        "object_uri": "s3://apcl-raw/kitti/replay/9c1d22e0/000000.bin",
        "point_cloud_format": "kitti_bin",
        "coordinate_frame": "lidar",
    },
    "apcl.vehicle.state": {
        "schema_version": "1.0",
        "timestamp": 12.3,
        "sequence_id": "0001",
        "coordinate_frame": "odom",
        "pose": [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        "velocity": [8.0, 0.0],
    },
    "apcl.lidar.objects": {
        "schema_version": "1.0",
        "timestamp": 12.3,
        "sequence_id": "0001",
        "frame_id": "000000",
        "model": "pointpillars",
        "model_version": "v1",
        "objects": [{
            "class_name": "Car", "confidence": 0.8,
            "bbox_3d": {"center_x": 10.0, "center_y": 1.0, "center_z": 0.8, "length": 4.0, "width": 1.8,
                        "height": 1.6, "yaw": 0.1, "coordinate_frame": "ego"},
        }],
    },
    "apcl.fusion.objects": {
        "schema_version": "1.0",
        "timestamp": 12.3,
        "sequence_id": "0001",
        "coordinate_frame": "odom",
        "sensor": "lidar",
        "level": "warning",
        "objects": [{
            "tracking_id": "1", "class_name": "car", "position": [15.0, 1.0], "position_std_m": 0.2,
            "velocity": [0.0, 0.0], "heading": None, "size": [4.0, 1.8, 1.6],
            "risk": {"level": "warning", "closest_gap_m": 0.0, "time_to_closest_s": 3.0, "ttc_s": 3.0, "probability": 0.9},
        }],
    },
    "apcl.inference.results": {
        "schema_version": "1.0",
        "timestamp": 1734424800.123,
        "sequence_id": "0001",
        "frame_id": "000000",
        "model": "yolov8n",
        "model_version": "v2",
        "detections": [
            {
                "class_id": 0,
                "class_name": "Car",
                "confidence": 0.87,
                "bbox_2d": [10.0, 20.0, 110.0, 90.0],
                "tracking_id": "42",
                "bbox_3d": {
                    "center_x": 0.0,
                    "center_y": 0.0,
                    "center_z": 0.0,
                    "length": 4.0,
                    "width": 1.8,
                    "height": 1.5,
                    "yaw": 1.57,
                    "coordinate_frame": "base_link",
                },
            },
            {"class_id": 1, "class_name": "Pedestrian", "confidence": 0.5, "bbox_2d": [1, 2, 3, 4]},
        ],
    },
    "apcl.inference.logs": {
        "schema_version": "1.0",
        "request_id": "0b7e2c9a-1f3d-4c55-9a77-2d1e0f6a9b10",
        "timestamp": 1734424800.123,
        "object_uri": "s3://apcl-raw/inference-logs/dt=2026-12-18/0b7e2c9a.png",
        "model": "yolo11n",
        "model_version": "1",
        "latency_ms": 12.5,
        "status": "ok",
        "image_stats": {"width": 1242, "height": 375, "brightness": 96.2, "blur_score": 410.7},
        "result_ref": {"sequence_id": "0017", "frame_id": "000042"},
    },
    "apcl.pipeline.events": {
        "schema_version": "1.0",
        "timestamp": 1734424800.123,
        "event_type": "drift_detected",
        "severity": "warning",
        "details": {"psi": 0.31},
    },
    "apcl.pipeline.dlq": {
        "schema_version": "1.0",
        "timestamp": 1734424800.123,
        "original_topic": "apcl.sensor.camera",
        "original_payload": {"anything": ["goes", 1]},
        "error": "validation_failed: intrinsic_matrix shape mismatch",
        "retry_count": 3,
    },
}


def _file_validator(topic: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((SCHEMA_DIR / f"{topic}.schema.json").read_text()))


def _mutated(topic: str, fn) -> dict:
    msg = copy.deepcopy(GOOD[topic])
    fn(msg)
    return msg


# =========================================================================== Part 1: files


class TestSchemaFiles:
    def test_one_schema_file_per_topic_and_no_strays(self):
        files = sorted(p.name for p in SCHEMA_DIR.glob("*.schema.json"))
        assert files == [f"{t}.schema.json" for t in ALL_TOPICS]

    @pytest.mark.parametrize("topic", ALL_TOPICS)
    def test_schema_is_valid_draft_2020_12(self, topic):
        schema = json.loads((SCHEMA_DIR / f"{topic}.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$id"] == f"apcl/kafka/{topic}/1.0"
        assert schema["properties"]["schema_version"] == {"const": "1.0"}

    @pytest.mark.parametrize("topic", ALL_TOPICS)
    def test_good_example_validates(self, topic):
        _file_validator(topic).validate(GOOD[topic])

    @pytest.mark.parametrize("topic", SENSOR_AND_INFERENCE)
    def test_strict_additional_properties_on_sensor_and_inference(self, topic):
        assert _file_validator(topic).schema["additionalProperties"] is False

    def test_nested_objects_are_strict(self):
        defs = _file_validator("apcl.inference.results").schema["$defs"]
        assert defs["detection"]["additionalProperties"] is False
        assert defs["bbox_3d"]["additionalProperties"] is False

    def test_bbox3d_frame_enum_is_coordinate_frame_minus_carla_world(self):
        defs = _file_validator("apcl.inference.results").schema["$defs"]
        enum = set(defs["bbox_3d"]["properties"]["coordinate_frame"]["enum"])
        assert enum == {f.value for f in CoordinateFrame} - {"carla_world"}

    @pytest.mark.parametrize("frame", sorted(f.value for f in CoordinateFrame))
    def test_bbox3d_frame_values(self, frame):
        msg = _mutated(
            "apcl.inference.results",
            lambda m: m["detections"][0]["bbox_3d"].update(coordinate_frame=frame),
        )
        ok = frame != "carla_world"
        errors = list(_file_validator("apcl.inference.results").iter_errors(msg))
        assert (not errors) is ok

    @pytest.mark.parametrize(
        ("topic", "mutate"),
        [
            # wrong URI scheme: file:// belongs inside SensorFrame only (ADR-014)
            ("apcl.sensor.camera", lambda m: m.update(object_uri="file:///data/000000.png")),
            ("apcl.sensor.camera", lambda m: m.update(object_uri="http://minio/x.png")),
            ("apcl.sensor.lidar", lambda m: m.update(object_uri="file:///data/000000.bin")),
            # mandatory coordinate_frame
            ("apcl.sensor.camera", lambda m: m.pop("coordinate_frame")),
            ("apcl.sensor.camera", lambda m: m.update(coordinate_frame="lidar")),
            ("apcl.sensor.lidar", lambda m: m.pop("coordinate_frame")),
            ("apcl.sensor.lidar", lambda m: m.update(coordinate_frame="camera")),
            ("apcl.sensor.lidar", lambda m: m.update(coordinate_frame="carla_world")),
            # intrinsic matrix must be 3x3 numbers
            ("apcl.sensor.camera", lambda m: m.update(intrinsic_matrix=INTRINSIC[:2])),
            ("apcl.sensor.camera", lambda m: m.update(intrinsic_matrix=[[1, 0], [0, 1], [0, 0]])),
            ("apcl.sensor.camera", lambda m: m.update(intrinsic_matrix=[["a", 0, 0]] * 3)),
            # ids / sizes / timestamp
            ("apcl.sensor.camera", lambda m: m.update(timestamp=-0.1)),
            ("apcl.sensor.camera", lambda m: m.update(timestamp="1734424800")),
            ("apcl.sensor.camera", lambda m: m.update(width=0)),
            ("apcl.sensor.camera", lambda m: m.pop("camera_id")),
            # extra fields (top level)
            ("apcl.sensor.camera", lambda m: m.update(image_uri="file:///x.png")),
            ("apcl.sensor.lidar", lambda m: m.update(point_cloud_uri="file:///x.bin")),
            ("apcl.inference.results", lambda m: m.update(model_path="m.onnx")),
            # schema_version
            ("apcl.sensor.camera", lambda m: m.update(schema_version="2.0")),
            ("apcl.sensor.lidar", lambda m: m.pop("schema_version")),
            ("apcl.inference.results", lambda m: m.update(schema_version=1.0)),
            ("apcl.pipeline.events", lambda m: m.update(schema_version="0.9")),
            ("apcl.pipeline.dlq", lambda m: m.update(schema_version="2.0")),
            # inference detections
            ("apcl.inference.results", lambda m: m["detections"][0].update(tracking_id=42)),
            ("apcl.inference.results", lambda m: m["detections"][0].update(tracking_id="")),
            ("apcl.inference.results", lambda m: m["detections"][0].update(tracking_id=None)),
            ("apcl.inference.results", lambda m: m["detections"][0].update(confidence=1.5)),
            ("apcl.inference.results", lambda m: m["detections"][0].update(confidence=-0.1)),
            ("apcl.inference.results", lambda m: m["detections"][0].update(bbox_2d=[1, 2, 3])),
            ("apcl.inference.results", lambda m: m["detections"][0].update(class_id="0")),
            ("apcl.inference.results", lambda m: m["detections"][0].pop("class_name")),
            ("apcl.inference.results", lambda m: m["detections"][0].update(bbox=[1, 2, 3, 4])),
            ("apcl.inference.results", lambda m: m["detections"][1].update(extra=1)),
            # bbox_3d
            (
                "apcl.inference.results",
                lambda m: m["detections"][0]["bbox_3d"].update(coordinate_frame="carla_world"),
            ),
            (
                "apcl.inference.results",
                lambda m: m["detections"][0]["bbox_3d"].pop("coordinate_frame"),
            ),
            (
                "apcl.inference.results",
                lambda m: m["detections"][0]["bbox_3d"].update(coordinate_frame=None),
            ),
            ("apcl.inference.results", lambda m: m["detections"][0]["bbox_3d"].pop("yaw")),
            (
                "apcl.inference.results",
                lambda m: m["detections"][0]["bbox_3d"].update(extra=1),
            ),
            # events / dlq
            ("apcl.pipeline.events", lambda m: m.update(severity="fatal")),
            ("apcl.pipeline.events", lambda m: m.update(event_type="unknown")),
            ("apcl.pipeline.events", lambda m: m.pop("details")),
            ("apcl.pipeline.dlq", lambda m: m.update(retry_count=-1)),
            ("apcl.pipeline.dlq", lambda m: m.update(retry_count=1.5)),
            ("apcl.pipeline.dlq", lambda m: m.pop("error")),
            ("apcl.pipeline.dlq", lambda m: m.update(original_payload="not an object")),
        ],
    )
    def test_bad_message_is_rejected(self, topic, mutate):
        bad = _mutated(topic, mutate)
        assert list(_file_validator(topic).iter_errors(bad)), f"accepted invalid {topic}: {bad}"

    def test_optional_fields_may_be_absent(self):
        cam = _mutated("apcl.sensor.camera", lambda m: m.pop("intrinsic_matrix"))
        _file_validator("apcl.sensor.camera").validate(cam)
        inf = _mutated("apcl.inference.results", lambda m: m.update(detections=[]))
        _file_validator("apcl.inference.results").validate(inf)

    def test_timestamp_zero_is_valid(self):
        _file_validator("apcl.sensor.camera").validate(
            _mutated("apcl.sensor.camera", lambda m: m.update(timestamp=0))
        )


# =========================================================================== Part 2: interface


@pytest.fixture()
def schemas():
    from src.platform.ingestion import schemas as mod

    return mod


@pytest.fixture()
def camera_frame(tmp_path) -> SensorFrame:
    img = write_png(tmp_path / "000007.png")
    return SensorFrame(
        dataset_id="kitti_tracking",
        sequence_id="0001",
        frame_id="000007",
        timestamp=7.0,
        cameras={
            "cam2": CameraData(
                image_uri=to_file_uri(img), width=64, height=48, intrinsic_matrix=INTRINSIC
            )
        },
        lidar=LiDARData(
            point_cloud_uri=to_file_uri(tmp_path / "000007.bin"),
            point_cloud_format="kitti_bin",
            coordinate_frame=CoordinateFrame.LIDAR,
        ),
    )


class TestSchemasModule:
    def test_schema_version_constant(self, schemas):
        assert schemas.SCHEMA_VERSION == "1.0"

    def test_message_schema_error_is_value_error(self, schemas):
        assert issubclass(schemas.MessageSchemaError, ValueError)

    @pytest.mark.parametrize("topic", ALL_TOPICS)
    def test_load_schema_returns_file_content(self, schemas, topic):
        expected = json.loads((SCHEMA_DIR / f"{topic}.schema.json").read_text())
        assert schemas.load_schema(topic) == expected
        assert schemas.load_schema(topic) == expected  # cached call is stable

    def test_load_schema_unknown_topic_raises(self, schemas):
        with pytest.raises((KeyError, ValueError, FileNotFoundError)):
            schemas.load_schema("apcl.does.not.exist")

    @pytest.mark.parametrize("topic", ALL_TOPICS)
    def test_validate_message_accepts_good(self, schemas, topic):
        assert schemas.validate_message(topic, copy.deepcopy(GOOD[topic])) is None

    def test_validate_message_error_names_topic_and_path(self, schemas):
        bad = _mutated("apcl.sensor.camera", lambda m: m.update(object_uri="file:///x.png"))
        with pytest.raises(schemas.MessageSchemaError) as ei:
            schemas.validate_message("apcl.sensor.camera", bad)
        assert "apcl.sensor.camera" in str(ei.value)
        assert "object_uri" in str(ei.value)

    def test_validate_message_error_names_nested_path(self, schemas):
        bad = _mutated(
            "apcl.inference.results", lambda m: m["detections"][0].update(tracking_id=42)
        )
        with pytest.raises(schemas.MessageSchemaError) as ei:
            schemas.validate_message("apcl.inference.results", bad)
        text = str(ei.value)
        assert "apcl.inference.results" in text
        assert "detections" in text
        assert "tracking_id" in text

    def test_validate_message_missing_required_names_field(self, schemas):
        bad = _mutated("apcl.sensor.camera", lambda m: m.pop("coordinate_frame"))
        with pytest.raises(schemas.MessageSchemaError, match="coordinate_frame"):
            schemas.validate_message("apcl.sensor.camera", bad)

    def test_validate_message_agrees_with_files_on_bad_cases(self, schemas):
        for topic, mutate in [
            ("apcl.sensor.lidar", lambda m: m.update(coordinate_frame="camera")),
            ("apcl.pipeline.dlq", lambda m: m.update(retry_count=-1)),
            (
                "apcl.inference.results",
                lambda m: m["detections"][0]["bbox_3d"].update(coordinate_frame="carla_world"),
            ),
        ]:
            with pytest.raises(schemas.MessageSchemaError):
                schemas.validate_message(topic, _mutated(topic, mutate))


class TestBuilders:
    def test_camera_message_valid_and_faithful(self, schemas, camera_frame):
        uri = "s3://apcl-raw/kitti_tracking/replay/abcd1234/000007.png"
        msg = schemas.build_camera_message(camera_frame, "cam2", uri)
        schemas.validate_message("apcl.sensor.camera", msg)
        assert msg["schema_version"] == "1.0"
        assert msg["timestamp"] == camera_frame.timestamp
        assert msg["dataset_id"] == "kitti_tracking"
        assert msg["sequence_id"] == "0001"
        assert msg["frame_id"] == "000007"
        assert msg["camera_id"] == "cam2"
        assert msg["object_uri"] == uri
        assert (msg["width"], msg["height"]) == (64, 48)
        assert msg["coordinate_frame"] == "camera"
        assert msg["intrinsic_matrix"] == INTRINSIC
        assert json.loads(json.dumps(msg)) == msg  # plain JSON types only
        assert "image_uri" not in msg

    def test_camera_message_omits_absent_intrinsics(self, schemas, camera_frame):
        camera_frame.cameras["cam2"].intrinsic_matrix = None
        msg = schemas.build_camera_message(camera_frame, "cam2", "s3://apcl-raw/x/y/z/0.png")
        schemas.validate_message("apcl.sensor.camera", msg)
        assert "intrinsic_matrix" not in msg

    def test_lidar_message_valid_and_faithful(self, schemas, camera_frame):
        uri = "s3://apcl-raw/kitti_tracking/replay/9c1d22e0/000007.bin"
        msg = schemas.build_lidar_message(camera_frame, uri)
        schemas.validate_message("apcl.sensor.lidar", msg)
        assert msg["object_uri"] == uri
        assert msg["point_cloud_format"] == "kitti_bin"
        assert msg["coordinate_frame"] == "lidar"
        assert msg["timestamp"] == camera_frame.timestamp
        assert (msg["sequence_id"], msg["frame_id"]) == ("0001", "000007")
        assert json.loads(json.dumps(msg)) == msg
        assert "point_cloud_uri" not in msg

    def test_inference_message_without_tracks(self, schemas):
        dets = [
            Detection(0, "Car", 0.9, (10, 20, 110, 90)),
            Detection(1, "Pedestrian", 0.4, (1.5, 2.5, 30.0, 60.0)),
        ]
        msg = schemas.build_inference_message(
            sequence_id="0001",
            frame_id="000003",
            timestamp=3.0,
            model="yolov8n",
            model_version="v9",
            detections=dets,
        )
        schemas.validate_message("apcl.inference.results", msg)
        assert msg["model"] == "yolov8n"
        assert msg["model_version"] == "v9"
        assert msg["timestamp"] == 3.0
        assert len(msg["detections"]) == 2
        d0 = msg["detections"][0]
        assert d0["class_id"] == 0 and d0["class_name"] == "Car"
        assert d0["confidence"] == pytest.approx(0.9)
        assert isinstance(d0["bbox_2d"], list)
        assert d0["bbox_2d"] == [10, 20, 110, 90]
        assert all("tracking_id" not in d for d in msg["detections"])
        assert json.loads(json.dumps(msg)) == msg

    def test_inference_message_empty_detections(self, schemas):
        msg = schemas.build_inference_message(
            sequence_id="s", frame_id="f", timestamp=0.0, model="m", model_version="v",
            detections=[],
        )
        schemas.validate_message("apcl.inference.results", msg)
        assert msg["detections"] == []

    def test_inference_message_matches_tracks_by_bbox_and_class(self, schemas):
        car = Detection(0, "Car", 0.9, (10, 20, 110, 90))
        ped = Detection(1, "Pedestrian", 0.8, (200, 50, 240, 150))
        lonely = Detection(0, "Car", 0.7, (300, 300, 380, 360))
        same_box_other_class = Detection(2, "Cyclist", 0.6, (10, 20, 110, 90))
        tracks = [
            TrackedObject("42", 0, "Car", 0.9, (10, 20, 110, 90)),
            TrackedObject("7", 1, "Pedestrian", 0.8, (200, 50, 240, 150)),
        ]
        msg = schemas.build_inference_message(
            sequence_id="s", frame_id="f", timestamp=1.0, model="m", model_version="v",
            detections=[car, ped, lonely, same_box_other_class], tracks=tracks,
        )
        schemas.validate_message("apcl.inference.results", msg)
        by_name = {d["class_name"]: d for d in msg["detections"]}
        assert by_name["Pedestrian"]["tracking_id"] == "7"
        assert isinstance(by_name["Pedestrian"]["tracking_id"], str)
        cars = [d for d in msg["detections"] if d["class_name"] == "Car"]
        assert [c.get("tracking_id") for c in cars] == ["42", None]  # unmatched omits the key
        assert "tracking_id" not in by_name["Cyclist"]  # same bbox, different class: no match

    def test_inference_message_tracks_none_and_empty_equivalent(self, schemas):
        det = [Detection(0, "Car", 0.9, (1, 2, 3, 4))]
        kw = dict(sequence_id="s", frame_id="f", timestamp=0.0, model="m", model_version="v")
        a = schemas.build_inference_message(detections=det, tracks=None, **kw)
        b = schemas.build_inference_message(detections=det, tracks=[], **kw)
        assert a == b
        assert "tracking_id" not in a["detections"][0]


def _producer(schemas_unused=None, **kw):
    from src.platform.ingestion.kafka_producer import SensorProducer

    client = FakeKafkaClient()
    return SensorProducer(bootstrap_servers="localhost:9092", client=client, **kw), client


class TestSensorProducer:
    def test_client_injection_never_imports_confluent_kafka(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "confluent_kafka", None)  # import -> ImportError
        producer, client = _producer()
        producer.publish_camera("0001", "000000", copy.deepcopy(GOOD["apcl.sensor.camera"]))
        assert len(client.messages("apcl.sensor.camera")) == 1

    @pytest.mark.parametrize(
        ("method", "topic", "key"),
        [
            ("publish_camera", "apcl.sensor.camera", "0001/000000"),
            ("publish_lidar", "apcl.sensor.lidar", "0001/000000"),
            # one drive in one partition: live fusion needs the pictures in their order
            ("publish_inference_result", "apcl.inference.results", "0001"),
        ],
    )
    def test_valid_payload_is_produced_with_its_key(self, method, topic, key):
        producer, client = _producer()
        payload = copy.deepcopy(GOOD[topic])
        getattr(producer, method)(sequence_id="0001", frame_id="000000", payload=payload)
        assert client.messages(topic) == [(key, payload)]
        assert client.poll_calls >= 1
        assert client.total() == 1

    @pytest.mark.parametrize(
        ("method", "topic", "mutate"),
        [
            ("publish_camera", "apcl.sensor.camera",
             lambda m: m.update(object_uri="file:///x.png")),
            ("publish_camera", "apcl.sensor.camera", lambda m: m.pop("coordinate_frame")),
            ("publish_lidar", "apcl.sensor.lidar", lambda m: m.update(extra_field=1)),
            ("publish_inference_result", "apcl.inference.results",
             lambda m: m["detections"][0].update(tracking_id=42)),
            ("publish_inference_result", "apcl.inference.results",
             lambda m: m.update(schema_version="2.0")),
        ],
    )
    def test_invalid_payload_raises_and_is_never_produced(self, schemas, method, topic, mutate):
        producer, client = _producer()
        bad = _mutated(topic, mutate)
        with pytest.raises(schemas.MessageSchemaError):
            getattr(producer, method)("0001", "000000", bad)
        assert client.total() == 0

    def test_validation_can_be_disabled(self):
        producer, client = _producer(validate=False)
        bad = _mutated("apcl.sensor.camera", lambda m: m.update(object_uri="file:///x.png"))
        producer.publish_camera("0001", "000000", bad)
        assert len(client.messages("apcl.sensor.camera")) == 1

    def test_validate_is_on_by_default(self, schemas):
        producer, client = _producer()
        with pytest.raises(schemas.MessageSchemaError):
            producer.publish_camera("s", "f", {"schema_version": "1.0"})
        assert client.total() == 0

    def test_flush_delegates_to_client(self):
        producer, client = _producer()
        producer.flush()
        assert client.flush_calls == 1

    def test_publish_dlq_builds_valid_message(self, schemas):
        producer, client = _producer()
        original = {"sequence_id": "0001", "frame_id": "000005", "garbage": True}
        producer.publish_dlq(
            "apcl.sensor.camera", original, "validation_failed: bad intrinsics", retry_count=2
        )
        msgs = client.messages("apcl.pipeline.dlq")
        assert len(msgs) == 1
        _key, msg = msgs[0]
        schemas.validate_message("apcl.pipeline.dlq", msg)
        assert msg["schema_version"] == "1.0"
        assert msg["original_topic"] == "apcl.sensor.camera"
        assert msg["original_payload"] == original
        assert msg["error"] == "validation_failed: bad intrinsics"
        assert msg["retry_count"] == 2
        assert msg["timestamp"] >= 0
        assert client.total() == 1

    def test_publish_dlq_default_retry_count_zero(self):
        producer, client = _producer()
        producer.publish_dlq("apcl.sensor.lidar", {"x": 1}, "boom")
        assert client.messages("apcl.pipeline.dlq")[0][1]["retry_count"] == 0

    def test_publish_dlq_accepts_payload_that_violates_its_own_topic(self):
        producer, client = _producer()
        producer.publish_dlq("apcl.sensor.camera", {"object_uri": "file:///bad.png"}, "bad uri")
        assert len(client.messages("apcl.pipeline.dlq")) == 1


class TestInferencePublisher:
    """Needs cv2 (a declared base dependency; absent from the minimal base env -> skip)."""

    @pytest.fixture()
    def frame(self, tmp_path) -> SensorFrame:
        img = write_png(tmp_path / "000000.png", 64, 48)
        return SensorFrame(
            dataset_id="carla", sequence_id="scn/run1", frame_id="00000000", timestamp=0.0,
            cameras={"rgb": CameraData(image_uri=to_file_uri(img), width=64, height=48)},
        )

    def _publisher(self, client_producer, **kw):
        from src.perception.detection.inference_publisher import InferencePublisher

        pub = InferencePublisher(onnx_path="fake.onnx", producer=client_producer, **kw)
        # One Car at 640-px input coords (cx=320, cy=240, w=100, h=80), score 0.9.
        pub._sess = FakeOnnxSession(lambda _i: [(320.0, 240.0, 100.0, 80.0, 0, 0.9)])
        pub._input_name = "images"
        return pub

    def test_payload_validates_against_inference_schema(self, schemas, frame):
        pytest.importorskip("cv2")
        producer, client = _producer()  # real SensorProducer, validate=True
        pub = self._publisher(producer, model="yolov8n", model_version="v-test")
        dets = pub.process_frame(frame)
        assert len(dets) == 1

        msgs = client.messages("apcl.inference.results")
        assert len(msgs) == 1
        key, payload = msgs[0]
        assert key == "scn/run1"
        schemas.validate_message("apcl.inference.results", payload)
        assert payload["model"] == "yolov8n"
        assert payload["model_version"] == "v-test"
        assert payload["timestamp"] == 0.0
        (d,) = payload["detections"]
        assert (d["class_id"], d["class_name"]) == (0, "Car")
        assert d["confidence"] == pytest.approx(0.9, abs=1e-3)
        # letterbox 64x48 -> 640x480 (scale 10) padded 80 px top/bottom (task 1.5 bug 2):
        # x = (320 -/+ 50) / 10 = 27..37, y = (240 -/+ 40 - 80) / 10 = 12..20
        assert d["bbox_2d"] == pytest.approx([27.0, 12.0, 37.0, 20.0], abs=0.05)
        assert "tracking_id" not in d
        assert "model_path" not in payload and "bbox" not in d  # legacy payload shape is gone

    def test_default_model_identity(self, schemas, frame):
        pytest.importorskip("cv2")
        producer, client = _producer()
        pub = self._publisher(producer)
        pub.process_frame(frame)
        payload = client.messages("apcl.inference.results")[0][1]
        assert payload["model"] == "yolov8n"
        assert payload["model_version"] == "unversioned"
        assert pub.imgsz == 640
        assert pub.conf == 0.25

    def test_frame_without_detections_still_publishes_valid_message(self, schemas, frame):
        pytest.importorskip("cv2")
        producer, client = _producer()
        pub = self._publisher(producer)
        pub._sess = FakeOnnxSession(lambda _i: [])
        assert pub.process_frame(frame) == []
        payload = client.messages("apcl.inference.results")[0][1]
        schemas.validate_message("apcl.inference.results", payload)
        assert payload["detections"] == []
