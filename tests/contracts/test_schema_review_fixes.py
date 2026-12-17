"""Regression tests for review findings on task 1.1 (non-finite numbers, delivery accounting,
inference publisher DLQ/clamp). No broker, no cv2 (a stub cv2 is injected where needed)."""

from __future__ import annotations

import copy
import math
import sys
import types

import numpy as np
import pytest

from datasets.adapters.schema import CameraData, SensorFrame
from datasets.adapters.uri import to_file_uri
from tests.contracts.test_kafka_schemas import GOOD
from tests.helpers import FakeKafkaClient, FakeOnnxSession, write_png


@pytest.fixture()
def schemas():
    from src.platform.ingestion import schemas as mod

    return mod


# ------------------------------------------------------------- 4: non-finite numbers


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_validate_message_rejects_non_finite_top_level(schemas, bad):
    msg = copy.deepcopy(GOOD["apcl.sensor.camera"])
    msg["timestamp"] = bad
    with pytest.raises(schemas.MessageSchemaError, match="timestamp"):
        schemas.validate_message("apcl.sensor.camera", msg)


def test_validate_message_rejects_non_finite_nested(schemas):
    msg = copy.deepcopy(GOOD["apcl.sensor.camera"])
    msg["intrinsic_matrix"][0][0] = math.nan
    with pytest.raises(schemas.MessageSchemaError, match="intrinsic_matrix"):
        schemas.validate_message("apcl.sensor.camera", msg)
    inf = copy.deepcopy(GOOD["apcl.inference.results"])
    inf["detections"][0]["bbox_2d"][2] = math.inf
    with pytest.raises(schemas.MessageSchemaError, match="detections"):
        schemas.validate_message("apcl.inference.results", inf)


def test_validate_message_rejects_non_finite_in_free_form_dlq_payload(schemas):
    msg = copy.deepcopy(GOOD["apcl.pipeline.dlq"])
    msg["original_payload"] = {"x": [1, {"y": math.nan}]}
    with pytest.raises(schemas.MessageSchemaError):
        schemas.validate_message("apcl.pipeline.dlq", msg)


def test_producer_never_serialises_nan_even_without_validation():
    from src.platform.ingestion.kafka_producer import SensorProducer

    client = FakeKafkaClient()
    p = SensorProducer(bootstrap_servers="x:1", client=client, validate=False)
    bad = copy.deepcopy(GOOD["apcl.sensor.camera"])
    bad["timestamp"] = math.nan
    with pytest.raises(ValueError):
        p.publish_camera("s", "f", bad)
    assert client.total() == 0


def test_publish_dlq_accepts_payload_with_non_finite_values():
    from src.platform.ingestion.kafka_producer import SensorProducer

    client = FakeKafkaClient()
    p = SensorProducer(bootstrap_servers="x:1", client=client)
    p.publish_dlq("apcl.sensor.camera", {"timestamp": math.nan, "sequence_id": "s", "frame_id": "f"}, "bad")
    (key, msg), = client.messages("apcl.pipeline.dlq")
    assert key == "s/f"
    assert msg["original_payload"]["timestamp"] == "nan"


# ------------------------------------------------------------- 8: delivery accounting


class _AsyncClient:
    """Delivery results arrive on poll()/flush(), like confluent_kafka. `fail` = failing keys."""

    def __init__(self, fail_all=False, stuck=0):
        self.fail_all = fail_all
        self.stuck = stuck
        self._queue = []

    def produce(self, topic, key=None, value=None, on_delivery=None, **_):
        self._queue.append(on_delivery)

    def _deliver(self):
        q, self._queue = self._queue, []
        for cb in q:
            if self.fail_all:
                cb("boom", None)
            else:
                msg = types.SimpleNamespace(topic=lambda: "t", partition=lambda: 0, offset=lambda: 1)
                cb(None, msg)

    def poll(self, timeout=0):
        self._deliver()
        return 0

    def flush(self, timeout=None):
        self._deliver()
        return self.stuck


def _cam():
    return copy.deepcopy(GOOD["apcl.sensor.camera"])


def test_flush_returns_zero_when_everything_delivered():
    from src.platform.ingestion.kafka_producer import SensorProducer

    p = SensorProducer(bootstrap_servers="x:1", client=_AsyncClient())
    p.publish_camera("s", "f", _cam())
    assert p.flush() == 0
    assert p.delivery_errors == 0


def test_delivery_errors_counted_and_reported_by_flush_once():
    from src.platform.ingestion.kafka_producer import SensorProducer

    p = SensorProducer(bootstrap_servers="x:1", client=_AsyncClient(fail_all=True))
    p.publish_camera("s", "f1", _cam())
    p.publish_camera("s", "f2", _cam())
    assert p.flush() == 2
    assert p.flush() == 0  # errors are "since last flush"


def test_flush_adds_pending_to_errors():
    from src.platform.ingestion.kafka_producer import SensorProducer

    p = SensorProducer(bootstrap_servers="x:1", client=_AsyncClient(fail_all=True, stuck=3))
    p.publish_camera("s", "f1", _cam())
    assert p.flush() == 4


# ------------------------------------------------------------- 5: InferencePublisher


@pytest.fixture()
def stub_cv2(monkeypatch):
    fake = types.ModuleType("cv2")
    fake.COLOR_BGR2RGB = 4
    fake.imread = lambda _p: np.zeros((48, 64, 3), dtype=np.uint8)
    fake.resize = lambda img, size: np.zeros((size[1], size[0], 3), dtype=np.uint8)
    fake.cvtColor = lambda img, _code: img
    monkeypatch.setitem(sys.modules, "cv2", fake)


def _frame(tmp_path, frame_id="000000"):
    img = write_png(tmp_path / "000000.png", 64, 48)
    return SensorFrame(
        dataset_id="carla", sequence_id="s", frame_id=frame_id, timestamp=0.0,
        cameras={"rgb": CameraData(image_uri=to_file_uri(img), width=64, height=48)},
    )


def _publisher(producer):
    from src.perception.detection.inference_publisher import InferencePublisher

    pub = InferencePublisher(onnx_path="fake.onnx", producer=producer)
    pub._input_name = "images"
    return pub


def test_invalid_inference_message_goes_to_dlq_and_detections_still_returned(stub_cv2, tmp_path):
    from src.platform.ingestion.kafka_producer import SensorProducer

    client = FakeKafkaClient()
    pub = _publisher(SensorProducer(bootstrap_servers="x:1", client=client))
    pub._sess = FakeOnnxSession(lambda _i: [(320.0, 240.0, 100.0, 80.0, 0, 0.9)])
    dets = pub.process_frame(_frame(tmp_path, frame_id=""))  # empty frame_id violates the schema
    assert len(dets) == 1
    assert client.messages("apcl.inference.results") == []
    (_k, dlq), = client.messages("apcl.pipeline.dlq")
    assert dlq["original_topic"] == "apcl.inference.results"
    assert "frame_id" in dlq["error"]
    assert dlq["original_payload"]["sequence_id"] == "s"


def test_confidence_is_clamped_to_unit_interval(stub_cv2, tmp_path, schemas):
    from src.platform.ingestion.kafka_producer import SensorProducer

    client = FakeKafkaClient()
    pub = _publisher(SensorProducer(bootstrap_servers="x:1", client=client))
    over = float(np.float32(1.0000001))
    assert over > 1.0
    pub._sess = FakeOnnxSession(lambda _i: [(320.0, 240.0, 100.0, 80.0, 0, over)])
    pub.process_frame(_frame(tmp_path))
    (_k, msg), = client.messages("apcl.inference.results")
    assert msg["detections"][0]["confidence"] == 1.0
    assert client.messages("apcl.pipeline.dlq") == []


def test_builder_clamps_confidence_both_sides(schemas):
    from src.common.types import Detection

    msg = schemas.build_inference_message(
        sequence_id="s", frame_id="f", timestamp=0.0, model="m", model_version="v",
        detections=[Detection(0, "Car", 1.2, (1, 2, 3, 4)), Detection(0, "Car", -0.1, (1, 2, 3, 4))],
    )
    assert [d["confidence"] for d in msg["detections"]] == [1.0, 0.0]
