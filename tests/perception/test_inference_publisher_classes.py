"""Task 1.6 bug 3: one YOLO_CLASSES source; InferencePublisher takes class_names and checks nc."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from datasets.adapters.schema import CameraData, SensorFrame
from src.perception.detection import data_adapter, inference_publisher
from src.perception.detection.inference_publisher import InferencePublisher
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from tests.helpers import FakeKafkaClient, FakeOnnxSession, write_png

pytest.importorskip("cv2")

FOUR = ["Car", "Pedestrian", "Cyclist", "Truck"]


def _pub(sess, class_names=None, producer=None) -> InferencePublisher:
    kwargs = {} if class_names is None else {"class_names": class_names}
    pub = InferencePublisher(onnx_path="fake.onnx", producer=producer or MagicMock(), **kwargs)
    pub._sess = sess
    pub._input_name = "images"
    return pub


def _frame(tmp_path):
    from datasets.adapters.uri import to_file_uri

    img = write_png(tmp_path / "x.png", 64, 48)
    return SensorFrame(
        dataset_id="kitti", sequence_id="seq", frame_id="000000", timestamp=0.0,
        cameras={"cam2": CameraData(image_uri=to_file_uri(img), width=64, height=48)},
    )


def test_single_source_of_truth():
    mod_list = getattr(inference_publisher, "YOLO_CLASSES", data_adapter.YOLO_CLASSES)
    assert mod_list is data_adapter.YOLO_CLASSES
    assert "YOLO_CLASSES = [" not in Path(inference_publisher.__file__).read_text()


def test_default_equals_data_adapter_list():
    pub = InferencePublisher(onnx_path="fake.onnx", producer=MagicMock())
    assert list(pub.class_names) == list(data_adapter.YOLO_CLASSES)


def test_custom_class_names_in_kafka_message(tmp_path):
    client = FakeKafkaClient()
    producer = SensorProducer(bootstrap_servers="x:1", client=client)
    sess = FakeOnnxSession(lambda _i: [(320.0, 240.0, 100.0, 80.0, 3, 0.9)], n_classes=4)
    pub = _pub(sess, FOUR, producer)
    dets = pub.process_frame(_frame(tmp_path))
    assert [d.class_name for d in dets] == ["Truck"]
    ((_, msg),) = client.messages(TOPICS["inference"])
    assert msg["detections"][0]["class_name"] == "Truck"
    assert msg["detections"][0]["class_id"] == 3


def test_class_count_mismatch_raises(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], n_classes=3)
    pub = _pub(sess, FOUR)
    with pytest.raises(ValueError, match=r"3.*4|4.*3"):
        pub.process_frame(_frame(tmp_path))


def test_default_names_vs_wider_model_raises(tmp_path):
    pub = _pub(FakeOnnxSession(lambda _i: [], n_classes=5))
    with pytest.raises(ValueError, match="5"):
        pub.infer(_frame(tmp_path), __import__("numpy").zeros((48, 64, 3), "uint8"))


@pytest.mark.parametrize("shape", [[1, "channels", 8400], [1, None, 8400], [1, 7]])
def test_dynamic_or_unknown_dim_skips_check(tmp_path, shape, caplog):
    sess = FakeOnnxSession(lambda _i: [], n_classes=3, output_shape=shape)
    pub = _pub(sess)  # default 3 names match the real 3-class output
    with caplog.at_level(logging.WARNING, logger=inference_publisher.logger.name):
        assert pub.process_frame(_frame(tmp_path)) == []
    assert any("skip" in r.message.lower() for r in caplog.records)
