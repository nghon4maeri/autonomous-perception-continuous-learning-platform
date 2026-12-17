"""Review regression: a bad image_uri must not abort a sequence (warn + skip, as before 0.3)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from datasets.adapters.schema import CameraData, SensorFrame
from src.perception.detection.inference_publisher import InferencePublisher


def _frame(uri: str) -> SensorFrame:
    return SensorFrame(dataset_id="kitti", sequence_id="0001", frame_id="000000", timestamp=0.0,
                       cameras={"cam2": CameraData(image_uri=uri, width=10, height=10)})


@pytest.mark.parametrize("uri", [
    "/tmp/not-a-uri.png",                                   # policy violation
    "file:///data/seg.tfrecord#frame=3&sensor=front",       # container URI (Waymo)
])
def test_unusable_uri_is_skipped_not_raised(uri, caplog):
    pub = InferencePublisher(onnx_path="m.onnx", producer=MagicMock())
    pub._sess = MagicMock()  # skip real ONNX session
    assert pub.process_frame(_frame(uri)) == []
    pub.producer.publish_inference_result.assert_not_called()
    pub._sess.run.assert_not_called()
    assert caplog.records, "a warning should explain why the frame was skipped"
