"""Task 1.5 bug 3: infer/publish split so tracking_id reaches apcl.inference.results."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from datasets.adapters.schema import CameraData, SensorFrame
from src.perception.detection.inference_publisher import InferencePublisher
from src.platform.ingestion.kafka_producer import SensorProducer
from tests.helpers import FakeKafkaClient, FakeOnnxSession

cv2 = pytest.importorskip("cv2")


def _pub(producer=None) -> InferencePublisher:
    pub = InferencePublisher(onnx_path="fake.onnx", producer=producer or MagicMock())
    pub._input_name = "images"
    return pub


# ------------------------------------------------------------------ bug 3


def _frame(frame_id="000000") -> SensorFrame:
    return SensorFrame(
        dataset_id="kitti", sequence_id="seq", frame_id=frame_id, timestamp=float(int(frame_id)),
        cameras={"cam2": CameraData(image_uri="file:///tmp/x.png", width=1242, height=375)},
    )


def _two_cars(_call):
    # letterbox coords on a 1242x375 image: two well-separated boxes
    return [(200.0, 300.0, 60.0, 40.0, 0, 0.9), (450.0, 320.0, 80.0, 50.0, 0, 0.8)]


def _wire():
    client = FakeKafkaClient()
    pub = _pub(SensorProducer(bootstrap_servers="x:1", client=client))
    pub._sess = FakeOnnxSession(_two_cars)
    return pub, client


IMG = np.zeros((375, 1242, 3), dtype=np.uint8)


def test_infer_does_not_publish():
    pub, client = _wire()
    dets = pub.infer(_frame(), IMG)
    assert len(dets) == 2
    assert client.messages("apcl.inference.results") == []


def test_publish_sends_exactly_one_message():
    pub, client = _wire()
    pub.publish(_frame(), pub.infer(_frame(), IMG))
    assert len(client.messages("apcl.inference.results")) == 1


def _tracker_returning(rows):
    from src.perception.tracking.tracker_factory import _BoxmotTracker

    inner = MagicMock()
    inner.update.return_value = np.array(rows, dtype=np.float64)
    return _BoxmotTracker(inner=inner, class_names=["Car", "Pedestrian", "Cyclist"])


def test_track_manager_publishes_once_with_string_tracking_ids():
    from src.perception.tracking.track_manager import TrackManager

    pub, client = _wire()
    # Kalman-smoothed boxes (differ from the detections) and swapped order: matching must use det_ind
    tracker = _tracker_returning([
        [455, 322, 535, 372, 9, 0.8, 0, 1],
        [190, 280, 250, 320, 7, 0.9, 0, 0],
    ])
    manager = TrackManager(tracker=tracker, publisher=pub)
    manager.process_frame(_frame("000000"), IMG)
    manager.process_frame(_frame("000001"), IMG)

    msgs = client.messages("apcl.inference.results")
    assert len(msgs) == 2  # one per frame, no duplicate publish
    assert [k for k, _ in msgs] == ["seq/000000", "seq/000001"]
    dets = msgs[0][1]["detections"]
    assert len(dets) == 2
    assert all(isinstance(d["tracking_id"], str) for d in dets)
    by_conf = {round(d["confidence"], 1): d["tracking_id"] for d in dets}
    assert by_conf == {0.9: "7", 0.8: "9"}


def test_detection_without_track_has_no_tracking_id():
    from src.perception.tracking.track_manager import TrackManager

    pub, client = _wire()
    manager = TrackManager(tracker=_tracker_returning([[190, 280, 250, 320, 7, 0.9, 0, 0]]), publisher=pub)
    manager.process_frame(_frame(), IMG)
    dets = client.messages("apcl.inference.results")[0][1]["detections"]
    assert sorted("tracking_id" in d for d in dets) == [False, True]


def test_no_tracker_path_still_publishes_without_tracking_id():
    pub, client = _wire()
    cv = pytest.importorskip("cv2")
    import tempfile
    from pathlib import Path

    from datasets.adapters.uri import to_file_uri
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.png"
        cv.imwrite(str(p), IMG)
        frame = SensorFrame(
            dataset_id="kitti", sequence_id="seq", frame_id="000000", timestamp=0.0,
            cameras={"cam2": CameraData(image_uri=to_file_uri(p), width=1242, height=375)},
        )
        assert len(pub.process_frame(frame)) == 2
    (msg,) = [m for _, m in client.messages("apcl.inference.results")]
    assert all("tracking_id" not in d for d in msg["detections"])


@pytest.mark.parametrize("name", ["bytetrack", "ocsort"])
def test_real_boxmot_det_ind_points_at_the_input_row(name):
    pytest.importorskip("boxmot")
    from src.common.types import Detection
    from src.perception.tracking.tracker_factory import TrackerFactory

    tracker = TrackerFactory.create(name, class_names=["Car", "Pedestrian"])
    out = []
    for f in range(5):
        dets = [
            Detection(0, "Car", 0.9, (100 + 5 * f, 100, 200 + 5 * f, 250)),
            Detection(1, "Pedestrian", 0.8, (400, 100, 480, 300)),
        ]
        out = tracker.update(dets, IMG)
    assert {t.class_name: t.det_index for t in out} == {"Car": 0, "Pedestrian": 1}
