"""Review fixes for task 1.6 bug 3: layout helper, runtime check, Integral dims, TrackManager."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from datasets.adapters.schema import CameraData, SensorFrame
from datasets.adapters.uri import to_file_uri
from src.perception.detection import inference_publisher
from src.perception.detection.inference_publisher import InferencePublisher, _output_layout
from tests.helpers import FakeOnnxSession, write_png

pytest.importorskip("cv2")

IMG = np.zeros((48, 64, 3), dtype=np.uint8)
NAMES5 = ["a", "b", "c", "d", "e"]


def _pub(sess, class_names=None) -> InferencePublisher:
    kwargs = {} if class_names is None else {"class_names": class_names}
    pub = InferencePublisher(onnx_path="fake.onnx", producer=MagicMock(), **kwargs)
    pub._sess = sess
    pub._input_name = "images"
    return pub


def _frame(tmp_path):
    img = write_png(tmp_path / "x.png", 64, 48)
    return SensorFrame(
        dataset_id="kitti", sequence_id="seq", frame_id="000000", timestamp=0.0,
        cameras={"cam2": CameraData(image_uri=to_file_uri(img), width=64, height=48)},
    )


# ---- 1. shared layout helper
def test_layout_channels_first():
    assert _output_layout([1, 7, 8400]) == (1, 3)


def test_layout_channels_last():
    assert _output_layout([1, 8400, 7]) == (2, 3)


@pytest.mark.parametrize("shape", [[1, 300, 6], (1, 300, 6)])
def test_layout_rejects_end_to_end_export(shape):
    with pytest.raises(ValueError, match="unsupported output layout"):
        _output_layout(shape)


@pytest.mark.parametrize("shape", [[1, 4, 100], [1, 7], [2, 7, 100], [1, 3, 3]])
def test_layout_rejects_other_shapes(shape):
    with pytest.raises(ValueError, match="unsupported output layout"):
        _output_layout(shape)


def test_e2e_declared_shape_raises_at_init_check(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], output_shape=[1, 300, 6])
    with pytest.raises(ValueError, match="unsupported output layout"):
        _pub(sess).infer(_frame(tmp_path), IMG)


def test_transposed_three_class_model_loads_and_decodes(tmp_path):
    sess = FakeOnnxSession(lambda _i: [(320.0, 240.0, 100.0, 80.0, 1, 0.9)], transposed=True)
    dets = _pub(sess).infer(_frame(tmp_path), IMG)
    assert [(d.class_id, d.class_name) for d in dets] == [(1, "Pedestrian")]


def test_transposed_mismatch_raises(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], n_classes=5, transposed=True)
    with pytest.raises(ValueError, match="5"):
        _pub(sess).infer(_frame(tmp_path), IMG)


# ---- 2. runtime check
def test_dynamic_declared_shape_real_mismatch_raises_on_first_run(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], n_classes=5, output_shape=[1, "c", "n"])
    # run() emits the real 5-class output because the declared shape is not static
    pub = _pub(sess)
    with pytest.raises(ValueError, match="5"):
        pub.infer(_frame(tmp_path), IMG)
    assert sess.calls == 1
    with pytest.raises(ValueError):  # not marked done: still raises
        pub.infer(_frame(tmp_path), IMG)


def test_session_without_get_outputs_checked_at_runtime(tmp_path):
    class Bare:
        def run(self, _n, feeds):
            return [np.zeros((1, 9, 16), dtype=np.float32)]

    with pytest.raises(ValueError, match="5"):
        _pub(Bare()).infer(_frame(tmp_path), IMG)


def test_runtime_check_passes_and_runs_once(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], output_shape=[1, "c", "n"])
    pub = _pub(sess)
    pub.infer(_frame(tmp_path), IMG)
    assert pub._classes_checked


# ---- 3. Integral dims, warning on skip
def test_numpy_int_dims_are_checked(tmp_path):
    sess = FakeOnnxSession(lambda _i: [], n_classes=3,
                           output_shape=[np.int64(1), np.int64(9), np.int64(16)])
    with pytest.raises(ValueError, match="5"):
        _pub(sess).infer(_frame(tmp_path), IMG)


def test_skip_of_static_check_logs_warning(tmp_path, caplog):
    sess = FakeOnnxSession(lambda _i: [], output_shape=[1, "c", "n"])
    with caplog.at_level(logging.WARNING, logger=inference_publisher.logger.name):
        _pub(sess).infer(_frame(tmp_path), IMG)
    assert any(r.levelno == logging.WARNING and "skip" in r.message.lower() for r in caplog.records)


# ---- 5. TrackManager
def _tracker(names):
    from src.perception.tracking.tracker_factory import _BoxmotTracker

    return _BoxmotTracker(inner=MagicMock(), class_names=names)


def test_track_manager_class_name_mismatch_raises():
    from src.perception.tracking.track_manager import TrackManager

    pub = _pub(MagicMock(), ["Car", "Truck"])
    with pytest.raises(ValueError, match=r"Car.*Pedestrian.*Cyclist|Pedestrian.*Cyclist.*Car") as ei:
        TrackManager(tracker=_tracker(["Car", "Pedestrian", "Cyclist"]), publisher=pub)
    assert "Truck" in str(ei.value)


def test_track_manager_matching_names_ok():
    from src.perception.tracking.track_manager import TrackManager

    pub = _pub(MagicMock())
    TrackManager(tracker=_tracker(list(pub.class_names)), publisher=pub)
    TrackManager(tracker=_tracker(["x"]))  # no publisher -> nothing to compare
