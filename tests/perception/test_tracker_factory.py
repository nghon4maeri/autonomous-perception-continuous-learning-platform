"""Tests for TrackerFactory — mocks boxmot (see test_tracker_factory_boxmot.py for the real API)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.perception.detection.inference_publisher import Detection
from src.perception.tracking.tracker_factory import (
    SUPPORTED_TRACKERS,
    TrackedObject,
    TrackerFactory,
    _BoxmotTracker,
    _detections_to_numpy,
    _numpy_to_tracked,
)

FAKE_CLASSES = ["Car", "Pedestrian", "Cyclist"]


# ---------------------------------------------------------------------------
# _detections_to_numpy
# ---------------------------------------------------------------------------

class TestDetectionsToNumpy:
    def test_empty_detections(self):
        result = _detections_to_numpy([])
        assert result.shape == (0, 6)
        assert result.dtype == np.float32

    def test_single_detection_shape(self):
        dets = [Detection(0, "Car", 0.9, [100.0, 50.0, 300.0, 200.0])]
        result = _detections_to_numpy(dets)
        assert result.shape == (1, 6)

    def test_values_correct(self):
        dets = [Detection(2, "Cyclist", 0.75, [10.0, 20.0, 110.0, 120.0])]
        result = _detections_to_numpy(dets)
        assert result[0, 0] == pytest.approx(10.0)
        assert result[0, 1] == pytest.approx(20.0)
        assert result[0, 2] == pytest.approx(110.0)
        assert result[0, 3] == pytest.approx(120.0)
        assert result[0, 4] == pytest.approx(0.75)
        assert result[0, 5] == pytest.approx(2.0)

    def test_multiple_detections(self):
        dets = [
            Detection(0, "Car", 0.9, [0, 0, 100, 100]),
            Detection(1, "Pedestrian", 0.6, [200, 100, 250, 300]),
            Detection(2, "Cyclist", 0.4, [300, 50, 400, 200]),
        ]
        result = _detections_to_numpy(dets)
        assert result.shape == (3, 6)


# ---------------------------------------------------------------------------
# _numpy_to_tracked — track_id MUST always be a string
# ---------------------------------------------------------------------------

class TestNumpyToTracked:
    def _make_tracks(self, *rows) -> np.ndarray:
        return np.array(rows, dtype=np.float64)

    def test_track_id_is_string(self):
        tracks = self._make_tracks([10, 20, 200, 300, 42, 0.9, 0, 0])
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids=set())
        assert isinstance(result[0].track_id, str)
        assert result[0].track_id == "42"

    def test_track_id_string_for_large_id(self):
        tracks = self._make_tracks([0, 0, 100, 100, 9999, 0.8, 1, 0])
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids=set())
        assert result[0].track_id == "9999"
        assert isinstance(result[0].track_id, str)

    def test_new_track_flag_set_correctly(self):
        tracks = self._make_tracks(
            [0, 0, 100, 100, 1, 0.9, 0, 0],
            [100, 0, 200, 100, 2, 0.8, 1, 1],
        )
        # Track 1 is new, track 2 was already seen
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids={"2"})
        new_flags = {t.track_id: t.is_new for t in result}
        assert new_flags["1"] is True   # new
        assert new_flags["2"] is False  # was in prev_ids

    def test_class_name_resolved(self):
        tracks = self._make_tracks([0, 0, 100, 100, 1, 0.9, 2, 0])
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids=set())
        assert result[0].class_name == "Cyclist"

    def test_unknown_class_uses_fallback(self):
        tracks = self._make_tracks([0, 0, 100, 100, 1, 0.9, 99, 0])
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids=set())
        assert result[0].class_name == "cls99"

    def test_empty_tracks(self):
        tracks = np.empty((0, 8), dtype=np.float64)
        result = _numpy_to_tracked(tracks, FAKE_CLASSES, prev_ids=set())
        assert result == []


# ---------------------------------------------------------------------------
# _BoxmotTracker
# ---------------------------------------------------------------------------

def _make_mock_inner(output: np.ndarray | None = None):
    inner = MagicMock()
    if output is None:
        output = np.array([[10, 20, 200, 300, 1, 0.9, 0, 0]], dtype=np.float64)
    inner.update.return_value = output
    return inner


class TestBoxmotTracker:
    def test_update_returns_tracked_objects(self):
        inner = _make_mock_inner()
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        img = np.zeros((375, 1242, 3), dtype=np.uint8)
        dets = [Detection(0, "Car", 0.9, [10, 20, 200, 300])]
        result = tracker.update(dets, img)
        assert len(result) == 1
        assert isinstance(result[0], TrackedObject)

    def test_track_id_always_string(self):
        inner = _make_mock_inner(np.array([[0, 0, 100, 100, 7, 0.8, 0, 0]], dtype=np.float64))
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        img = np.zeros((375, 1242, 3), dtype=np.uint8)
        result = tracker.update([], img)
        assert isinstance(result[0].track_id, str)

    def test_empty_tracker_output_returns_empty_list(self):
        inner = _make_mock_inner(np.empty((0, 8), dtype=np.float64))
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        result = tracker.update([], np.zeros((375, 1242, 3), dtype=np.uint8))
        assert result == []

    def test_none_tracker_output_returns_empty_list(self):
        inner = _make_mock_inner(None)
        inner.update.return_value = None
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        result = tracker.update([], np.zeros((375, 1242, 3), dtype=np.uint8))
        assert result == []

    def test_reset_clears_prev_ids(self):
        inner = _make_mock_inner()
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        img = np.zeros((375, 1242, 3), dtype=np.uint8)
        tracker.update([], img)  # populates _prev_ids
        tracker.reset()
        assert tracker._prev_ids == set()

    def test_tracker_exception_returns_empty(self):
        inner = MagicMock()
        inner.update.side_effect = RuntimeError("mock crash")
        tracker = _BoxmotTracker(inner=inner, class_names=FAKE_CLASSES)
        result = tracker.update([], np.zeros((10, 10, 3), dtype=np.uint8))
        assert result == []


# ---------------------------------------------------------------------------
# TrackerFactory
# ---------------------------------------------------------------------------

class TestTrackerFactory:
    def test_unknown_tracker_raises(self):
        with pytest.raises(ValueError, match="Unknown tracker"):
            TrackerFactory.create("deeptrack", class_names=FAKE_CLASSES)

    def test_boxmot_import_error_raised_clearly(self):
        with patch.dict("sys.modules", {"boxmot": None}), pytest.raises(ImportError, match="boxmot"):
            TrackerFactory.create("bytetrack", class_names=FAKE_CLASSES)

    @pytest.mark.parametrize("name", sorted(SUPPORTED_TRACKERS))
    def test_all_supported_trackers_create_wrapper(self, name):
        mock_boxmot = MagicMock()
        mock_boxmot.ByteTrack = MagicMock(return_value=MagicMock())
        mock_boxmot.OcSort = MagicMock(return_value=MagicMock())
        mock_boxmot.BotSort = MagicMock(return_value=MagicMock())

        with patch.dict("sys.modules", {"boxmot": mock_boxmot}):
            tracker = TrackerFactory.create(name, class_names=FAKE_CLASSES)
        assert isinstance(tracker, _BoxmotTracker)

    def test_no_legacy_class_names_are_used(self):
        """boxmot 26 exposes ByteTrack/OcSort/BotSort only; legacy aliases must not be probed."""
        mock_boxmot = MagicMock(spec=["ByteTrack", "OcSort", "BotSort", "ByteTrackConfig",
                                      "OcSortConfig", "BotSortConfig", "ReIDConfig"])
        for cls in ("ByteTrack", "OcSort", "BotSort"):
            setattr(mock_boxmot, cls, MagicMock(return_value=MagicMock()))
        with patch.dict("sys.modules", {"boxmot": mock_boxmot}):
            for name in sorted(SUPPORTED_TRACKERS):
                assert isinstance(TrackerFactory.create(name, class_names=FAKE_CLASSES), _BoxmotTracker)

    def test_device_is_never_passed_to_bytetrack_or_ocsort(self):
        mock_boxmot = MagicMock()
        with patch.dict("sys.modules", {"boxmot": mock_boxmot}):
            TrackerFactory.create("bytetrack", class_names=FAKE_CLASSES, device="cuda:0")
            TrackerFactory.create("ocsort", class_names=FAKE_CLASSES, device="cuda:0")
        assert "device" not in mock_boxmot.ByteTrack.call_args.kwargs
        assert "device" not in mock_boxmot.OcSort.call_args.kwargs

    def test_botsort_without_reid_disables_embeddings(self):
        mock_boxmot = MagicMock()
        with patch.dict("sys.modules", {"boxmot": mock_boxmot}):
            TrackerFactory.create("botsort", class_names=FAKE_CLASSES)
        cfg_kwargs = mock_boxmot.BotSortConfig.from_mapping.call_args.args[0]
        assert cfg_kwargs["use_embeddings"] is False
        assert mock_boxmot.BotSort.call_args.kwargs.get("reid") is None

    def test_botsort_with_reid_weights_builds_reid_config(self):
        mock_boxmot = MagicMock()
        with patch.dict("sys.modules", {"boxmot": mock_boxmot}):
            TrackerFactory.create("botsort", class_names=FAKE_CLASSES,
                                  reid_weights="/w/osnet.pt", device="cuda:0")
        reid_call = mock_boxmot.ReIDConfig.call_args
        assert str(reid_call.args[0]) == "/w/osnet.pt"
        assert reid_call.kwargs["device"] == "cuda:0"
        assert reid_call.kwargs["allow_download"] is False
        assert mock_boxmot.BotSort.call_args.kwargs["reid"] is mock_boxmot.ReIDConfig.return_value

    def test_supported_trackers_set(self):
        assert "bytetrack" in SUPPORTED_TRACKERS
        assert "ocsort" in SUPPORTED_TRACKERS
        assert "botsort" in SUPPORTED_TRACKERS
