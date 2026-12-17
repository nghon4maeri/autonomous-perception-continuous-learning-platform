"""Tests for SAMWrapper — mocks sam2 so no installation required."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.perception.segmentation.sam_wrapper import (
    DEFAULT_MODEL_ID,
    SAMWrapper,
    SegmentationResult,
    _VRAM_ESTIMATES_MB,
)


# ---------------------------------------------------------------------------
# SegmentationResult
# ---------------------------------------------------------------------------

class TestSegmentationResult:
    def test_mask_is_bool(self):
        mask = np.zeros((375, 1242), dtype=bool)
        result = SegmentationResult(mask=mask, score=0.95, bbox=[0, 0, 100, 100])
        assert result.mask.dtype == bool

    def test_track_id_defaults_none(self):
        result = SegmentationResult(
            mask=np.zeros((10, 10), dtype=bool), score=0.8, bbox=[0, 0, 10, 10]
        )
        assert result.track_id is None


# ---------------------------------------------------------------------------
# VRAM capacity planning
# ---------------------------------------------------------------------------

class TestVRAMCapacity:
    def test_hiera_small_estimate(self):
        sam = SAMWrapper(model_id="facebook/sam2.1-hiera-small")
        assert sam.estimate_vram_mb() == 2500

    def test_hiera_large_estimate(self):
        sam = SAMWrapper(model_id="facebook/sam2.1-hiera-large")
        assert sam.estimate_vram_mb() == 6000

    def test_unknown_model_defaults_to_2500(self):
        sam = SAMWrapper(model_id="some-unknown/model")
        assert sam.estimate_vram_mb() == 2500

    def test_is_safe_to_load_enough_vram(self):
        sam = SAMWrapper(model_id="facebook/sam2.1-hiera-small")
        assert sam.is_safe_to_load(available_vram_mb=4000) is True

    def test_is_safe_to_load_insufficient_vram(self):
        sam = SAMWrapper(model_id="facebook/sam2.1-hiera-small")
        # 2500 MB model + 500 MB headroom = 3000 MB required; 2800 insufficient
        assert sam.is_safe_to_load(available_vram_mb=2800) is False

    def test_hiera_large_needs_more_than_6gb(self):
        sam = SAMWrapper(model_id="facebook/sam2.1-hiera-large")
        # RTX 4060 has 8GB — large model (6000+500=6500 MB required) fits, barely
        assert sam.is_safe_to_load(available_vram_mb=7000) is True
        assert sam.is_safe_to_load(available_vram_mb=6000) is False


# ---------------------------------------------------------------------------
# segment_boxes — mocked predictor
# ---------------------------------------------------------------------------

def _make_mock_predictor(h: int = 375, w: int = 1242) -> MagicMock:
    pred = MagicMock()
    # SAM predict output: masks (1, H, W), scores (1,), logits (1, 256, 256)
    pred.predict.return_value = (
        np.ones((1, h, w), dtype=bool),
        np.array([0.95]),
        np.zeros((1, 256, 256)),
    )
    return pred


class TestSegmentBoxes:
    def test_empty_boxes_returns_empty(self):
        sam = SAMWrapper()
        result = sam.segment_boxes(np.zeros((375, 1242, 3), dtype=np.uint8), boxes=[])
        assert result == []

    def test_returns_one_result_per_box(self):
        sam = SAMWrapper()
        sam._predictor = _make_mock_predictor()
        boxes = [[10, 20, 200, 300], [300, 50, 500, 200]]
        with patch("src.perception.segmentation.sam_wrapper.torch") as mock_torch:
            mock_torch.inference_mode.return_value.__enter__ = MagicMock(return_value=None)
            mock_torch.inference_mode.return_value.__exit__ = MagicMock(return_value=False)
            result = sam.segment_boxes(np.zeros((375, 1242, 3), dtype=np.uint8), boxes)
        assert len(result) == 2

    def test_mask_shape_matches_image(self):
        sam = SAMWrapper()
        sam._predictor = _make_mock_predictor(h=375, w=1242)
        with patch("src.perception.segmentation.sam_wrapper.torch") as mock_torch:
            mock_torch.inference_mode.return_value.__enter__ = MagicMock(return_value=None)
            mock_torch.inference_mode.return_value.__exit__ = MagicMock(return_value=False)
            results = sam.segment_boxes(np.zeros((375, 1242, 3), dtype=np.uint8), [[0, 0, 100, 100]])
        assert results[0].mask.shape == (375, 1242)
        assert results[0].mask.dtype == bool

    def test_sam_unavailable_returns_empty_masks(self):
        sam = SAMWrapper()
        # Simulate ImportError when loading SAM
        with patch.object(sam, "_get_predictor", side_effect=ImportError("sam2 not installed")):
            img = np.zeros((375, 1242, 3), dtype=np.uint8)
            results = sam.segment_boxes(img, [[0, 0, 100, 100]])
        # Empty mask returned — pipeline does not crash
        assert len(results) == 1
        assert results[0].score == 0.0
        assert results[0].mask.shape == (375, 1242)
        assert not results[0].mask.any()   # all False


# ---------------------------------------------------------------------------
# unload
# ---------------------------------------------------------------------------

class TestUnload:
    def test_unload_clears_predictor(self):
        sam = SAMWrapper()
        sam._predictor = MagicMock()
        with patch("src.perception.segmentation.sam_wrapper.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            sam.unload()
        assert sam._predictor is None

    def test_unload_clears_video_predictor(self):
        sam = SAMWrapper()
        sam._video_predictor = MagicMock()
        with patch("src.perception.segmentation.sam_wrapper.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            sam.unload()
        assert sam._video_predictor is None


# ---------------------------------------------------------------------------
# TrackManager integration (lightweight — no live tracker)
# ---------------------------------------------------------------------------

class TestTrackManager:
    def test_reset_between_sequences_clears_prev_ids(self):
        from src.perception.tracking.tracker_factory import _BoxmotTracker
        from src.perception.tracking.track_manager import TrackManager

        inner = MagicMock()
        inner.update.return_value = np.array(
            [[10, 20, 200, 300, 5, 0.9, 0, 0]], dtype=np.float64
        )
        tracker = _BoxmotTracker(inner=inner, class_names=["Car", "Pedestrian", "Cyclist"])
        manager = TrackManager(tracker=tracker)

        # Simulate processing a frame
        from datasets.adapters.schema import CameraData, SensorFrame
        frame = SensorFrame(
            dataset_id="kitti", sequence_id="seq_001", frame_id="000000",
            timestamp=0.0,
            cameras={"cam2": CameraData(image_uri="/tmp/fake.png", width=1242, height=375)},
        )
        manager.process_frame(frame, np.zeros((375, 1242, 3), dtype=np.uint8))
        assert tracker._prev_ids == {"5"}

        # Reset between sequences
        manager.reset()
        assert tracker._prev_ids == set()

    def test_sequence_change_without_reset_logs_warning(self, caplog):
        import logging
        from src.perception.tracking.tracker_factory import _BoxmotTracker
        from src.perception.tracking.track_manager import TrackManager
        from datasets.adapters.schema import CameraData, SensorFrame

        inner = MagicMock()
        inner.update.return_value = np.empty((0, 8), dtype=np.float64)
        tracker = _BoxmotTracker(inner=inner, class_names=["Car"])
        manager = TrackManager(tracker=tracker)

        frame1 = SensorFrame(
            dataset_id="kitti", sequence_id="seq_001", frame_id="000000",
            timestamp=0.0,
            cameras={"cam2": CameraData(image_uri="/tmp/x.png", width=1242, height=375)},
        )
        frame2 = SensorFrame(
            dataset_id="kitti", sequence_id="seq_002", frame_id="000000",
            timestamp=0.0,
            cameras={"cam2": CameraData(image_uri="/tmp/x.png", width=1242, height=375)},
        )
        with caplog.at_level(logging.WARNING):
            manager.process_frame(frame1, np.zeros((375, 1242, 3), dtype=np.uint8))
            manager.process_frame(frame2, np.zeros((375, 1242, 3), dtype=np.uint8))

        assert any("reset()" in r.message for r in caplog.records)

    def test_annotations_have_string_tracking_id(self):
        from src.perception.tracking.tracker_factory import _BoxmotTracker
        from src.perception.tracking.track_manager import TrackManager
        from datasets.adapters.schema import CameraData, SensorFrame

        inner = MagicMock()
        inner.update.return_value = np.array(
            [[10, 20, 200, 300, 42, 0.9, 0, 0]], dtype=np.float64
        )
        tracker = _BoxmotTracker(inner=inner, class_names=["Car", "Pedestrian", "Cyclist"])
        manager = TrackManager(tracker=tracker)
        frame = SensorFrame(
            dataset_id="kitti", sequence_id="seq_001", frame_id="000001",
            timestamp=0.1,
            cameras={"cam2": CameraData(image_uri="/tmp/fake.png", width=1242, height=375)},
        )
        result = manager.process_frame(frame, np.zeros((375, 1242, 3), dtype=np.uint8))

        for ann in result.annotations:
            assert isinstance(ann.tracking_id, str), "tracking_id must be a string"
