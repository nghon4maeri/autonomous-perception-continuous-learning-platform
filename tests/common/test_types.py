"""Phase 0.2 — runtime types in src/common/types.py (the design notes P0-3)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from datasets.adapters.schema import CoordinateFrame
from src.common.types import Detection, FusedTrack, TrackedObject


class TestDetection:
    def test_bbox_coerced_to_tuple_and_frozen(self):
        d = Detection(class_id=0, class_name="Car", confidence=0.9, bbox=[1, 2, 3, 4])
        assert d.bbox == (1.0, 2.0, 3.0, 4.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            d.confidence = 0.1  # type: ignore[misc]

    def test_bbox_must_have_four_values(self):
        with pytest.raises(ValueError):
            Detection(class_id=0, class_name="Car", confidence=0.9, bbox=(1, 2, 3))

    def test_legacy_import_path_still_works(self):
        from src.perception.detection.inference_publisher import Detection as Legacy

        assert Legacy is Detection


class TestTrackedObject:
    def test_int_track_id_coerced_to_str(self):
        t = TrackedObject(track_id=7, class_id=0, class_name="Car", confidence=0.8,
                          bbox=(0, 0, 1, 1))
        assert t.track_id == "7"
        assert isinstance(t.track_id, str)

    def test_empty_track_id_rejected(self):
        with pytest.raises(ValueError):
            TrackedObject(track_id="", class_id=0, class_name="Car", confidence=0.8,
                          bbox=(0, 0, 1, 1))

    def test_legacy_import_path_still_works(self):
        from src.perception.tracking.tracker_factory import TrackedObject as Legacy

        assert Legacy is TrackedObject


class TestFusedTrack:
    def _make(self, cov=None, frame=CoordinateFrame.ODOM):
        return FusedTrack(
            track_id="3", class_name="Car",
            position=np.array([1.0, 2.0]), velocity=np.array([0.5, 0.0]),
            covariance=np.eye(4) if cov is None else cov,
            last_update_timestamp=1.0, coordinate_frame=frame,
        )

    def test_default_frame_is_odom(self):
        t = FusedTrack(track_id="1", class_name="Car", position=np.zeros(2),
                       velocity=np.zeros(2), covariance=np.eye(4), last_update_timestamp=0.0)
        assert t.coordinate_frame == CoordinateFrame.ODOM

    def test_non_pd_covariance_rejected(self):
        cov = np.eye(4)
        cov[0, 0] = -1.0
        with pytest.raises(ValueError, match="positive definite"):
            self._make(cov=cov)

    def test_asymmetric_covariance_rejected(self):
        cov = np.eye(4)
        cov[0, 1] = 0.5
        with pytest.raises(ValueError):
            self._make(cov=cov)

    def test_wrong_shapes_rejected(self):
        with pytest.raises(ValueError):
            self._make(cov=np.eye(3))

    def test_moving_frame_rejected(self):
        # the design notes Plan 5a: constant-velocity state must live in a fixed frame
        with pytest.raises(ValueError):
            self._make(frame=CoordinateFrame.BASE_LINK)
