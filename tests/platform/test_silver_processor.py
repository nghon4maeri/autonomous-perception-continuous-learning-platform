"""Tests for SilverProcessor — mocks boto3 so no live MinIO needed."""

from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import Any

import pytest

from src.platform.storage.silver_processor import SilverProcessor


@dataclass
class _FakeFrame:
    frame_id: str = "000000"
    sequence_id: str = "seq_001"
    dataset_id: str = "kitti"

    def model_dump(self) -> dict:
        return {"frame_id": self.frame_id, "sequence_id": self.sequence_id}


@pytest.fixture()
def mock_s3(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr("src.platform.storage.silver_processor.get_client", lambda: client)
    return client


class TestSilverProcessor:
    def test_write_frame_no_validation_fn(self, mock_s3):
        proc = SilverProcessor(dataset_id="kitti", split="train")
        result = proc.write_frame(_FakeFrame(), sequence_id="seq_001", frame_id="000000")
        assert mock_s3.put_object.called
        assert result.validation_issues == []
        assert "kitti/train/seq_001/000000.json" == result.key

    def test_write_frame_with_passing_validation(self, mock_s3):
        proc = SilverProcessor(dataset_id="kitti", split="val")
        result = proc.write_frame(
            _FakeFrame(), sequence_id="seq_002", frame_id="000001",
            validate_fn=lambda f: []  # no issues
        )
        assert result.key == "kitti/val/seq_002/000001.json"

    def test_write_frame_validation_failure_raises(self, mock_s3):
        proc = SilverProcessor(dataset_id="kitti", split="train")
        with pytest.raises(ValueError, match="validation failed"):
            proc.write_frame(
                _FakeFrame(), sequence_id="seq_003", frame_id="000002",
                validate_fn=lambda f: ["bbox_3d.coordinate_frame is None"]
            )
        # Put should not have been called
        assert not mock_s3.put_object.called

    def test_key_format(self, mock_s3):
        proc = SilverProcessor(dataset_id="nuscenes", split="test")
        result = proc.write_frame(_FakeFrame(), sequence_id="scene-0001", frame_id="cam_front_0")
        assert result.key == "nuscenes/test/scene-0001/cam_front_0.json"
