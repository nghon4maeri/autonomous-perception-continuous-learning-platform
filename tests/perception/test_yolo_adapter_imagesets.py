"""KITTIYOLOAdapter must surface the missing-ImageSets error, never fall back to a range split."""

from __future__ import annotations

import pytest

from src.perception.detection.data_adapter import KITTIYOLOAdapter


def _plain_download(tmp_path):
    root = tmp_path / "kitti"
    (root / "training" / "image_2").mkdir(parents=True)
    (root / "training" / "label_2").mkdir(parents=True)
    return root


def test_build_raises_actionable_error_without_imagesets(tmp_path):
    root = _plain_download(tmp_path)
    with pytest.raises(FileNotFoundError, match="ImageSets"):
        KITTIYOLOAdapter(root, tmp_path / "out").build()
    assert not (tmp_path / "out" / "dataset.yaml").exists()


def test_compute_split_hash_raises_without_imagesets(tmp_path):
    root = _plain_download(tmp_path)
    with pytest.raises(FileNotFoundError, match="ImageSets"):
        KITTIYOLOAdapter(root, tmp_path / "out").compute_split_hash("train")
