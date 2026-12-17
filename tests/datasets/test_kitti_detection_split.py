"""KITTI 2D/3D detection split must come from split lists, never from index ranges.

KITTI object-detection training images are sampled from raw drives, so contiguous index ranges
are not drive-disjoint. The commonly used train/val split (Chen et al. 2015, 3DOP) is a list of
interleaved indices distributed as ImageSets/train.txt and ImageSets/val.txt. The adapter must
read those lists (dataset-integrity rule: no frame-level / ad-hoc splits).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter


def _root(tmp_path: Path, train: list[str] | None, val: list[str] | None) -> Path:
    (tmp_path / "training" / "image_2").mkdir(parents=True)
    sets = tmp_path / "ImageSets"
    sets.mkdir()
    if train is not None:
        (sets / "train.txt").write_text("\n".join(train) + "\n")
    if val is not None:
        (sets / "val.txt").write_text("\n".join(val) + "\n")
    return tmp_path


def test_split_is_read_from_imagesets(tmp_path):
    root = _root(tmp_path, ["000000", "000003", "000007"], ["000001", "000002"])
    assert KITTIDetectionAdapter(root, split="train").list_sequences() == ["000000", "000003", "000007"]
    assert KITTIDetectionAdapter(root, split="val").list_sequences() == ["000001", "000002"]


def test_blank_lines_and_whitespace_ignored(tmp_path):
    root = _root(tmp_path, ["000000", "", "  000004  "], ["000001"])
    assert KITTIDetectionAdapter(root, split="train").list_sequences() == ["000000", "000004"]


def test_missing_split_file_raises_with_guidance(tmp_path):
    root = _root(tmp_path, None, ["000001"])
    with pytest.raises(FileNotFoundError, match="ImageSets"):
        KITTIDetectionAdapter(root, split="train").list_sequences()


def test_overlapping_train_val_rejected(tmp_path):
    root = _root(tmp_path, ["000000", "000001"], ["000001", "000002"])
    with pytest.raises(ValueError, match="000001"):
        KITTIDetectionAdapter(root, split="train").list_sequences()


def test_malformed_index_rejected(tmp_path):
    root = _root(tmp_path, ["000000", "12"], ["000001"])
    with pytest.raises(ValueError):
        KITTIDetectionAdapter(root, split="train").list_sequences()


def test_split_hash_changes_with_split_contents(tmp_path):
    a = _root(tmp_path / "a", ["000000"], ["000001"])
    b = _root(tmp_path / "b", ["000000", "000002"], ["000001"])
    assert (KITTIDetectionAdapter(a, split="train").compute_split_hash()
            != KITTIDetectionAdapter(b, split="train").compute_split_hash())


def test_no_hardcoded_range_split_constant():
    import datasets.adapters.kitti.adapter as mod

    assert not hasattr(mod, "KITTI_DETECTION_SPLIT"), "index-range split must not exist"
