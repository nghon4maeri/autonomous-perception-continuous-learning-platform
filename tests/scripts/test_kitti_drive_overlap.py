"""Pixel-overlap between KITTI tracking and object frames (evidence for ADR-021)."""

from __future__ import annotations

import numpy as np

from scripts.kitti_drive_overlap import (
    ambiguous_digest_frames,
    check_imagesets,
    find_matches,
    main,
    pixel_digest,
    summarise,
)


def test_pixel_digest_depends_on_pixels_not_encoding():
    a = np.zeros((4, 5, 3), np.uint8)
    b = a.copy()
    assert pixel_digest(a) == pixel_digest(b)
    b[0, 0, 0] = 1
    assert pixel_digest(a) != pixel_digest(b)
    assert pixel_digest(a) != pixel_digest(a.reshape(5, 4, 3))  # shape is part of the digest


def test_find_matches_and_summary_by_split():
    obj = {"000000": "h1", "000001": "h2", "000002": "h3"}
    trk = {("0001", "000000"): "h1", ("0001", "000001"): "zz", ("0002", "000005"): "h3"}
    m = find_matches(obj, trk)
    assert m == [("0001", "000000", "000000"), ("0002", "000005", "000002")]
    s = summarise(m, val_ids={"000000"}, train_ids={"000002"}, sequences=["0001", "0002", "0003"])
    assert s["per_sequence"] == {
        "0001": {"val": 1, "train": 0, "other": 0},
        "0002": {"val": 0, "train": 1, "other": 0},
    }
    assert s["val_sequences"] == ["0001"]
    assert s["train_only_sequences"] == ["0002"]
    assert s["unmatched_sequences"] == ["0003"]
    assert s["mixed_sequences"] == []


def test_summary_flags_mixed_sequence():
    m = [("0001", "000000", "000000"), ("0001", "000001", "000002")]
    s = summarise(m, val_ids={"000000"}, train_ids={"000002"}, sequences=["0001"])
    assert s["mixed_sequences"] == ["0001"]
    assert s["val_sequences"] == ["0001"]  # any val overlap protects the sequence


def test_summary_reports_frames_in_neither_split():
    s = summarise(
        [("0004", "000000", "000009")], val_ids={"000000"}, train_ids=set(), sequences=["0004"]
    )
    assert s["other_sequences"] == ["0004"]
    assert s["train_only_sequences"] == [] and s["unmatched_sequences"] == []


def test_check_imagesets():
    assert check_imagesets({"000000"}, {"000001"}, {"000000", "000001"}) == []
    probs = check_imagesets({"000000", "000001"}, {"000001", "000002"}, {"000000", "000001"})
    assert any("both" in p for p in probs) and any("without an image" in p for p in probs)


def test_main_rejects_bad_workers_and_missing_inputs(tmp_path, capsys):
    assert main(["--out", str(tmp_path / "o.json"), "--workers", "0"]) == 2
    assert main(["--kitti-root", str(tmp_path), "--out", str(tmp_path / "o.json")]) == 2
    assert "error" in capsys.readouterr().err


def test_digest_includes_dtype_and_ambiguous_object_digests_are_ignored():
    a = np.zeros((2, 2), np.uint8)
    assert pixel_digest(a) != pixel_digest(np.zeros((2, 2), np.int8))
    obj = {"000000": "blank", "000001": "blank", "000002": "h3"}
    trk = {("0001", "000000"): "blank", ("0002", "000000"): "h3"}
    assert find_matches(obj, trk) == [("0002", "000000", "000002")]


def test_check_imagesets_rejects_empty_and_uncovered():
    assert any("empty" in p for p in check_imagesets(set(), {"000001"}, {"000001"}))
    assert any(
        "neither" in p
        for p in check_imagesets({"000000"}, {"000001"}, {"000000", "000001", "000002"})
    )


def test_ambiguous_digest_frames_counted():
    assert ambiguous_digest_frames({"000000": "b", "000001": "b", "000002": "c"}) == 2
