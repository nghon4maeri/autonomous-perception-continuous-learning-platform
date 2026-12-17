"""Synthetic KITTI-tracking fixture (smoke only): layout, label format, determinism."""

from __future__ import annotations

from pathlib import Path

from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture


def test_fixture_layout(tmp_path: Path):
    fx = make_kitti_tracking_fixture(tmp_path, num_sequences=2, num_frames=15, seed=1)
    gt = fx.gt_root
    assert gt == tmp_path / "training"
    assert fx.sequences == ["0000", "0001"]
    for seq in fx.sequences:
        assert len(list((gt / "image_02" / seq).glob("*.png"))) == 15
        assert (gt / "label_02" / f"{seq}.txt").is_file()
    seqmap = (gt / "evaluate_tracking.seqmap.val").read_text().split("\n")
    rows = [r.split() for r in seqmap if r.strip()]
    assert rows == [["0000", "empty", "000000", "000015"], ["0001", "empty", "000000", "000015"]]


def test_label_rows_have_17_columns_and_moving_boxes(tmp_path: Path):
    fx = make_kitti_tracking_fixture(tmp_path, seed=2)
    lines = (fx.gt_root / "label_02" / "0000.txt").read_text().strip().splitlines()
    assert all(len(line.split()) == 17 for line in lines)
    by_id: dict[str, list[float]] = {}
    for line in lines:
        p = line.split()
        if p[1] == "0":
            by_id.setdefault(p[1], []).append(float(p[6]))
    xs = by_id["0"]
    assert xs[-1] != xs[0]  # the box moves


def test_detections_are_gt_derived_and_deterministic(tmp_path: Path):
    a = make_kitti_tracking_fixture(tmp_path / "a", seed=3)
    b = make_kitti_tracking_fixture(tmp_path / "b", seed=3)
    assert a.detections == b.detections
    n_dets = sum(len(d) for seq in a.detections.values() for d in seq.values())
    n_gt = sum(len(d) for seq in a.gt_tracks.values() for d in seq.values())
    assert n_dets > 0.8 * n_gt
    # noisy: each detection is close to, but not identical with, some GT box of its frame
    det = a.detections["0000"][0][0].bbox
    dists = [
        max(abs(g - d) for g, d in zip(o.bbox, det, strict=True)) for o in a.gt_tracks["0000"][0]
    ]
    assert 0 < min(dists) < 15
