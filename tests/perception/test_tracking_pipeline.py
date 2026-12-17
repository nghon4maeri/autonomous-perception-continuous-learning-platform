"""Seqmap-driven adapter, detections cache and tracker runner on the synthetic fixture."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("boxmot")
pytest.importorskip("trackeval")

from src.common.types import Detection  # noqa: E402
from src.perception.tracking.evaluation import evaluate_kitti_tracking  # noqa: E402
from src.perception.tracking.kitti_pipeline import (  # noqa: E402
    SeqmapKITTITrackingAdapter,
    compute_detections_cache,
    file_sha256,
    load_detections_cache,
    read_seqmap,
    run_tracker_on_split,
    write_detections_cache,
)
from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture  # noqa: E402


@pytest.fixture
def fx(tmp_path):
    return make_kitti_tracking_fixture(tmp_path / "kitti", num_sequences=2, num_frames=15, seed=0)


def test_read_seqmap(fx):
    rows = read_seqmap(fx.gt_root / "evaluate_tracking.seqmap.val")
    assert rows == [("0000", 15), ("0001", 15)]


def test_adapter_sequences_come_from_seqmap_not_hardcoded(fx):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    assert ad.list_sequences() == ["0000", "0001"]
    assert ad.dataset_id == "kitti_tracking"
    assert len(ad.compute_split_hash()) == 16


def test_adapter_missing_seqmap_raises(fx):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="training")
    with pytest.raises(FileNotFoundError, match="seqmap"):
        ad.list_sequences()


def test_split_hash_changes_with_sequence_list(fx, tmp_path):
    h1 = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val").compute_split_hash()
    other = make_kitti_tracking_fixture(tmp_path / "other", num_sequences=1, seed=0)
    h2 = SeqmapKITTITrackingAdapter(other.gt_root.parent, split="val").compute_split_hash()
    assert h1 != h2


def test_detections_cache_roundtrip_and_hash(fx, tmp_path):
    path = tmp_path / "dets.json"
    names = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val").class_names()
    write_detections_cache(path, "fixture-det", names, fx.detections)
    cache = load_detections_cache(path)
    assert cache.detector_id == "fixture-det"
    assert cache.class_names == names
    d0 = cache.detections["0000"][0][0]
    assert isinstance(d0, Detection)
    assert d0.bbox == pytest.approx(fx.detections["0000"][0][0].bbox, abs=1e-3)
    assert file_sha256(path) == file_sha256(path) and len(file_sha256(path)) == 64


def test_compute_detections_cache_uses_injected_detector(fx):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    seen: list[tuple] = []

    def fake_detect(img: np.ndarray) -> list[Detection]:
        seen.append(img.shape)
        return [Detection(0, "Car", 0.9, (1, 2, 3, 4))]

    cache = compute_detections_cache(ad, fake_detect, detector_id="fake")
    assert len(seen) == 30 and seen[0] == (375, 1242, 3)
    assert set(cache.detections) == {"0000", "0001"} and len(cache.detections["0000"]) == 15
    assert cache.detector_id == "fake"


@pytest.mark.parametrize("tracker", ["bytetrack", "ocsort"])
def test_run_tracker_and_evaluate_on_fixture(fx, tmp_path, tracker):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache_path = tmp_path / "dets.json"
    write_detections_cache(
        cache_path, "fixture", ad.class_names(), fx.detections,
        split="val", split_hash=ad.compute_split_hash(),
    )
    cache = load_detections_cache(cache_path)
    troot = tmp_path / "trackers"
    run_tracker_on_split(tracker, ad, cache, troot)
    for seq in fx.sequences:
        assert (troot / tracker / "data" / f"{seq}.txt").is_file()
    res = evaluate_kitti_tracking(fx.gt_root, troot, [tracker], split="val")
    m = res[tracker]["car"]
    assert m["num_tracker_dets"] > 0 and m["CLR_TP"] > 0
    assert 0.0 < m["HOTA"] <= 1.0  # pipeline sanity only, not a benchmark number
