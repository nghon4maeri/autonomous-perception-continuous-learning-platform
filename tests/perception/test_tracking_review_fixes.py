"""Regression tests for the task-1.3 code review (frame guard, splits, cache, smoke MLflow)."""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

import pytest

pytest.importorskip("boxmot")
pytest.importorskip("trackeval")

from datasets.adapters.uri import uri_to_local_path  # noqa: E402
from src.perception.tracking.kitti_pipeline import (  # noqa: E402
    ALLOWED_SPLITS,
    SeqmapKITTITrackingAdapter,
    assert_disjoint,
    check_split_integrity,
    load_detections_cache,
    run_tracker_on_split,
    validate_cache_for,
    write_detections_cache,
)
from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_tracking.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_tracking_review", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fx(tmp_path):
    return make_kitti_tracking_fixture(tmp_path / "kitti", num_sequences=2, num_frames=15, seed=0)


def _write_seqmap(gt_root: Path, split: str, rows: list[tuple[str, int]]) -> None:
    (gt_root / f"evaluate_tracking.seqmap.{split}").write_text(
        "".join(f"{s} empty 000000 {n:06d}\n" for s, n in rows)
    )


def _cache(fx, tmp_path, adapter, **overrides):
    kw = {"split": adapter.eval_split, "split_hash": adapter.compute_split_hash()}
    kw.update(overrides)
    path = tmp_path / "dets.json"
    names = kw.pop("class_names", adapter.class_names())
    dets = kw.pop("detections", fx.detections)
    write_detections_cache(path, "fx", names, dets, **kw)
    return load_detections_cache(path)


# ------------------------------------------------------------ 1. frame-range guard


def test_more_images_than_seqmap_declares_raises_naming_sequence(fx, tmp_path):
    _write_seqmap(fx.gt_root, "val", [("0000", 10), ("0001", 15)])  # 0000 has 15 images
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad)
    with pytest.raises(ValueError, match="0000"):
        run_tracker_on_split("bytetrack", ad, cache, tmp_path / "trackers")


def test_declared_lengths_come_from_seqmap(fx):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    assert ad.sequence_lengths() == {"0000": 15, "0001": 15}


# ------------------------------------------------------------ 2. allowed splits


def test_allowed_splits():
    assert set(ALLOWED_SPLITS) == {"training", "val", "training_minus_val", "val_clean"}


def test_cli_rejects_test_split(fx):
    with pytest.raises(SystemExit) as e:
        _load_script().main(["--root", str(fx.gt_root.parent), "--split", "test"])
    assert e.value.code == 2


def test_adapter_rejects_test_split(fx):
    with pytest.raises(ValueError, match="test"):
        SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="test")


@pytest.mark.parametrize("split", ["training", "val", "training_minus_val"])
def test_all_splits_read_images_from_training_dir(fx, split):
    _write_seqmap(fx.gt_root, split, [("0000", 15)])
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split=split)
    frames = list(ad.iter_frames("0000"))
    assert len(frames) == 15
    path = uri_to_local_path(frames[0].cameras["cam2"].image_uri)
    assert path.is_file() and "training" in path.parts
    assert ad.list_sequences() == ["0000"]


def test_split_hash_distinguishes_split_names(fx):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0000", 15), ("0001", 15)])
    a = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val").compute_split_hash()
    b = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="training_minus_val").compute_split_hash()
    assert a != b


# ------------------------------------------------------------ 3. split integrity


def test_assert_disjoint_names_shared_sequences():
    assert_disjoint(["0000", "0001"], ["0002"])
    with pytest.raises(ValueError, match="0001") as e:
        assert_disjoint(["0000", "0001"], ["0001", "0002"])
    assert "0000" not in str(e.value).split("shared")[-1]


def test_check_split_integrity_detects_overlap_with_sibling(fx):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0001", 15), ("0002", 15)])
    with pytest.raises(ValueError, match="0001"):
        check_split_integrity(fx.gt_root.parent, "val")


def test_check_split_integrity_passes_when_disjoint(fx):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0002", 15), ("0003", 15)])
    check_split_integrity(fx.gt_root.parent, "val")


def test_explicit_training_train_split_is_rejected_for_val(fx):
    _write_seqmap(fx.gt_root, "training", [("0000", 15), ("0001", 15), ("0002", 15)])
    with pytest.raises(ValueError, match="0000"):
        check_split_integrity(fx.gt_root.parent, "val", train_split="training")


def test_evaluating_training_warns_that_it_contains_val(fx, caplog):
    _write_seqmap(fx.gt_root, "training", [("0000", 15), ("0001", 15), ("0002", 15)])
    with caplog.at_level(logging.WARNING):
        check_split_integrity(fx.gt_root.parent, "training")
    assert "contains" in caplog.text and "val" in caplog.text


def test_cli_checks_split_integrity_before_anything_else(fx, tmp_path):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0001", 15)])
    with pytest.raises(ValueError, match="0001"):
        _load_script().main(
            ["--root", str(fx.gt_root.parent), "--split", "val", "--out-dir", str(tmp_path / "o"),
             "--detector-run-id", "0" * 32]
        )


# ------------------------------------------------------------ 4. detections cache validation


def test_cache_stores_split_and_hash(fx, tmp_path):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad)
    assert cache.split == "val" and cache.split_hash == ad.compute_split_hash()
    validate_cache_for(cache, ad)  # matches


@pytest.mark.parametrize(
    "override",
    [
        {"split": "training"},
        {"split_hash": "deadbeefdeadbeef"},
        {"split": None, "split_hash": None},
        {"class_names": ["Car", "Pedestrian"]},
    ],
)
def test_cache_mismatch_raises(fx, tmp_path, override):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad, **override)
    with pytest.raises(ValueError):
        validate_cache_for(cache, ad)


def test_cache_sequence_set_mismatch_raises(fx, tmp_path):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad, detections={"0000": fx.detections["0000"]})
    with pytest.raises(ValueError, match="sequence"):
        validate_cache_for(cache, ad)


def test_run_tracker_validates_cache(fx, tmp_path):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad, split_hash="deadbeefdeadbeef")
    with pytest.raises(ValueError, match="split_hash"):
        run_tracker_on_split("bytetrack", ad, cache, tmp_path / "trackers")


def test_cache_class_ids_resolved_through_cache_class_names(fx, tmp_path):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    cache = _cache(fx, tmp_path, ad)
    for dets in cache.detections["0000"].values():
        for d in dets:
            assert d.class_name == cache.class_names[d.class_id]


# ------------------------------------------------------------ 5. smoke default MLflow store


def test_smoke_without_uri_defaults_to_sqlite_under_out_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "placeholder")  # restored/removed at teardown
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    out = tmp_path / "out"
    assert _load_script().main(["--smoke", "--out-dir", str(out)]) == 0
    assert (out / "mlflow.db").is_file()
    assert os.environ["MLFLOW_TRACKING_URI"].startswith("sqlite:///")
    assert str(out.resolve()) in os.environ["MLFLOW_TRACKING_URI"]
