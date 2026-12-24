"""S3 decision C4: ``val_clean`` split (subset of val) and reuse of a superset detections cache."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("boxmot")
pytest.importorskip("trackeval")
mlflow = pytest.importorskip("mlflow")

from src.perception.tracking.kitti_pipeline import (  # noqa: E402
    SeqmapKITTITrackingAdapter,
    check_split_integrity,
    file_sha256,
    load_detections_cache,
    subset_detections_cache,
    validate_cache_for,
    write_detections_cache,
)
from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_tracking.py"


def _write_seqmap(gt_root: Path, split: str, rows: list[tuple[str, int]]) -> None:
    (gt_root / f"evaluate_tracking.seqmap.{split}").write_text(
        "".join(f"{s} empty 000000 {n:06d}\n" for s, n in rows)
    )


@pytest.fixture
def fx(tmp_path):
    fx = make_kitti_tracking_fixture(tmp_path / "kitti", num_sequences=2, num_frames=15, seed=0)
    _write_seqmap(fx.gt_root, "val", [("0000", 15), ("0001", 15)])
    _write_seqmap(fx.gt_root, "val_clean", [("0001", 15)])
    return fx


def _val_cache(fx, path: Path) -> Path:
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    write_detections_cache(
        path, "fx", ad.class_names(), fx.detections, split="val", split_hash=ad.compute_split_hash()
    )
    return path


def test_val_clean_must_be_subset_of_val(fx):
    check_split_integrity(fx.gt_root.parent, "val_clean")  # 0001 is in val
    _write_seqmap(fx.gt_root, "val_clean", [("0001", 15), ("0007", 15)])
    with pytest.raises(ValueError, match="subset of val.*0007"):
        check_split_integrity(fx.gt_root.parent, "val_clean")


def test_val_clean_pairs_with_training_minus_val(fx):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0001", 15)])  # overlaps val_clean
    with pytest.raises(ValueError, match="leakage.*0001"):
        check_split_integrity(fx.gt_root.parent, "val_clean")


def test_val_clean_reads_val_side_and_has_its_own_split_hash(fx):
    clean = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val_clean")
    val = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    assert clean.list_sequences() == ["0001"]
    assert len(list(clean.iter_frames("0001"))) == 15
    assert clean.compute_split_hash() != val.compute_split_hash()


def test_subset_keeps_detections_and_relabels_split(fx, tmp_path):
    source = load_detections_cache(_val_cache(fx, tmp_path / "val.json"))
    clean = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val_clean")
    sub = subset_detections_cache(source, clean)
    assert set(sub.detections) == {"0001"}
    assert sub.detections["0001"] == source.detections["0001"]
    assert (sub.split, sub.split_hash) == ("val_clean", clean.compute_split_hash())
    validate_cache_for(sub, clean)  # accepted as a cache of exactly val_clean


def test_subset_rejects_missing_sequence(fx, tmp_path):
    _write_seqmap(fx.gt_root, "training_minus_val", [("0000", 15)])
    tmv = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="training_minus_val")
    path = tmp_path / "tmv.json"
    write_detections_cache(
        path, "fx", tmv.class_names(), {"0000": fx.detections["0000"]},
        split="training_minus_val", split_hash=tmv.compute_split_hash(),
    )
    with pytest.raises(ValueError, match="lacks sequence.*0001"):
        subset_detections_cache(
            load_detections_cache(path), SeqmapKITTITrackingAdapter(fx.gt_root.parent, "val_clean")
        )


@pytest.mark.parametrize("bad", [{"split": None}, {"split": "test"}, {"split_hash": "0" * 16}])
def test_subset_validates_source_itself(fx, tmp_path, bad):
    ad = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val")
    kw = {"split": "val", "split_hash": ad.compute_split_hash(), **bad}
    path = tmp_path / "bad.json"
    write_detections_cache(path, "fx", ad.class_names(), fx.detections, **kw)
    with pytest.raises(ValueError):
        subset_detections_cache(
            load_detections_cache(path), SeqmapKITTITrackingAdapter(fx.gt_root.parent, "val_clean")
        )


def test_val_clean_rejects_truncated_sequence(fx):
    _write_seqmap(fx.gt_root, "val_clean", [("0001", 10)])  # val declares 15 frames
    with pytest.raises(ValueError, match="whole val sequences.*0001"):
        check_split_integrity(fx.gt_root.parent, "val_clean")


def test_cli_val_clean_from_source_cache_logs_source_sha(fx, tmp_path):
    spec = importlib.util.spec_from_file_location("eval_tracking_val_clean", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = _val_cache(fx, tmp_path / "val.json")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    rc = mod.main([
        "--root", str(fx.gt_root.parent), "--split", "val_clean",
        "--source-detections", str(src), "--detections", str(tmp_path / "clean.json"),
        "--detector-run-id", "a" * 32, "--trackers", "bytetrack",
        "--out-dir", str(tmp_path / "out"), "--mlflow-uri", uri,
    ])
    assert rc == 0
    assert set(load_detections_cache(tmp_path / "clean.json").detections) == {"0001"}
    run = mlflow.MlflowClient(uri).search_runs(
        [mlflow.MlflowClient(uri).get_experiment_by_name("apcl/track-a/kitti-tracking").experiment_id]
    )[0]
    assert run.data.params["source_detections_sha256"] == file_sha256(src)
    assert run.data.tags["eval_split"] == "val_clean" and run.data.tags["split"] == "val"


def test_cli_rejects_source_cache_with_stale_split_hash(fx, tmp_path):
    spec = importlib.util.spec_from_file_location("eval_tracking_val_clean2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = _val_cache(fx, tmp_path / "val.json")
    _write_seqmap(fx.gt_root, "val", [("0001", 15)])  # val changed after the cache was made
    _write_seqmap(fx.gt_root, "val_clean", [("0001", 15)])
    with pytest.raises(ValueError, match="split_hash"):
        mod.main([
            "--root", str(fx.gt_root.parent), "--split", "val_clean",
            "--source-detections", str(src), "--detector-run-id", "a" * 32,
            "--trackers", "bytetrack", "--out-dir", str(tmp_path / "out"),
            "--mlflow-uri", f"sqlite:///{tmp_path / 'm.db'}",
        ])


def _main(tag):
    spec = importlib.util.spec_from_file_location(f"eval_tracking_{tag}", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def _cli(fx, tmp_path, src, dets, extra=()):
    return [
        "--root", str(fx.gt_root.parent), "--split", "val_clean", "--source-detections", str(src),
        "--detections", str(dets), "--detector-run-id", "a" * 32, "--trackers", "bytetrack",
        "--out-dir", str(tmp_path / "out"), "--mlflow-uri", f"sqlite:///{tmp_path / 'm.db'}", *extra,
    ]


def test_cli_rejects_existing_detections_that_differ_from_source_subset(fx, tmp_path, capsys):
    src = _val_cache(fx, tmp_path / "val.json")
    clean = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val_clean")
    other = {"0001": {f: [] for f in fx.detections["0001"]}}  # right split metadata, wrong detections
    stale = tmp_path / "stale.json"
    write_detections_cache(
        stale, "other-detector", clean.class_names(), other,
        split="val_clean", split_hash=clean.compute_split_hash(),
    )
    assert _main("stale")(_cli(fx, tmp_path, src, stale)) == 2
    assert "differs from --source-detections" in capsys.readouterr().err


def test_cli_accepts_existing_detections_equal_to_source_subset(fx, tmp_path):
    src = _val_cache(fx, tmp_path / "val.json")
    dets = tmp_path / "clean.json"
    assert _main("first")(_cli(fx, tmp_path, src, dets)) == 0
    assert _main("rerun")(_cli(fx, tmp_path, src, dets)) == 0  # rerun reuses the identical subset


def test_cli_rejects_source_detections_with_smoke(tmp_path, capsys):
    rc = _main("smoke")(["--smoke", "--source-detections", str(tmp_path / "x.json"),
                         "--out-dir", str(tmp_path / "out")])
    assert rc == 2 and "--smoke" in capsys.readouterr().err


def test_cli_rejects_source_detections_with_detector(fx, tmp_path, capsys):
    src = _val_cache(fx, tmp_path / "val.json")
    argv = _cli(fx, tmp_path, src, tmp_path / "c.json", ["--detector", str(tmp_path / "w.pt")])
    assert _main("det")(argv) == 2 and "exclusive" in capsys.readouterr().err


def test_cli_without_source_logs_no_source_sha(fx, tmp_path):
    clean_cache = tmp_path / "clean.json"
    assert _main("mk")(_cli(fx, tmp_path, _val_cache(fx, tmp_path / "val.json"), clean_cache)) == 0
    uri = f"sqlite:///{tmp_path / 'm2.db'}"
    rc = _main("plain")([
        "--root", str(fx.gt_root.parent), "--split", "val_clean", "--detections", str(clean_cache),
        "--detector-run-id", "a" * 32, "--trackers", "bytetrack",
        "--out-dir", str(tmp_path / "out2"), "--mlflow-uri", uri,
    ])
    assert rc == 0
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name("apcl/track-a/kitti-tracking").experiment_id
    assert "source_detections_sha256" not in client.search_runs([exp])[0].data.params


def test_cli_rejects_existing_detections_with_other_detector_id(fx, tmp_path, capsys):
    src = _val_cache(fx, tmp_path / "val.json")
    clean = SeqmapKITTITrackingAdapter(fx.gt_root.parent, split="val_clean")
    same = tmp_path / "same_dets_other_id.json"
    write_detections_cache(
        same, "other-detector", clean.class_names(), {"0001": fx.detections["0001"]},
        split="val_clean", split_hash=clean.compute_split_hash(),
    )
    assert _main("id")(_cli(fx, tmp_path, src, same)) == 2
    assert "differs from --source-detections" in capsys.readouterr().err


def test_cli_smoke_with_source_writes_nothing(tmp_path):
    out = tmp_path / "out"
    assert _main("smoke2")(["--smoke", "--source-detections", str(tmp_path / "x.json"),
                            "--out-dir", str(out)]) == 2
    assert not out.exists()
