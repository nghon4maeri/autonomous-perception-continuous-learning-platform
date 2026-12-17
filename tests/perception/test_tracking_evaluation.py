"""TrackEval-based KITTI tracking evaluation (Kitti2DBox: HOTA, CLEAR, Identity)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trackeval")

from src.common.types import TrackedObject  # noqa: E402
from src.perception.tracking.evaluation import (  # noqa: E402
    ensure_trackeval_numpy_compat,
    evaluate_kitti_tracking,
    write_kitti_tracking_results,
)
from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture  # noqa: E402


def _obj(tid: str, name: str = "Car", box=(10.0, 20.0, 110.0, 120.0), conf: float = 0.9):
    return TrackedObject(track_id=tid, class_id=0, class_name=name, confidence=conf, bbox=box)


# --------------------------------------------------------------- writer


def test_writer_format(tmp_path: Path):
    path = tmp_path / "t" / "data" / "0000.txt"
    write_kitti_tracking_results(
        {0: [_obj("7", "Car", (1.5, 2.5, 3.5, 4.5), 0.75)], 2: [_obj("3", "Pedestrian")]},
        path,
        num_frames=3,
    )
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    p = lines[0].split()
    assert len(p) == 18
    assert p[0] == "0" and p[1] == "7" and p[2] == "Car"
    assert [float(x) for x in p[3:6]] == [-1, -1, -10]  # truncated, occluded, alpha
    assert [float(x) for x in p[6:10]] == [1.5, 2.5, 3.5, 4.5]  # bbox
    assert [float(x) for x in p[10:13]] == [-1, -1, -1]  # h w l
    assert [float(x) for x in p[13:16]] == [-1000, -1000, -1000]  # x y z
    assert float(p[16]) == -10  # rot_y
    assert float(p[17]) == pytest.approx(0.75)  # score
    assert lines[1].split()[0] == "2"


def test_writer_creates_empty_file_when_no_tracks(tmp_path: Path):
    path = tmp_path / "0001.txt"
    write_kitti_tracking_results({}, path, num_frames=5)
    assert path.is_file() and path.read_text() == ""


def test_writer_sorts_frames_and_rejects_unknown_class(tmp_path: Path):
    path = tmp_path / "0000.txt"
    write_kitti_tracking_results({5: [_obj("1")], 1: [_obj("2")]}, path)
    assert [ln.split()[0] for ln in path.read_text().splitlines()] == ["1", "5"]
    with pytest.raises(ValueError, match="Spaceship"):
        write_kitti_tracking_results({0: [_obj("1", "Spaceship")]}, tmp_path / "x.txt")


def test_writer_rejects_frame_beyond_num_frames(tmp_path: Path):
    with pytest.raises(ValueError, match="num_frames"):
        write_kitti_tracking_results({9: [_obj("1")]}, tmp_path / "x.txt", num_frames=5)


# --------------------------------------------------------------- numpy 2 shim


def test_compat_shim_restores_removed_aliases_without_overriding():
    ensure_trackeval_numpy_compat()
    assert np.float is float and np.int is int
    sentinel = object()
    np.float = sentinel  # type: ignore[attr-defined]
    try:
        ensure_trackeval_numpy_compat()
        assert np.float is sentinel  # existing attribute is never overwritten
    finally:
        np.float = float  # type: ignore[attr-defined]


# --------------------------------------------------------------- evaluation


def _write_tracker(fx, trackers_root: Path, name: str, transform=None) -> None:
    for seq in fx.sequences:
        frames = {f: list(objs) for f, objs in fx.gt_tracks[seq].items()}
        if transform:
            frames = transform(seq, frames)
        write_kitti_tracking_results(frames, trackers_root / name / "data" / f"{seq}.txt", num_frames=fx.num_frames)


@pytest.fixture
def fx(tmp_path):
    return make_kitti_tracking_fixture(tmp_path / "kitti", num_sequences=2, num_frames=15, seed=0)


def _switch_ids(seq, frames):
    """Swap the ids of two tracks half-way through the sequence (creates ID switches)."""
    out = {}
    for f, objs in frames.items():
        new = []
        for o in objs:
            tid = o.track_id
            if f >= 7 and tid in {"0", "1"}:
                tid = "1" if tid == "0" else "0"
            new.append(replace(o, track_id=tid))
        out[f] = new
    return out


def test_perfect_tracker_scores_one(fx, tmp_path):
    troot = tmp_path / "trackers"
    _write_tracker(fx, troot, "perfect")
    res = evaluate_kitti_tracking(fx.gt_root, troot, ["perfect"], split="val")
    assert set(res) == {"perfect"} and set(res["perfect"]) == {"car", "pedestrian"}
    for cls in ("car", "pedestrian"):
        m = res["perfect"][cls]
        assert m["HOTA"] == pytest.approx(1.0, abs=1e-6)
        assert m["MOTA"] == pytest.approx(1.0, abs=1e-6)
        assert m["IDF1"] == pytest.approx(1.0, abs=1e-6)
        assert m["IDSW"] == 0
        assert {"DetA", "AssA", "MOTP", "IDR", "IDP", "CLR_TP", "CLR_FN", "CLR_FP"} <= set(m)


def test_id_switches_lower_idf1_and_hota(fx, tmp_path):
    troot = tmp_path / "trackers"
    _write_tracker(fx, troot, "perfect")
    _write_tracker(fx, troot, "switchy", transform=_switch_ids)
    res = evaluate_kitti_tracking(fx.gt_root, troot, ["perfect", "switchy"], split="val")
    car_ok, car_bad = res["perfect"]["car"], res["switchy"]["car"]
    assert car_bad["IDSW"] > 0
    assert car_bad["IDF1"] < car_ok["IDF1"]
    assert car_bad["HOTA"] < car_ok["HOTA"]
    assert car_bad["DetA"] == pytest.approx(car_ok["DetA"], abs=1e-6)  # detection unaffected


def test_missing_tracker_file_raises(fx, tmp_path):
    troot = tmp_path / "trackers"
    _write_tracker(fx, troot, "t")
    (troot / "t" / "data" / "0001.txt").unlink()
    with pytest.raises(Exception, match="0001"):
        evaluate_kitti_tracking(fx.gt_root, troot, ["t"], split="val")


def test_unknown_split_raises(fx, tmp_path):
    troot = tmp_path / "trackers"
    _write_tracker(fx, troot, "t")
    with pytest.raises(Exception, match="seqmap"):
        evaluate_kitti_tracking(fx.gt_root, troot, ["t"], split="test")
