"""Bug 1 (task 1.5): KITTI adapters must expose the 3x3 intrinsic derived from P2."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter, KITTITrackingAdapter
from datasets.adapters.validation import validate_sensor_frame
from tests.datasets.test_adapters import write_fake_bin, write_fake_png

P2_LINE = (
    "P2: 7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 "
    "0.000000e+00 7.215377e+02 1.728540e+02 2.163791e-01 "
    "0.000000e+00 0.000000e+00 1.000000e+00 2.745884e-03\n"
)
EXPECTED = [[721.5377, 0.0, 609.5593], [0.0, 721.5377, 172.854], [0.0, 0.0, 1.0]]
LABEL_DET = "Car 0.00 0 -1.57 614.24 181.78 727.31 284.77 1.57 1.73 4.15 1.00 1.75 5.63 -1.56\n"
LABEL_TRK = "0 1 " + LABEL_DET


def _detection_root(root: Path, calib_text: str | None) -> Path:
    for d in ("image_2", "velodyne", "calib", "label_2"):
        (root / "training" / d).mkdir(parents=True)
    (root / "ImageSets").mkdir()
    (root / "ImageSets" / "train.txt").write_text("000000\n")
    (root / "ImageSets" / "val.txt").write_text("000001\n")
    write_fake_png(root / "training" / "image_2" / "000000.png")
    write_fake_bin(root / "training" / "velodyne" / "000000.bin")
    (root / "training" / "label_2" / "000000.txt").write_text(LABEL_DET)
    if calib_text is not None:
        (root / "training" / "calib" / "000000.txt").write_text(calib_text)
    return root


def _tracking_root(root: Path, calib_text: str | None, seq: str = "0017") -> Path:
    for d in ("velodyne", "calib", "label_02"):
        (root / "training" / d).mkdir(parents=True, exist_ok=True)
    (root / "training" / "image_02" / seq).mkdir(parents=True)
    (root / "training" / "velodyne" / seq).mkdir(parents=True, exist_ok=True)
    write_fake_png(root / "training" / "image_02" / seq / "000000.png")
    write_fake_bin(root / "training" / "velodyne" / seq / "000000.bin")
    (root / "training" / "label_02" / f"{seq}.txt").write_text(LABEL_TRK)
    if calib_text is not None:
        (root / "training" / "calib" / f"{seq}.txt").write_text(calib_text)
    return root


def _det_frame(root):
    return next(KITTIDetectionAdapter(root, split="train", profile="local-dev").iter_frames("000000"))


def _trk_frame(root):
    return next(KITTITrackingAdapter(root, split="val", profile="local-dev").iter_frames("0017"))


@pytest.mark.parametrize("kind", ["detection", "tracking"])
def test_intrinsic_is_left_3x3_of_p2(tmp_path, kind):
    if kind == "detection":
        frame = _det_frame(_detection_root(tmp_path, P2_LINE))
    else:
        frame = _trk_frame(_tracking_root(tmp_path, P2_LINE))
    k = frame.cameras["cam2"].intrinsic_matrix
    assert [v for r in k for v in r] == pytest.approx([v for r in EXPECTED for v in r])  # 4th col is translation, not K
    assert len(k) == 3 and all(len(r) == 3 for r in k)


@pytest.mark.parametrize("kind", ["detection", "tracking"])
def test_frame_with_intrinsic_passes_validation(tmp_path, kind):
    frame = (
        _det_frame(_detection_root(tmp_path, P2_LINE))
        if kind == "detection"
        else _trk_frame(_tracking_root(tmp_path, P2_LINE))
    )
    assert validate_sensor_frame(frame) == []


@pytest.mark.parametrize("kind", ["detection", "tracking"])
@pytest.mark.parametrize("calib_text", ["P0: 1 0 0 0 0 1 0 0 0 0 1 0\n", None])
def test_missing_p2_gives_none_and_warns(tmp_path, caplog, kind, calib_text):
    with caplog.at_level(logging.WARNING):
        frame = (
            _det_frame(_detection_root(tmp_path, calib_text))
            if kind == "detection"
            else _trk_frame(_tracking_root(tmp_path, calib_text))
        )
    assert frame.cameras["cam2"].intrinsic_matrix is None
    assert "P2" in caplog.text
