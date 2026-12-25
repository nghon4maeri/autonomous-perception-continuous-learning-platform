"""KITTI DontCare rows carry sentinel 3D values (dims -1, location -1000).

They mark ignore regions in 2D only: the adapters must keep the 2D box and
emit no bbox_3d, so validate_sensor_frame() accepts real KITTI frames.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter, KITTITrackingAdapter

DONTCARE_OBJ = "DontCare -1 -1 -10 503.89 169.71 590.61 190.13 -1 -1 -1 -1000 -1000 -1000 -10\n"
CAR_OBJ = "Car 0.00 0 -1.58 587.01 173.33 614.12 200.12 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"


def test_detection_dontcare_has_no_3d_box(tmp_path: Path) -> None:
    label = tmp_path / "000001.txt"
    label.write_text(CAR_OBJ + DONTCARE_OBJ)
    anns = KITTIDetectionAdapter._parse_labels(None, label)  # type: ignore[arg-type]
    car, dontcare = anns
    assert car.bbox_3d is not None and car.bbox_3d.length > 0
    assert dontcare.class_name == "DontCare"
    assert dontcare.bbox_3d is None
    assert dontcare.bbox_2d is not None and dontcare.bbox_2d.x_max > dontcare.bbox_2d.x_min


def test_detection_nonpositive_dims_never_become_3d_box(tmp_path: Path) -> None:
    # Any class with sentinel dims must not produce an invalid 3D box.
    label = tmp_path / "000002.txt"
    label.write_text(DONTCARE_OBJ.replace("DontCare", "Misc", 1))
    (ann,) = KITTIDetectionAdapter._parse_labels(None, label)  # type: ignore[arg-type]
    assert ann.bbox_3d is None


def test_tracking_dontcare_has_no_3d_box(tmp_path: Path) -> None:
    label = tmp_path / "0000.txt"
    label.write_text(
        "0 -1 DontCare -1 -1 -10.000000 219.31 188.49 245.50 218.56 -1000 -1000 -1000 -10 -1 -1 -1\n"
        "0 0 Van 0 0 -1.793451 296.74 161.75 455.23 292.00 2.00 1.82 4.43 -4.55 1.86 13.41 -2.12\n"
    )
    label_map = KITTITrackingAdapter._parse_tracking_labels(None, label)  # type: ignore[arg-type]
    dontcare, van = label_map[0]
    assert dontcare.bbox_3d is None
    assert dontcare.tracking_id == "-1"
    assert van.bbox_3d is not None and van.tracking_id == "0"


def test_3d_box_is_given_by_its_center_not_by_its_bottom(tmp_path: Path) -> None:
    label = tmp_path / "000003.txt"
    label.write_text(CAR_OBJ)
    (car,) = KITTIDetectionAdapter._parse_labels(None, label)  # type: ignore[arg-type]
    assert car.bbox_3d.center_y == pytest.approx(1.71 - 1.65 / 2)  # Y points down
    assert (car.bbox_3d.center_x, car.bbox_3d.center_z) == (-0.65, 46.70)
