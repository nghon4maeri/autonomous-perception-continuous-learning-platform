"""Task 1.5 bug 2: letterbox preprocess and matching postprocess (aspect ratio preserved)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.perception.detection.inference_publisher import (
    InferencePublisher,
    letterbox,
    letterbox_params,
)

cv2 = pytest.importorskip("cv2")

IMGSZ = 640


def _pub() -> InferencePublisher:
    pub = InferencePublisher(onnx_path="fake.onnx", producer=MagicMock())
    pub._input_name = "images"
    return pub


def _raw_output(boxes_xyxy_lb: list[tuple[float, float, float, float]], cls: int = 0, score=0.9):
    """YOLOv8 raw output (1, 7, N) with boxes given as x1,y1,x2,y2 in letterbox coordinates."""
    out = np.zeros((1, 7, 8), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy_lb):
        out[0, :4, i] = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        out[0, 4 + cls, i] = score
    return [out]


def _to_letterbox(box, orig_w, orig_h):
    scale, pad_x, pad_y, _, _ = letterbox_params(orig_w, orig_h, IMGSZ)
    x1, y1, x2, y2 = box
    return (x1 * scale + pad_x, y1 * scale + pad_y, x2 * scale + pad_x, y2 * scale + pad_y)



# ------------------------------------------------------------------ bug 2


def test_letterbox_params_kitti_geometry():
    scale, pad_x, pad_y, new_w, new_h = letterbox_params(1242, 375, IMGSZ)
    assert scale == pytest.approx(640 / 1242)
    assert (new_w, new_h) == (640, 193)
    assert pad_x == 0 and pad_y == 223  # centred vertically, Ultralytics rounding


def test_letterbox_image_keeps_aspect_and_pads_with_114():
    img = np.full((375, 1242, 3), 255, dtype=np.uint8)
    out, scale, (pad_x, pad_y) = letterbox(img, IMGSZ)
    assert out.shape == (IMGSZ, IMGSZ, 3) and out.dtype == np.uint8
    assert (out[0] == 114).all() and (out[-1] == 114).all()  # padding rows
    assert (out[pad_y + 5, 100] == 255).all()  # image content, not stretched over the padding
    assert scale == pytest.approx(640 / 1242) and pad_x == 0


def test_preprocess_blob_shape_and_range():
    blob = _pub()._preprocess(np.full((375, 1242, 3), 255, dtype=np.uint8))
    assert blob.shape == (1, 3, IMGSZ, IMGSZ) and blob.dtype == np.float32
    assert blob[0, 0, 0, 0] == pytest.approx(114 / 255)
    assert blob.max() <= 1.0


@pytest.mark.parametrize("size", [(1242, 375), (375, 1242), (640, 480), (640, 640), (320, 320)])
def test_postprocess_maps_letterbox_boxes_back_within_one_pixel(size):
    w, h = size
    gt = (0.1 * w, 0.2 * h, 0.4 * w, 0.7 * h)
    dets = _pub()._postprocess(_raw_output([_to_letterbox(gt, w, h)]), w, h)
    assert len(dets) == 1
    assert all(abs(a - b) < 1.0 for a, b in zip(dets[0].bbox, gt, strict=True))


def test_square_image_matches_old_stretch_formula():
    w = h = 320
    box_lb = (100.0, 120.0, 300.0, 400.0)
    (d,) = _pub()._postprocess(_raw_output([box_lb]), w, h)
    old = tuple(v * (w / IMGSZ) for v in box_lb)
    assert d.bbox == pytest.approx(old, abs=1e-3)


def test_boxes_in_padding_are_clipped_to_image():
    w, h = 1242, 375
    box_lb = (-20.0, 200.0, 700.0, 440.0)  # spills over the left edge and into the padding
    (d,) = _pub()._postprocess(_raw_output([box_lb]), w, h)
    x1, y1, x2, y2 = d.bbox
    assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h


def test_box_entirely_in_padding_is_dropped():
    assert _pub()._postprocess(_raw_output([(100.0, 5.0, 200.0, 50.0)]), 1242, 375) == []


