"""Vectorised ``_postprocess`` (2026-12-19) must give exactly what the old per-anchor loop gave.

The reference below is the pre-vectorisation loop, kept verbatim as an oracle.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.common.types import Detection
from src.perception.detection.inference_publisher import (
    InferencePublisher,
    _output_layout,
    letterbox_params,
)

NC = 3


def _pub(conf: float = 0.25) -> InferencePublisher:
    return InferencePublisher(
        onnx_path="fake.onnx", producer=MagicMock(), conf=conf, class_names=["car", "ped", "cyc"],
    )


def _reference(pub: InferencePublisher, outputs, orig_w: int, orig_h: int) -> list[Detection]:
    raw = outputs[0]
    axis, _nc = _output_layout(raw.shape)
    if axis == 1:
        raw = raw.transpose(0, 2, 1)
    detections = []
    scale, pad_x, pad_y, _, _ = letterbox_params(orig_w, orig_h, pub.imgsz)
    for pred in raw[0]:
        x_c, y_c, w, h = pred[0], pred[1], pred[2], pred[3]
        class_scores = pred[4:]
        cls_id = int(np.argmax(class_scores))
        conf = float(class_scores[cls_id])
        if conf < pub.conf or cls_id >= len(pub.class_names):
            continue
        x1 = min(max((x_c - w / 2 - pad_x) / scale, 0.0), float(orig_w))
        y1 = min(max((y_c - h / 2 - pad_y) / scale, 0.0), float(orig_h))
        x2 = min(max((x_c + w / 2 - pad_x) / scale, 0.0), float(orig_w))
        y2 = min(max((y_c + h / 2 - pad_y) / scale, 0.0), float(orig_h))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(class_id=cls_id, class_name=pub.class_names[cls_id],
                                    confidence=conf, bbox=(x1, y1, x2, y2)))
    return pub._nms(detections)


def _random_raw(rng: np.random.Generator, n: int, transposed: bool) -> np.ndarray:
    boxes = np.column_stack([
        rng.uniform(-20, 660, n), rng.uniform(-20, 660, n),  # centres, some in/over the padding
        rng.uniform(1, 200, n), rng.uniform(1, 200, n),
    ])
    scores = rng.uniform(0, 1, (n, NC)) ** 3  # most anchors below the threshold, like real output
    scores[rng.integers(0, n, n // 20)] = 0.5  # exact ties between classes -> argmax picks the first
    raw = np.concatenate([boxes, scores], axis=1).astype(np.float32)[None]  # (1, N, 4+nc)
    return raw.transpose(0, 2, 1).copy() if transposed else raw


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("size", [(1242, 375), (640, 480), (375, 1242)])
def test_vectorised_matches_reference_loop(seed, transposed, size):
    rng = np.random.default_rng(seed)
    pub = _pub()
    outputs = [_random_raw(rng, 600, transposed)]
    got = pub._postprocess(outputs, *size)
    want = _reference(pub, outputs, *size)
    assert got == want  # same classes, confidences, boxes and order
    assert all(type(v) is float for d in got for v in (*d.bbox, d.confidence))
    assert all(type(d.class_id) is int for d in got)


def test_nothing_above_threshold_returns_empty():
    raw = np.zeros((1, 4 + NC, 50), dtype=np.float32)
    assert _pub()._postprocess([raw], 1242, 375) == []


def test_threshold_is_inclusive_like_the_loop():
    raw = np.zeros((1, 4 + NC, 50), dtype=np.float32)
    raw[0, :4, 0] = (320, 320, 50, 50)
    raw[0, 4, 0] = np.float32(0.25)
    pub = _pub(conf=float(np.float32(0.25)))
    assert pub._postprocess([raw], 640, 640) == _reference(pub, [raw], 640, 640)
    assert len(pub._postprocess([raw], 640, 640)) == 1
