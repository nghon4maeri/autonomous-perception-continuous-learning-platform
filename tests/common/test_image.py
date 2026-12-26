"""Task 3.0a: letterbox lives in src.common.image so platform code never imports perception."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.common.image import PAD_VALUE, hidden_pixels, letterbox, letterbox_params

REPO = Path(__file__).resolve().parents[2]


def test_letterbox_params_kitti_geometry():
    scale, pad_x, pad_y, new_w, new_h = letterbox_params(1242, 375, 640)
    assert (new_w, new_h) == (640, 193)
    assert pad_x == 0
    assert pad_y == 223
    assert scale == pytest.approx(640 / 1242)


def test_letterbox_pads_with_gray():
    pytest.importorskip("cv2")
    img = np.zeros((375, 1242, 3), dtype=np.uint8)
    out, _scale, (pad_x, pad_y) = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert PAD_VALUE == 114
    assert out[0, 0, 0] == PAD_VALUE
    assert out[pad_y + 1, pad_x + 1, 0] == 0


def test_letterbox_to_a_wide_canvas():
    pytest.importorskip("cv2")
    out, scale, (pad_x, pad_y) = letterbox(np.zeros((375, 1242, 3), dtype=np.uint8), (224, 640))
    assert out.shape == (224, 640, 3) and scale == pytest.approx(640 / 1242)
    assert (pad_x, pad_y) == (0, 15) and out[14, 0, 0] == PAD_VALUE and out[15, 0, 0] == 0


def test_hidden_places_leave_the_kept_boxes_visible():
    mask = hidden_pixels((10, 6), [(1.5, 1, 6.2, 5)], [(4, 0, 9, 3)])
    assert mask.shape == (6, 10) and mask[1:5, 1:4].all() and mask[3:5, 4:7].all()
    assert not mask[:3, 4:].any() and mask.sum() == 4 * 3 + 2 * 3


def test_publisher_reuses_common_letterbox():
    from src.perception.detection import inference_publisher

    assert inference_publisher.letterbox is letterbox
    assert inference_publisher.letterbox_params is letterbox_params


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


@pytest.mark.parametrize("layer", ["src/platform", "src/common"])
def test_layer_does_not_import_perception(layer):
    offenders = [
        str(p.relative_to(REPO))
        for p in sorted((REPO / layer).rglob("*.py"))
        if any(m == "src.perception" or m.startswith("src.perception.") for m in _imported_modules(p))
    ]
    assert offenders == []
