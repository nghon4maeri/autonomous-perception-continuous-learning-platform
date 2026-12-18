"""Image preprocessing shared by every inference entry point (publisher, gateway, benchmarks).

Lives in ``src.common`` so platform code (gateway) can use it without importing perception.

Coordinate frame: image plane, absolute pixels, origin top-left, x right, y down.
"""

from __future__ import annotations

import numpy as np

PAD_VALUE = 114  # Ultralytics letterbox gray


def letterbox_params(orig_w: int, orig_h: int, size: int) -> tuple[float, int, int, int, int]:
    """Letterbox geometry for an ``orig_w x orig_h`` image on a ``size x size`` canvas.

    Returns ``(scale, pad_x, pad_y, new_w, new_h)``: the image is resized to ``new_w x new_h``
    (aspect ratio kept) and pasted at ``(pad_x, pad_y)``, centred, with Ultralytics' rounding.
    A pure function of the sizes, so preprocess and postprocess always agree.
    """
    scale = min(size / orig_h, size / orig_w)
    new_w, new_h = round(orig_w * scale), round(orig_h * scale)
    pad_x = round((size - new_w) / 2 - 0.1)
    pad_y = round((size - new_h) / 2 - 0.1)
    return scale, pad_x, pad_y, new_w, new_h


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size x size`` with gray 114 (as in training).

    Returns ``(canvas, scale, (pad_x, pad_y))``.
    """
    import cv2

    h, w = img.shape[:2]
    scale, pad_x, pad_y, new_w, new_h = letterbox_params(w, h, size)
    resized = img if (new_w, new_h) == (w, h) else cv2.resize(img, (new_w, new_h))
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, (pad_x, pad_y)
