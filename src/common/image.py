"""Image preprocessing shared by every inference entry point (publisher, gateway, benchmarks).

Lives in ``src.common`` so platform code (gateway) can use it without importing perception.

Coordinate frame: image plane, absolute pixels, origin top-left, x right, y down.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

PAD_VALUE = 114  # Ultralytics letterbox gray


Box = tuple[float, float, float, float]
Size = int | tuple[int, int]  # square, or (height, width)


def letterbox_params(orig_w: int, orig_h: int, size: Size) -> tuple[float, int, int, int, int]:
    """Letterbox geometry for an ``orig_w x orig_h`` image on a canvas of ``size``.

    Returns ``(scale, pad_x, pad_y, new_w, new_h)``: the image is resized to ``new_w x new_h``
    (aspect ratio kept) and pasted at ``(pad_x, pad_y)``, centred, with Ultralytics' rounding.
    A pure function of the sizes, so preprocess and postprocess always agree.
    """
    height, width = (size, size) if isinstance(size, int) else size
    scale = min(height / orig_h, width / orig_w)
    new_w, new_h = round(orig_w * scale), round(orig_h * scale)
    pad_x = round((width - new_w) / 2 - 0.1)
    pad_y = round((height - new_h) / 2 - 0.1)
    return scale, pad_x, pad_y, new_w, new_h


def letterbox(img: np.ndarray, size: Size) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size`` with gray 114 (as in training).

    Returns ``(canvas, scale, (pad_x, pad_y))``.
    """
    import cv2

    h, w = img.shape[:2]
    scale, pad_x, pad_y, new_w, new_h = letterbox_params(w, h, size)
    resized = img if (new_w, new_h) == (w, h) else cv2.resize(img, (new_w, new_h))
    height, width = (size, size) if isinstance(size, int) else size
    canvas = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, (pad_x, pad_y)


def hidden_pixels(size: tuple[int, int], hidden: Iterable[Box], kept: Iterable[Box]) -> np.ndarray:
    """(height, width), True where a picture of ``size`` (width, height) is painted over: the ``hidden`` boxes without the
    ``kept`` ones, so that no labelled object loses pixels. Boxes are pixel corners x0, y0, x1, y1."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for boxes, value in ((hidden, True), (kept, False)):
        for x0, y0, x1, y1 in boxes:
            mask[int(y0) : math.ceil(y1), int(x0) : math.ceil(x1)] = value
    return mask


def image_stats(img: np.ndarray) -> dict[str, float | int]:
    """Cheap per-image statistics for drift/anomaly (apcl.inference.logs ``image_stats``).

    ``brightness`` = mean gray level (0-255); ``blur_score`` = variance of the Laplacian of the
    gray image (lower = blurrier, 0 for a flat image). ``img`` is BGR (or gray) uint8.
    """
    import cv2

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    return {
        "width": int(w),
        "height": int(h),
        "brightness": float(gray.mean()),
        # 16 bits hold every value of this filter; 64 bits need 16 bytes per pixel, too much for a large picture.
        "blur_score": float(cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))[1][0, 0] ** 2),
    }
