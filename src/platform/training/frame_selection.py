"""Choose which unlabelled pictures are worth labelling, by what a model and an embedding say about them.

The three ideas (disagreement between a picture and its mirror image, distance from the training pictures, a spread-out
choice) come from DriveLens (MIT License, see THIRD_PARTY_NOTICES.txt). Written again here for arrays. None of the functions takes a label of the pictures: in production there is none.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def mirror(boxes: np.ndarray, width: float) -> np.ndarray:
    """Boxes (x0, y0, x1, y1) found in a mirrored picture, in the coordinates of the original one."""
    out = np.array(boxes, dtype=float).reshape(-1, 4)
    out[:, [0, 2]] = width - out[:, [2, 0]]
    return out


def instability(boxes: np.ndarray, classes: np.ndarray, other_boxes: np.ndarray, other_classes: np.ndarray) -> float | None:
    """0: both views show the same boxes; towards 1: many boxes do not agree. None when neither view has a box.

    Boxes are matched one to one, the largest overlap first. A pair counts with its IoU, a box of another class or without a
    partner counts as no agreement. Unlike the original the sum is divided by one more than the number of boxes: a single box
    that flickers gives 0.5, ten of them 0.91. Otherwise every picture with one such box would share the highest score.
    """
    n, m = len(boxes), len(other_boxes)
    if not n and not m:
        return None
    if not n or not m:
        return (n + m) / (n + m + 1)
    low = np.maximum(boxes[:, None, :2], other_boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], other_boxes[None, :, 2:])
    common = np.clip(high - low, 0, None).prod(axis=2)
    area, other_area = ((b[:, 2:] - b[:, :2]).prod(axis=1) for b in (boxes, other_boxes))
    iou = common / np.maximum(area[:, None] + other_area[None] - common, 1e-12)
    agreement, pairs = 0.0, 0
    while (best := iou.max()) > 0:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        agreement += best * (classes[i] == other_classes[j])
        pairs += 1
        iou[i], iou[:, j] = 0, 0
    count = n + m - pairs
    return float((count - agreement) / (count + 1))


def _unit(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if v.ndim != 2 or not np.isfinite(v).all() or (norm < 1e-12).any():
        raise ValueError("embeddings must be finite and not zero")
    return v / norm


def novelty(pool: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Per picture the cosine distance to the most similar known one, halved to lie in [0, 1]."""
    pool, known = _unit(pool), _unit(known)
    nearest = [(pool[i : i + 1024] @ known.T).max(axis=1) for i in range(0, len(pool), 1024)]
    return np.clip((1 - np.concatenate(nearest)) / 2, 0, 1)


def pick_random(names: Sequence[str], count: int, seed: int) -> list[str]:
    _check(names, count)
    return [names[i] for i in np.random.default_rng(seed).choice(len(names), count, replace=False)]


def pick_highest(names: Sequence[str], scores: Sequence[float | None], count: int) -> list[str]:
    """The highest scores. Pictures without a score are never picked; equal scores go by name."""
    _check(names, count)
    rated = sorted((-s, n) for n, s in zip(names, scores, strict=True) if s is not None)
    if len(rated) < count:
        raise ValueError(f"only {len(rated)} pictures have a score, {count} are wanted")
    return [n for _, n in rated[:count]]


def pick_spread(names: Sequence[str], scores: np.ndarray, embeddings: np.ndarray, count: int, min_distance: float) -> list[str]:
    """One picture after the other: a high score, and far from those already picked (at least ``min_distance``, cosine)."""
    _check(names, count)
    x, scores = _unit(embeddings), np.asarray(scores, dtype=np.float32)
    if not len(names) == len(x) == len(scores):
        raise ValueError("names, scores and embeddings must have the same length")
    order = np.argsort(np.asarray(names))  # equal gains go by name
    x, scores = x[order], scores[order]
    distance, free, picked = np.full(len(x), 2.0, np.float32), np.ones(len(x), bool), []
    while len(picked) < count:
        if not free.any():
            raise ValueError(f"only {len(picked)} pictures are {min_distance} apart, {count} are wanted")
        gain = np.where(free, scores * (0.5 + 0.25 * distance), -np.inf)
        i = int(gain.argmax())
        picked.append(i)
        distance = np.minimum(distance, np.clip(1 - x @ x[i], 0, 2))
        free &= distance >= min_distance
        free[i] = False
    return [names[order[i]] for i in picked]


def _check(names: Sequence[str], count: int) -> None:
    if len(set(names)) != len(names):
        raise ValueError("a picture is listed twice")
    if not 0 < count <= len(names):
        raise ValueError(f"cannot pick {count} of {len(names)} pictures")
