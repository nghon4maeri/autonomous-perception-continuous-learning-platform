"""Boxes of a teacher model as training labels: which ones to keep, and how good they are compared with real labels.

Each box has one of three fates by its score: a label, a place that is painted over because the teacher is not sure what
is there, or nothing. Without the second one, every object that the teacher misses teaches the student "nothing here".

Boxes are pixels ``x_min, y_min, x_max, y_max``, origin in the top left corner of the picture. No PyTorch here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common.image import Box, hidden_pixels

IOU_MATCH = 0.5  # a label counts as right when it overlaps a real box of its class at least this much
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


@dataclass(frozen=True)
class Detections:
    classes: np.ndarray  # (n,) index into the class list
    scores: np.ndarray  # (n,)
    boxes: np.ndarray  # (n, 4)


@dataclass(frozen=True)
class Truth:
    classes: np.ndarray  # (m,)
    boxes: np.ndarray  # (m, 4)
    ignore: np.ndarray  # (k, 4) regions where the dataset says that it has not labelled everything


@dataclass(frozen=True)
class Matched:
    """Detections of one class over all pictures. ``right``: overlaps a real box that no better one has taken."""

    scores: np.ndarray
    right: np.ndarray
    real: int  # number of real boxes

    def at(self, threshold: float) -> tuple[float, float]:
        """(precision, recall) of the labels with at least this score. No labels: precision 0."""
        kept = self.right[self.scores >= threshold]
        found = int(kept.sum())
        return found / len(kept) if len(kept) else 0.0, found / self.real if self.real else 0.0


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.clip(high - low, 0, None).prod(axis=2)


def _area(a: np.ndarray) -> np.ndarray:
    return (a[:, 2:] - a[:, :2]).prod(axis=1)


def _match_picture(found: Detections, truth: Truth, cls: int) -> list[tuple[float, bool]]:
    pick = np.flatnonzero(found.classes == cls)
    pick = pick[np.argsort(-found.scores[pick], kind="stable")]
    boxes, real = found.boxes[pick], truth.boxes[truth.classes == cls]
    common = _overlap(boxes, real)
    iou = common / np.maximum(_area(boxes)[:, None] + _area(real)[None] - common, 1e-9)
    ignored = (_overlap(boxes, truth.ignore) > 0.5 * _area(boxes)[:, None]).any(axis=1)
    out = []
    for i, score in enumerate(found.scores[pick]):
        best = int(iou[i].argmax()) if len(real) else -1
        if best >= 0 and iou[i, best] >= IOU_MATCH:
            iou[:, best] = -1  # taken
            out.append((float(score), True))
        elif not ignored[i]:
            out.append((float(score), False))
    return out


def match(pictures: Iterable[tuple[Detections, Truth]], labels: Sequence[str]) -> dict[str, Matched]:
    pictures = list(pictures)
    result = {}
    for cls, label in enumerate(labels):
        rows = [row for found, truth in pictures for row in _match_picture(found, truth, cls)]
        result[label] = Matched(
            np.array([s for s, _ in rows], dtype=float), np.array([r for _, r in rows], dtype=bool),
            sum(int((truth.classes == cls).sum()) for _, truth in pictures),
        )
    return result


def pick_thresholds(matched: Mapping[str, Matched]) -> dict[str, float]:
    """Per class the score with the best balance (F1) of wrong and missing labels: both teach the student a mistake."""

    def f1(m: Matched, threshold: float) -> float:
        precision, recall = m.at(threshold)
        return 2 * precision * recall / (precision + recall) if precision else 0.0

    return {label: float(max(THRESHOLDS, key=lambda t: f1(m, t))) for label, m in matched.items()}


def quality(matched: Mapping[str, Matched], thresholds: Mapping[str, float]) -> dict[str, dict[str, float]]:
    out = {}
    for label, m in matched.items():
        precision, recall = m.at(thresholds[label])
        out[label] = {"precision": precision, "recall": recall, "real_boxes": m.real}
    return out


def covered(
    pictures: Iterable[tuple[Detections, Truth, tuple[int, int]]], thresholds: Mapping[str, float], hide_from: float,
    labels: Sequence[str],
) -> tuple[dict[str, float], float]:
    """-> (per class the share of the real boxes that do not teach "nothing here", share of the picture area painted over)

    Such a box has a label of its class, or at least half of it is painted over. The third element of a picture is its
    size (width, height).
    """
    safe, real, areas = np.zeros(len(labels)), np.zeros(len(labels)), []
    for found, truth, size in pictures:
        kept = to_labels(found, thresholds, size, labels)
        hidden = hidden_pixels(size, to_hide(found, thresholds, hide_from, size, labels), [_corners(b) for b in kept])
        areas.append(hidden.mean())
        labelled = np.zeros(len(truth.boxes), bool)
        for label in sorted(kept, key=lambda b: -b["score"]):  # one label is one object, also in a crowd
            corners = np.array([_corners(label)], dtype=float)
            common = _overlap(corners, truth.boxes)[0]
            iou = common / np.maximum(_area(corners) + _area(truth.boxes) - common, 1e-9)
            iou[labelled | (truth.classes != labels.index(label["label"]))] = -1
            if len(iou) and iou.max() >= IOU_MATCH:
                labelled[iou.argmax()] = True
        for box, cls, done in zip(truth.boxes, truth.classes, labelled, strict=True):
            x0, y0, x1, y1 = np.clip(np.round(box), 0, None).astype(int)
            inside = hidden[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)]
            safe[cls] += done or (inside.size > 0 and inside.mean() >= 0.5)
            real[cls] += 1
    share = {label: float(s / r) if r else 0.0 for label, s, r in zip(labels, safe, real, strict=True)}
    return share, float(np.mean(areas))


def too_weak(measured: Mapping[str, Mapping[str, float]], min_precision: float, min_covered: float) -> list[str]:
    """Reasons why a teacher must not label anything. A class or a value without a measurement counts as too weak."""
    return [
        f"{label}: {name} {q.get(name, math.nan):.3f} is below {least}"
        for label, q in measured.items()
        for name, least in (("precision", min_precision), ("covered", min_covered))
        if not q.get(name, math.nan) >= least
    ]


def to_labels(
    found: Detections, thresholds: Mapping[str, float], size: tuple[int, int], labels: Sequence[str]
) -> list[dict[str, Any]]:
    """The boxes that become labels, cut at the border of the picture. The format is the one of a reviewed manifest."""
    width, height = size
    out = []
    for cls, score, box in zip(found.classes, found.scores, found.boxes, strict=True):
        label = labels[int(cls)]
        x0, x1 = (min(max(float(v), 0.0), float(width)) for v in (box[0], box[2]))
        y0, y1 = (min(max(float(v), 0.0), float(height)) for v in (box[1], box[3]))
        if score >= thresholds[label] and x0 < x1 and y0 < y1:
            out.append({"label": label, "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1, "score": round(float(score), 4)})
    return out


def _corners(label: Mapping[str, Any]) -> Box:
    return label["x_min"], label["y_min"], label["x_max"], label["y_max"]


def to_hide(
    found: Detections, thresholds: Mapping[str, float], hide_from: float, size: tuple[int, int], labels: Sequence[str]
) -> list[Box]:
    """The boxes that are too uncertain for a label but may well be an object, cut at the border of the picture."""
    unsure = found.scores < np.array([thresholds[labels[int(c)]] for c in found.classes], dtype=float)
    pick = np.flatnonzero(unsure & (found.scores >= hide_from))
    rest = Detections(found.classes[pick], found.scores[pick], found.boxes[pick])
    return [_corners(b) for b in to_labels(rest, dict.fromkeys(labels, 0.0), size, labels)]
