"""Per-image results of an Ultralytics validation, so that mAP50 can be computed again on a resample of the images.

``ValStatsRecorder`` keeps which detections Ultralytics matched to a ground-truth box; ``ValStats.map50`` repeats its
AP50 (101 recall points). With every image counted once the result is the mAP50 that Ultralytics reports.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACT = "val_stats.npz"  # its name in an MLflow run
_RECALL = np.linspace(0, 1, 101)


@dataclass(frozen=True)
class ValStats:
    images: np.ndarray  # file stems, one per image
    det_image: np.ndarray  # index into ``images``, one per detection
    det_conf: np.ndarray
    det_class: np.ndarray
    det_tp50: np.ndarray  # bool: matched a box of its class at IoU 0.5
    gt_image: np.ndarray  # index into ``images``, one per ground-truth box
    gt_class: np.ndarray

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> ValStats:
        with np.load(path, allow_pickle=False) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})

    @cached_property
    def _by_class(self) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """Per class with ground truth: its index, image and match of its detections by falling confidence, image of its boxes."""
        out = []
        for c in np.unique(self.gt_class):
            idx = np.flatnonzero(self.det_class == c)
            idx = idx[np.argsort(-self.det_conf[idx], kind="stable")]
            out.append((int(c), self.det_image[idx], self.det_tp50[idx].astype(float), self.gt_image[self.gt_class == c]))
        return out

    def ap50(self, weights: np.ndarray | None = None) -> dict[int, float]:
        """AP50 of each class that has a ground-truth box. ``weights``: how often each image counts (default: once)."""
        w = np.ones(len(self.images)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (len(self.images),):
            raise ValueError(f"need one weight per image ({len(self.images)}), got shape {w.shape}")
        aps = {}
        for cls, det_image, tp, gt_image in self._by_class:
            n_gt = w[gt_image].sum()
            if n_gt == 0:
                continue  # no such object in this sample
            det_w = w[det_image]
            seen = det_w > 0
            hits, total = np.cumsum((tp * det_w)[seen]), np.cumsum(det_w[seen])
            if not total.size:
                aps[cls] = 0.0
                continue
            envelope = np.maximum.accumulate((hits / total)[::-1])[::-1]
            at = np.searchsorted(hits / n_gt, _RECALL)  # first detection that reaches each recall
            aps[cls] = float(np.append(envelope, 0.0)[at].mean())
        if not aps:
            raise ValueError("no ground-truth box in the sample")
        return aps

    def map50(self, weights: np.ndarray | None = None) -> float:
        """Mean AP50 of the classes. ``weights``: how often each image counts (default: once)."""
        return float(np.mean(list(self.ap50(weights).values())))

    def found(self, cls: int, confidence: float) -> np.ndarray:
        """Per image: how many boxes of a class were found by detections of at least this confidence."""
        hits = (self.det_class == cls) & self.det_tp50 & (self.det_conf >= confidence)
        return np.bincount(self.det_image[hits], minlength=len(self.images))


class ValStatsRecorder:
    """Ultralytics callback for ``on_val_batch_end``: keeps the results of the last full validation of a saved model.

    Validations between epochs (``validator.training``) are skipped: they judge weights that may not be kept.
    """

    def __init__(self) -> None:
        self.stats: ValStats | None = None

    def __call__(self, validator: Any) -> None:
        files = validator.dataloader.dataset.im_files
        if validator.training or validator.seen < len(files):
            return
        s = validator.metrics.stats  # one array per image, in the order of the files
        if any(len(s[k]) != len(files) for k in ("tp", "conf", "pred_cls", "target_cls")):
            raise RuntimeError("the validation results do not have one entry per image")
        index = np.arange(len(files))
        self.stats = ValStats(
            images=np.array([Path(f).stem for f in files]),
            det_image=np.repeat(index, [len(x) for x in s["conf"]]),
            det_conf=np.concatenate(s["conf"]),
            det_class=np.concatenate(s["pred_cls"]).astype(np.int16),
            det_tp50=np.concatenate([x[:, 0] for x in s["tp"]]).astype(bool),
            gt_image=np.repeat(index, [len(x) for x in s["target_cls"]]),
            gt_class=np.concatenate(s["target_cls"]).astype(np.int16),
        )
