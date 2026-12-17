"""Multi-object tracker factory wrapping the boxmot library.

Supported trackers:
  - bytetrack  : BYTE association (Zhang et al. ECCV 2022)
  - ocsort     : Observation-Centric SORT (Cao et al. ECCV 2022)
  - botsort    : BoT-SORT with optional ReID (Aharon et al. 2022)

boxmot unified API:
  - Input  : np.ndarray (N, 6)  [x1, y1, x2, y2, conf, cls]  float32
  - Output : np.ndarray (M, 8)  [x1, y1, x2, y2, track_id, conf, cls, orig_idx]

IMPORTANT — dataset-integrity rule:
  tracking_id MUST be a string. Never store integer track IDs in Annotation objects.
  Convert immediately: ``str(int(row[4]))``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.perception.detection.inference_publisher import Detection

logger = logging.getLogger(__name__)

SUPPORTED_TRACKERS = frozenset({"bytetrack", "ocsort", "botsort"})


@dataclass
class TrackedObject:
    """Single tracked object output from the tracker.

    track_id is ALWAYS a string to satisfy dataset-integrity rules.
    """

    track_id: str           # str — dataset-integrity rule: tracking_id must be a string
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]       # [x1, y1, x2, y2] absolute pixel coords
    is_new: bool = False    # first frame this track is confirmed


def _detections_to_numpy(detections: list[Detection]) -> np.ndarray:
    """Convert Detection objects → boxmot input array (N, 6) float32."""
    if not detections:
        return np.empty((0, 6), dtype=np.float32)
    rows = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        rows.append([x1, y1, x2, y2, d.confidence, float(d.class_id)])
    return np.array(rows, dtype=np.float32)


def _numpy_to_tracked(
    tracks: np.ndarray,
    class_names: list[str],
    prev_ids: set[str],
) -> list[TrackedObject]:
    """Convert boxmot output array (M, 8) → list of TrackedObject.

    track_id is converted to str immediately.
    """
    result = []
    for row in tracks:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        track_id = str(int(row[4]))          # STRING — dataset-integrity rule
        conf = float(row[5])
        cls_id = int(row[6])
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"cls{cls_id}"
        result.append(TrackedObject(
            track_id=track_id,
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            bbox=[x1, y1, x2, y2],
            is_new=track_id not in prev_ids,
        ))
    return result


class _BoxmotTracker:
    """Thin wrapper around a boxmot tracker instance.

    Handles the detection→numpy conversion and track_id string enforcement.
    """

    def __init__(self, inner: Any, class_names: list[str]):
        self._inner = inner
        self._class_names = class_names
        self._prev_ids: set[str] = set()

    def update(self, detections: list[Detection], img: np.ndarray) -> list[TrackedObject]:
        """Update tracker with new detections.

        Args:
            detections: Output from InferencePublisher.process_frame()
            img:        BGR image as numpy array (H, W, 3) uint8

        Returns:
            List of confirmed tracked objects with string track_id.
        """
        dets_np = _detections_to_numpy(detections)
        try:
            tracks_np = self._inner.update(dets_np, img)
        except Exception as exc:
            logger.error("Tracker update failed: %s", exc)
            return []

        if tracks_np is None or len(tracks_np) == 0:
            self._prev_ids = set()
            return []

        result = _numpy_to_tracked(tracks_np, self._class_names, self._prev_ids)
        self._prev_ids = {t.track_id for t in result}
        return result

    def reset(self) -> None:
        """Reset tracker state between sequences."""
        if hasattr(self._inner, "reset"):
            self._inner.reset()
        self._prev_ids = set()


class TrackerFactory:
    """Creates a boxmot tracker by name.

    Usage::

        tracker = TrackerFactory.create("bytetrack", class_names=YOLO_CLASSES)
        for frame in sequence:
            detections = publisher.process_frame(frame)
            img = cv2.imread(frame.cameras["cam2"].image_uri)
            tracks = tracker.update(detections, img)
    """

    @staticmethod
    def create(
        name: str,
        class_names: list[str],
        config_path: str | Path | None = None,
        device: str = "cpu",
        reid_weights: str | Path | None = None,
    ) -> _BoxmotTracker:
        name = name.lower()
        if name not in SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unknown tracker '{name}'. Supported: {sorted(SUPPORTED_TRACKERS)}"
            )

        try:
            import boxmot
        except ImportError as exc:
            raise ImportError("boxmot is required — pip install boxmot") from exc

        inner = TrackerFactory._build_inner(name, boxmot, config_path, device, reid_weights)
        logger.info("Created tracker: %s (device=%s)", name, device)
        return _BoxmotTracker(inner=inner, class_names=class_names)

    @staticmethod
    def _build_inner(
        name: str,
        boxmot: Any,
        config_path: str | Path | None,
        device: str,
        reid_weights: str | Path | None,
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if device != "cpu":
            import torch
            kwargs["device"] = torch.device(device)

        if name == "bytetrack":
            # ByteTrack: no ReID model needed — IoU-only association
            tracker_cls = getattr(boxmot, "BYTETracker", None) or getattr(boxmot, "ByteTrack")
            if config_path:
                return tracker_cls(yaml_file=Path(config_path), **kwargs)
            return tracker_cls(**kwargs)

        elif name == "ocsort":
            tracker_cls = getattr(boxmot, "OcSort", None) or getattr(boxmot, "OCSORT")
            if config_path:
                return tracker_cls(yaml_file=Path(config_path), **kwargs)
            return tracker_cls(**kwargs)

        elif name == "botsort":
            # BoTSORT optionally uses a ReID model for appearance-based association
            tracker_cls = getattr(boxmot, "BoTSORT", None) or getattr(boxmot, "BOTSORT")
            if reid_weights:
                return tracker_cls(reid_weights=Path(reid_weights), **kwargs)
            # Without ReID weights, BoTSORT degrades to IoU + Kalman (like SORT)
            logger.warning("BoTSORT running without ReID weights — appearance matching disabled.")
            if config_path:
                return tracker_cls(yaml_file=Path(config_path), **kwargs)
            return tracker_cls(**kwargs)

        raise ValueError(f"Unexpected tracker name: {name}")
