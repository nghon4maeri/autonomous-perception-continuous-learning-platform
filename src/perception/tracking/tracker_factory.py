"""Multi-object tracker factory wrapping the boxmot library.

Supported trackers:
  - bytetrack  : BYTE association (Zhang et al. ECCV 2022)
  - ocsort     : Observation-Centric SORT (Cao et al. ECCV 2022)
  - botsort    : BoT-SORT with optional ReID (Aharon et al. 2022)

boxmot 26.0.0 API (verified against the installed source and by running update()):
  - Classes : boxmot.ByteTrack, boxmot.OcSort, boxmot.BotSort
  - Ctor    : ``(config: XConfig | None = None, *, kalman=None, **BoxTrackerOptions)``;
              BoxTrackerOptions = class_ids, class_names, per_class, is_obb,
              mask_guidance, edgetam. There is NO ``device`` and NO ``yaml_file``.
              BotSort additionally takes ``reid: ReIDConfig | AppearanceEncoder | None``.
  - Configs : boxmot.ByteTrackConfig / OcSortConfig / BotSortConfig, frozen dataclasses
              (``TrackerConfig.from_mapping`` builds them from a dict).
  - Input   : np.ndarray (N, 6)  [x1, y1, x2, y2, conf, cls]  float32
  - Output  : np.ndarray (M, 8)  float64 [x1, y1, x2, y2, track_id, conf, cls, det_ind]

IMPORTANT — dataset-integrity rule:
  tracking_id MUST be a string. Never store integer track IDs in Annotation objects.
  Convert immediately: ``str(int(row[4]))``
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common.types import Detection, TrackedObject

logger = logging.getLogger(__name__)

SUPPORTED_TRACKERS = frozenset({"bytetrack", "ocsort", "botsort"})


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
        det_index = int(row[7]) if len(row) > 7 and row[7] >= 0 else None
        result.append(TrackedObject(
            track_id=track_id,
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            bbox=(x1, y1, x2, y2),
            is_new=track_id not in prev_ids,
            det_index=det_index,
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

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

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


# tracker name -> (tracker class name, config class name) in boxmot 26
_BOXMOT_NAMES = {
    "bytetrack": ("ByteTrack", "ByteTrackConfig"),
    "ocsort": ("OcSort", "OcSortConfig"),
    "botsort": ("BotSort", "BotSortConfig"),
}


def _load_config_values(config_cls: Any, config_path: str | Path | None) -> dict[str, Any]:
    """Read an optional flat ``key: value`` YAML file; reject unknown keys with ValueError."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tracker config not found: {path}")
    values = yaml.safe_load(path.read_text())
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"Tracker config {path} must be a YAML mapping of parameter -> value")
    unknown = sorted(set(values) - set(config_cls.fields()))
    if unknown:
        raise ValueError(
            f"Unknown {config_cls.__name__} parameter(s) in {path}: {', '.join(map(str, unknown))}. "
            f"Valid: {sorted(config_cls.fields())}"
        )
    return values


class TrackerFactory:
    """Creates a boxmot tracker by name.

    Usage::

        tracker = TrackerFactory.create("bytetrack", class_names=publisher.class_names)
        for frame in sequence:
            detections = publisher.process_frame(frame)
            img = cv2.imread(str(uri_to_local_path(frame.cameras["cam2"].image_uri)))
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
        """Build a tracker.

        ``device`` only reaches boxmot through ``ReIDConfig`` (BotSort with ReID weights);
        ByteTrack and OcSort are CPU/NumPy trackers whose constructors have no device.
        """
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
        tracker_name, config_name = _BOXMOT_NAMES[name]
        tracker_cls = getattr(boxmot, tracker_name)
        config_cls = getattr(boxmot, config_name)
        values = _load_config_values(config_cls, config_path)

        if name != "botsort":
            return tracker_cls(config_cls.from_mapping(values))

        if reid_weights:
            reid = boxmot.ReIDConfig(Path(reid_weights), device=device, allow_download=False)
            return tracker_cls(config_cls.from_mapping(values), reid=reid)

        # No ReID weights: appearance matching must be off, otherwise boxmot lazily builds
        # (and downloads) its default encoder.
        if values.get("use_embeddings", False):
            logger.warning("BotSort use_embeddings=true ignored: no reid_weights given.")
        logger.warning("BotSort running without ReID weights — appearance matching disabled.")
        values = {**values, "use_embeddings": False}
        return tracker_cls(config_cls.from_mapping(values))
