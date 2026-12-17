"""TrackManager: connects detection pipeline → tracker → Annotation + Kafka publish.

Handles sequence lifecycle:
  - reset() between sequences (track IDs must not bleed across sequences)
  - Convert TrackedObject → datasets.adapters.schema.Annotation
  - Optionally publish track results to Kafka apcl.inference.results
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from datasets.adapters.schema import Annotation, BoundingBox2D, SensorFrame
from src.common.types import Detection, TrackedObject
from src.perception.tracking.tracker_factory import _BoxmotTracker

logger = logging.getLogger(__name__)


@dataclass
class SequenceTrackResult:
    """Tracking results for a single frame."""

    sequence_id: str
    frame_id: str
    timestamp: float
    tracks: list[TrackedObject]
    annotations: list[Annotation]  # same tracks converted to canonical schema


def _tracked_to_annotation(t: TrackedObject) -> Annotation:
    """Convert TrackedObject → canonical Annotation.

    tracking_id is guaranteed to be a string (enforced in tracker_factory).
    """
    return Annotation(
        class_id=t.class_id,
        class_name=t.class_name,
        confidence=t.confidence,
        tracking_id=t.track_id,          # always str — dataset-integrity rule
        bbox_2d=BoundingBox2D(
            x_min=t.bbox[0],
            y_min=t.bbox[1],
            x_max=t.bbox[2],
            y_max=t.bbox[3],
        ),
    )


@dataclass
class TrackManager:
    """Orchestrates detection + tracking for a sequence.

    Usage::

        manager = TrackManager(tracker=tracker, publisher=publisher)
        for seq_id in adapter.list_sequences():
            manager.reset()   # critical: reset between sequences
            for frame in adapter.iter_frames(seq_id):
                img = cv2.imread(str(uri_to_local_path(frame.cameras["cam2"].image_uri)))
                result = manager.process_frame(frame, img)
    """

    tracker: _BoxmotTracker
    publisher: Any | None = None     # InferencePublisher (optional)
    _current_sequence_id: str = field(init=False, default="")

    def __post_init__(self) -> None:
        pub_names = getattr(self.publisher, "class_names", None)
        trk_names = getattr(self.tracker, "class_names", None)
        if isinstance(pub_names, (list, tuple)) and isinstance(trk_names, (list, tuple)) \
                and list(pub_names) != list(trk_names):
            raise ValueError(
                f"Tracker class names {list(trk_names)} != publisher class names {list(pub_names)}; "
                "build the tracker with class_names=publisher.class_names"
            )

    def reset(self) -> None:
        """Must be called between sequences to prevent track ID bleed-over."""
        self.tracker.reset()
        self._current_sequence_id = ""
        logger.debug("TrackManager reset.")

    def process_frame(self, frame: SensorFrame, img: np.ndarray) -> SequenceTrackResult:
        """Run detection + tracking on a single frame.

        Args:
            frame: SensorFrame from dataset adapter
            img:   BGR image as (H, W, 3) uint8 numpy array

        Returns:
            SequenceTrackResult with both TrackedObjects and Annotations.
        """
        # Guard: warn if sequence changed without reset
        if self._current_sequence_id and self._current_sequence_id != frame.sequence_id:
            logger.warning(
                "Sequence changed from '%s' to '%s' without reset() — "
                "track IDs may be incorrect. Call reset() between sequences.",
                self._current_sequence_id,
                frame.sequence_id,
            )
        self._current_sequence_id = frame.sequence_id

        detections: list[Detection] = []
        if self.publisher is not None:
            detections = self.publisher.infer(frame, img)  # infer only; publish after tracking

        tracks = self.tracker.update(detections, img)
        if self.publisher is not None:
            # one message per frame, with the tracker's string ids attached to the detections
            self.publisher.publish(frame, detections, tracks)
        annotations = [_tracked_to_annotation(t) for t in tracks]

        return SequenceTrackResult(
            sequence_id=frame.sequence_id,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            tracks=tracks,
            annotations=annotations,
        )

    def process_sequence(
        self,
        sequence_id: str,
        frame_generator: Any,
        img_loader: Any,
    ) -> list[SequenceTrackResult]:
        """Process an entire sequence, resetting state at the start.

        Args:
            sequence_id:     Sequence identifier (for logging)
            frame_generator: Iterator of SensorFrame objects
            img_loader:      Callable(SensorFrame) → np.ndarray (loads the image)

        Returns:
            List of per-frame results.
        """
        self.reset()
        results = []
        for frame in frame_generator:
            img = img_loader(frame)
            result = self.process_frame(frame, img)
            results.append(result)
        logger.info("Processed sequence %s: %d frames", sequence_id, len(results))
        return results
