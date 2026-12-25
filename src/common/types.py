"""Runtime types shared across tracks (perception, fusion, platform).

Architecture: annotation (ground-truth) types stay canonical in
``datasets/adapters/schema.py``. This module holds *runtime* types produced by
inference/tracking/fusion, and re-exports ``CoordinateFrame`` from the schema so
there is a single frame vocabulary.

Coordinate frames
-----------------
- ``Detection.bbox`` / ``TrackedObject.bbox``: image plane, absolute pixels,
  ``(x1, y1, x2, y2)``, origin at top-left, x right, y down.
- ``FusedTrack``: ``position`` (x, y) [m] and ``velocity`` (vx, vy) [m/s] are in
  ``coordinate_frame`` (same frame for both), a *fixed* frame (ODOM or MAP).
  State order of ``covariance`` is [x, y, vx, vy].
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from datasets.adapters.schema import CoordinateFrame

__all__ = ["CoordinateFrame", "Detection", "FusedTrack", "TrackedObject"]

_FIXED_FRAMES = frozenset({CoordinateFrame.ODOM, CoordinateFrame.MAP})


def _coerce_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox must be a sequence of 4 numbers, got {bbox!r}") from exc
    if len(values) != 4:
        raise ValueError(f"bbox must have exactly 4 values (x1, y1, x2, y2), got {len(values)}")
    return values  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Detection:
    """2D detection. bbox = (x1, y1, x2, y2) absolute pixels, image plane."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bbox", _coerce_bbox(self.bbox))


@dataclass(frozen=True, slots=True)
class TrackedObject:
    """2D tracker output. track_id is ALWAYS str (dataset-integrity rule).

    bbox = (x1, y1, x2, y2) absolute pixels, image plane.
    det_index = row of the input detection list this track was associated with in the same
    update (boxmot's ``det_ind`` column), or None when unknown; used to attach ``tracking_id``
    to the right detection when publishing (the tracker's bbox is Kalman-smoothed, so it is
    not equal to the detection's bbox).
    """

    track_id: str
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    is_new: bool = False
    det_index: int | None = None

    def __post_init__(self) -> None:
        tid = str(self.track_id)
        if not tid:
            raise ValueError("track_id must be a non-empty string")
        object.__setattr__(self, "track_id", tid)
        object.__setattr__(self, "bbox", _coerce_bbox(self.bbox))


@dataclass(frozen=True, eq=False)
class FusedTrack:
    """Fused constant-velocity track state.

    position (2,) = (x, y) [m], velocity (2,) = (vx, vy) [m/s], both in
    ``coordinate_frame``, which must be a fixed frame (ODOM or MAP): a
    constant-velocity state cannot live in the moving base_link frame.
    covariance (4, 4) over [x, y, vx, vy]; symmetric positive definite.
    heading [rad] from the X axis towards the Y axis of that frame, and
    size (length, width, height) [m] with the length along the heading;
    None if they are not known.
    """

    track_id: str
    class_name: str
    position: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray
    last_update_timestamp: float
    coordinate_frame: CoordinateFrame = CoordinateFrame.ODOM
    heading: float | None = None
    size: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.heading is not None and not np.isfinite(self.heading):
            raise ValueError(f"heading must be finite, got {self.heading!r}")
        if self.size is not None and not (
            len(self.size) == 3 and np.isfinite(self.size).all() and min(self.size) > 0
        ):
            raise ValueError(f"size must be three positive numbers, got {self.size!r}")
        pos = np.asarray(self.position, dtype=float)
        vel = np.asarray(self.velocity, dtype=float)
        cov = np.asarray(self.covariance, dtype=float)
        if pos.shape != (2,):
            raise ValueError(f"position must have shape (2,), got {pos.shape}")
        if vel.shape != (2,):
            raise ValueError(f"velocity must have shape (2,), got {vel.shape}")
        if cov.shape != (4, 4):
            raise ValueError(f"covariance must have shape (4, 4), got {cov.shape}")
        if not np.allclose(cov, cov.T, atol=1e-9):
            raise ValueError("covariance must be symmetric")
        if not np.all(np.linalg.eigvalsh(cov) > 0):
            raise ValueError("covariance must be positive definite (all eigenvalues > 0)")
        try:
            frame = CoordinateFrame(self.coordinate_frame)
        except ValueError as exc:
            raise ValueError(f"invalid coordinate_frame {self.coordinate_frame!r}") from exc
        if frame not in _FIXED_FRAMES:
            raise ValueError(
                f"coordinate_frame must be a fixed frame (odom or map), got {frame.value!r}"
            )
        object.__setattr__(self, "track_id", str(self.track_id))
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "velocity", vel)
        object.__setattr__(self, "covariance", cov)
        object.__setattr__(self, "coordinate_frame", frame)
