"""KITTI tracking evaluation with TrackEval (Kitti2DBox: HOTA, CLEAR, Identity).

Results layout expected by TrackEval::

    <trackers_root>/<tracker>/data/<seq>.txt     one file per sequence, even if empty
    <gt_root>/label_02/<seq>.txt                 KITTI tracking ground truth
    <gt_root>/evaluate_tracking.seqmap.<split>   ``<seq> empty <first> <num_frames>`` rows

Metric scale: fractions in [0, 1] (MOTA may be negative), NOT the percentages TrackEval
prints. HOTA / DetA / AssA / LocA are the mean over the 19 alpha thresholds, which is how
TrackEval's own summary reduces them.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.common.types import TrackedObject

logger = logging.getLogger(__name__)

# KITTI result "type" names TrackEval's Kitti2DBox understands (lower-cased lookup).
_KNOWN_TYPES = frozenset(
    {"car", "van", "truck", "pedestrian", "person", "cyclist", "tram", "misc", "dontcare"}
)
_TYPE_ALIASES = {"person_sitting": "Person"}


def ensure_trackeval_numpy_compat() -> None:
    """Restore the NumPy aliases the pinned TrackEval (12c8791) still uses.

    TrackEval's Kitti2DBox and metrics call ``np.float`` and ``np.int`` which NumPy >= 1.24
    removed (``np.bool`` is back in NumPy 2 as ``np.bool_``). We set the two missing aliases to
    the builtins they used to be, only when absent, instead of patching site-packages.
    Process-wide side effect; harmless for code that does not use the removed names.
    """
    for alias, builtin in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, builtin)


def _kitti_type(class_name: str) -> str:
    name = _TYPE_ALIASES.get(class_name.lower(), class_name)
    if name.lower() not in _KNOWN_TYPES:
        raise ValueError(
            f"Class '{class_name}' is not a KITTI tracking type TrackEval understands "
            f"({sorted(_KNOWN_TYPES)})"
        )
    return name


def write_kitti_tracking_results(
    tracks_by_frame: Mapping[int, Sequence[TrackedObject]],
    path: str | Path,
    num_frames: int | None = None,
) -> Path:
    """Write one sequence's tracks in the KITTI tracking result format.

    Columns: frame, track id, type, truncated, occluded, alpha, x1 y1 x2 y2, h w l, x y z,
    rot_y, score. 2D-only results fill the 3D fields the way KITTI does (-1 for dimensions,
    -1000 for location, -10 for alpha and rotation, -1 for truncation/occlusion). The file is
    always created (empty if there are no tracks) because TrackEval requires one per sequence.
    """
    if num_frames is not None and tracks_by_frame and max(tracks_by_frame) >= num_frames:
        raise ValueError(
            f"frame index {max(tracks_by_frame)} >= num_frames={num_frames} for {path}"
        )
    lines: list[str] = []
    for frame in sorted(tracks_by_frame):
        for t in tracks_by_frame[frame]:
            x1, y1, x2, y2 = t.bbox
            lines.append(
                f"{frame} {int(t.track_id)} {_kitti_type(t.class_name)} -1 -1 -10 "
                f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} -1 -1 -1 -1000 -1000 -1000 -10 "
                f"{t.confidence:.6f}"
            )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{ln}\n" for ln in lines))
    return out


def _mean(x: Any) -> float:
    return float(np.mean(x))




def evaluate_kitti_tracking(
    gt_root: str | Path,
    trackers_root: str | Path,
    tracker_names: Sequence[str],
    split: str = "val",
    classes: Sequence[str] = ("car", "pedestrian"),
) -> dict[str, dict[str, dict[str, float]]]:
    """Score trackers with TrackEval; returns ``{tracker: {class: {HOTA, MOTA, IDF1, ...}}}``.

    All TrackEval configuration is passed explicitly (no global/default config, no home paths,
    no plots, nothing printed). Raises if TrackEval cannot evaluate a tracker.
    """
    ensure_trackeval_numpy_compat()
    import trackeval

    gt_root, trackers_root = Path(gt_root), Path(trackers_root)
    eval_config = {
        "USE_PARALLEL": False,
        "BREAK_ON_ERROR": True,
        "RETURN_ON_ERROR": False,
        "LOG_ON_ERROR": None,
        "PRINT_RESULTS": False,
        "PRINT_ONLY_COMBINED": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "DISPLAY_LESS_PROGRESS": False,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_EMPTY_CLASSES": True,
        "OUTPUT_DETAILED": False,
        "PLOT_CURVES": False,
    }
    dataset_config = {
        "GT_FOLDER": str(gt_root),
        "TRACKERS_FOLDER": str(trackers_root),
        "OUTPUT_FOLDER": str(trackers_root),
        "TRACKERS_TO_EVAL": list(tracker_names),
        "CLASSES_TO_EVAL": [c.lower() for c in classes],
        "SPLIT_TO_EVAL": split,
        "INPUT_AS_ZIP": False,
        "PRINT_CONFIG": False,
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "",
        "TRACKER_DISPLAY_NAMES": None,
    }
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.Kitti2DBox(dataset_config)
    metrics = [
        trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    output_res, output_msg = evaluator.evaluate([dataset], metrics)
    per_dataset = output_res[dataset.get_name()]
    messages = output_msg[dataset.get_name()]

    results: dict[str, dict[str, dict[str, float]]] = {}
    for tracker in tracker_names:
        res = per_dataset.get(tracker)
        if res is None:
            raise RuntimeError(f"TrackEval failed for tracker '{tracker}': {messages.get(tracker)}")
        results[tracker] = {}
        for cls in (c.lower() for c in classes):
            r = res["COMBINED_SEQ"][cls]
            hota, clear, ident, count = r["HOTA"], r["CLEAR"], r["Identity"], r["Count"]
            results[tracker][cls] = {
                "HOTA": _mean(hota["HOTA"]),
                "DetA": _mean(hota["DetA"]),
                "AssA": _mean(hota["AssA"]),
                "LocA": _mean(hota["LocA"]),
                "MOTA": float(clear["MOTA"]),
                "MOTP": float(clear["MOTP"]),
                "IDSW": int(clear["IDSW"]),
                "CLR_TP": int(clear["CLR_TP"]),
                "CLR_FN": int(clear["CLR_FN"]),
                "CLR_FP": int(clear["CLR_FP"]),
                "IDF1": float(ident["IDF1"]),
                "IDR": float(ident["IDR"]),
                "IDP": float(ident["IDP"]),
                "num_gt_dets": int(count["GT_Dets"]),
                "num_tracker_dets": int(count["Dets"]),
            }
    return results
