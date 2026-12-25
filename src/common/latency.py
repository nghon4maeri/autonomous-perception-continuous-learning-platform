"""What a latency measurement of a detector is, shared by the measurement (``src/perception/detection/latency.py``) and
the promotion gate. Without PyTorch: the pipeline steps that import the gate have little memory.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

WARMUP, RUNS = 50, 1000  # 10 passes above the p99
# The promotion gate only accepts this protocol: change the text whenever the measurement changes.
PROTOCOL = (
    "encoded image to boxes: decode, letterbox, PyTorch FP16 forward on CUDA, NMS (conf 0.25, iou 0.45); batch 1, "
    f"KITTI val images, {WARMUP} warmup + {RUNS} timed passes"
)


def latency_stats(samples_ms: Sequence[float]) -> dict[str, float]:
    """Mean, p50 and p99 (linear interpolation) of per-pass latencies in milliseconds."""
    if len(samples_ms) < 2:
        raise ValueError("need at least 2 timed passes")
    arr = np.asarray(samples_ms, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("latency samples must be finite and non-negative")
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }
