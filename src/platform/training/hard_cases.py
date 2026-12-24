"""Find hard frames in the inference logs, without ground truth.

Each frame gets a score in [0, 1]: the weighted mean of the signals that have data. A missing signal (no VLM, no stored
confidences) is left out of the mean; it never counts as "easy". Frames above the threshold are kept only when several
follow each other, then thinned, because neighbouring video frames are almost the same image.

Production has no labels, so nothing here may take a label as input (a test checks the signatures).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import pandas as pd

SIGNALS = ("confidence", "fragmentation", "camera_lidar", "anomaly", "vlm")


@dataclass(frozen=True)
class HardCaseConfig:
    weights: Mapping[str, float]
    decision_threshold: float
    band_width: float
    brightness_factor: float
    sharpness_factor: float
    score_threshold: float
    min_consecutive: int
    stride: int

    def __post_init__(self) -> None:
        if set(self.weights) != set(SIGNALS):
            raise ValueError(f"weights must name exactly {SIGNALS}, got {sorted(self.weights)}")
        if any(w < 0 for w in self.weights.values()) or not any(self.weights.values()):
            raise ValueError("weights must be >= 0 and not all 0")
        if self.brightness_factor <= 1 or self.sharpness_factor <= 1:
            raise ValueError("anomaly factors must be > 1")
        if self.band_width <= 0 or not 0 < self.score_threshold <= 1:
            raise ValueError("band_width must be > 0 and score_threshold in (0, 1]")
        if self.min_consecutive < 1 or self.stride < 1:
            raise ValueError("min_consecutive and stride must be >= 1")

    @classmethod
    def load(cls, path: str | Path) -> HardCaseConfig:
        raw = yaml.safe_load(Path(path).read_text())
        return cls(weights=raw["weights"], **raw["confidence"], **raw["anomaly"], **raw["selection"])


@dataclass(frozen=True)
class Reference:
    """Median image statistics of a normal window of the same camera."""

    brightness: float
    blur_score: float

    def __post_init__(self) -> None:
        if not (self.brightness > 0 and self.blur_score > 0):  # also false for NaN
            raise ValueError(f"reference statistics must be > 0: {self}")


@dataclass(frozen=True)
class HardFrame:
    sequence_id: str
    frame_id: str
    score: float
    request_id: str


def _known(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def confidence_signal(confidences: Sequence[float] | None, cfg: HardCaseConfig) -> float | None:
    """1 when a detection sits on the decision threshold, 0 when all are further away than the band."""
    if confidences is None:
        return None
    return max((max(0.0, 1 - abs(c - cfg.decision_threshold) / cfg.band_width) for c in confidences), default=0.0)


def anomaly_signal(
    brightness: float | None, blur_score: float | None, ref: Reference, cfg: HardCaseConfig
) -> float | None:
    """How far the image is from the reference, on a log scale. Sharper than the reference is not a problem."""
    parts = []
    if _known(brightness):
        ratio = max(brightness, 1e-6) / ref.brightness
        parts.append(abs(math.log(ratio)) / math.log(cfg.brightness_factor))
    if _known(blur_score):  # variance of the Laplacian: low means blurred
        ratio = max(blur_score, 1e-6) / ref.blur_score
        parts.append(max(0.0, -math.log(ratio)) / math.log(cfg.sharpness_factor))
    return min(1.0, max(parts)) if parts else None


def vlm_signal(hazard: Any, ood: Any) -> float | None:
    flags = [bool(v) for v in (hazard, ood) if _known(v)]
    return float(any(flags)) if flags else None


def compute_unlabeled_hard_case_score(signals: Mapping[str, float | None], cfg: HardCaseConfig) -> float | None:
    """Weighted mean of the available signals; None when no weighted signal has data."""
    unknown = set(signals) - set(SIGNALS)
    if unknown:
        raise ValueError(f"unknown signals: {sorted(unknown)}")
    available = {k: v for k, v in signals.items() if v is not None and cfg.weights[k] > 0}
    if not available:
        return None
    total = sum(cfg.weights[k] for k in available)
    return sum(cfg.weights[k] * v for k, v in available.items()) / total


def usable(logs: pd.DataFrame) -> pd.DataFrame:
    """Successful requests, without the repeated passes of a looped replay (same pictures again)."""
    ok = logs["status"] == "ok"
    return logs[ok & (logs["loop_index"] == 0)] if "loop_index" in logs else logs[ok]


def reference_of(logs: pd.DataFrame) -> Reference:
    ok = usable(logs)
    return Reference(brightness=float(ok["brightness"].median()), blur_score=float(ok["blur_score"].median()))


def score_logs(logs: pd.DataFrame, ref: Reference, cfg: HardCaseConfig) -> pd.DataFrame:
    """The successful requests with a ``score`` column (NaN: nothing to judge the frame by) and one column per signal."""
    out = usable(logs).copy()
    confidences = out["confidences"] if "confidences" in out else [None] * len(out)
    signals = [
        {
            "confidence": confidence_signal(conf, cfg),
            "fragmentation": None,
            "camera_lidar": None,
            "anomaly": anomaly_signal(brightness, blur, ref, cfg),
            "vlm": vlm_signal(hazard, ood),
        }
        for conf, brightness, blur, hazard, ood in zip(
            confidences, out["brightness"], out["blur_score"], out["vlm_hazard"], out["vlm_ood"], strict=True
        )
    ]
    for name in SIGNALS:
        out[f"signal_{name}"] = [math.nan if s[name] is None else s[name] for s in signals]
    scores = [compute_unlabeled_hard_case_score(s, cfg) for s in signals]
    out["score"] = [math.nan if s is None else s for s in scores]
    return out


def select_frames(scored: pd.DataFrame, cfg: HardCaseConfig) -> list[HardFrame]:
    """Frames of long enough hard episodes, thinned by ``stride``; one entry per (sequence, frame).

    An episode is a series of consecutive frame ids of one sequence in one replay run. A frame that is hard in several
    runs is kept once, with its highest score.
    """
    best: dict[tuple[str, str], HardFrame] = {}
    hard = scored[scored["score"] >= cfg.score_threshold]
    hard = hard.assign(_run=hard["request_id"].str.split("/").str[0], _n=hard["frame_id"].astype(int))
    hard = hard.sort_values("score").drop_duplicates(["_run", "sequence_id", "_n"], keep="last")
    for _, rows in hard.sort_values("_n").groupby(["_run", "sequence_id"], sort=True):
        episode = (rows["_n"].diff() != 1).cumsum()
        for _, frames in rows.groupby(episode):
            if len(frames) < cfg.min_consecutive:
                continue
            # Thin on the frame number, not the position, so that two runs of a sequence pick the same frames.
            kept = frames[frames["_n"] % cfg.stride == 0]
            for r in (kept if len(kept) else frames.iloc[:1]).itertuples():
                key = (str(r.sequence_id), str(r.frame_id))
                if key not in best or r.score > best[key].score:
                    best[key] = HardFrame(*key, score=float(r.score), request_id=str(r.request_id))
    return [best[k] for k in sorted(best)]
