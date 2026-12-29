"""Promotion gate of a retrained detector: which reasons speak against it.

A candidate is compared with the baseline seed by seed, on the same val labels. Every seed must gain at least
``MIN_MAP50_GAIN_PP`` and the lower end of the 95% interval of the mean gain must be above zero. The interval comes from
resampling whole drives: frames of a drive look alike, so resampling frames would make it too narrow.

Everything that is missing counts against the candidate. An empty list of reasons means "eligible"; the promotion itself
is a decision of the owner (``create_promotion_run``) and is not made here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from src.common.val_stats import ValStats
from src.platform.tracking.mlflow_helpers import MIN_MAP50_GAIN_PP

MIN_SEEDS = 2
PERSON, MIN_CONFIDENCE = 1, 0.25  # class index of Pedestrian; the confidence that the simulated scenarios ask for
# Labels that did not exist before: drawn by a person, or by a teacher that passed its quality check. The gain itself is
# always measured on the official val labels, which people have made.
TRUSTED_LABELS = frozenset({"human", "teacher"})
SAME_PARAMS = (  # a difference here would be mistaken for an effect of the new data
    "model", "weights_sha256", "dataset_id", "split_hash", "val_split_hash", "val_labels_sha256", "model_config_hash", "eval_protocol",
    "train_epochs", "train_batch", "train_imgsz", "train_conf", "train_iou", "train_max_det", "train_workers",
)


@dataclass(frozen=True)
class Scored:
    """A trained model: params of its training run (plus ``val_labels_sha256``), logged mAP50 and per-image results."""

    run_id: str
    params: Mapping[str, str]
    map50: float
    stats: ValStats
    label_source: str | None = None  # of the flywheel frames
    scored_by: str | None = None  # evaluation run, when the training run has no per-image results


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    drives: int


def base_train_labels(params: Mapping[str, str]) -> str | None:
    """Hash of the official train labels. A training without flywheel frames has no others."""
    if params.get("flywheel_manifest_sha256"):
        return params.get("base_train_labels_sha256")
    return params.get("train_labels_sha256")


def comparability(baseline: Scored, candidate: Scored) -> list[str]:
    pair = f"seed {candidate.params.get('seed')}"
    out = []
    for name in ("seed", *SAME_PARAMS):
        a, b = baseline.params.get(name), candidate.params.get(name)
        if a is None or a != b:
            out.append(f"{pair}: {name} differs or is missing (baseline {a}, candidate {b})")
    a, b = base_train_labels(baseline.params), base_train_labels(candidate.params)
    if a is None or a != b:
        out.append(f"{pair}: official train labels differ or are unknown (baseline {a}, candidate {b})")
    if baseline.params.get("flywheel_manifest_sha256"):
        out.append(f"{pair}: the baseline was trained with flywheel data")
    if not candidate.params.get("flywheel_manifest_sha256"):
        out.append(f"{pair}: the candidate was trained without flywheel data")
    for name, m in (("baseline", baseline), ("candidate", candidate)):
        if abs(m.stats.map50() - m.map50) > 1e-4:
            out.append(f"{pair}: per-image results of the {name} give mAP50 {m.stats.map50():.4f}, logged {m.map50:.4f}")
    if not np.array_equal(baseline.stats.images, candidate.stats.images):
        out.append(f"{pair}: the models were validated on different images")
    return out


def _across_pairs(pairs: Sequence[tuple[Scored, Scored]]) -> list[str]:
    """The seeds must be repetitions of one experiment."""
    out = []
    first_b, first_c = pairs[0]
    for b, c in pairs[1:]:
        pair = f"seed {c.params.get('seed')} and seed {first_c.params.get('seed')}"
        differ = [n for n in SAME_PARAMS if b.params.get(n) != first_b.params.get(n)]
        if base_train_labels(b.params) != base_train_labels(first_b.params):
            differ.append("official train labels")
        if c.params.get("flywheel_manifest_sha256") != first_c.params.get("flywheel_manifest_sha256"):
            differ.append("flywheel_manifest_sha256")
        out += [f"{pair}: {name} differs" for name in differ]
    return out


def same_images(pairs: Sequence[tuple[Scored, Scored]]) -> bool:
    images = pairs[0][0].stats.images
    return all(np.array_equal(m.stats.images, images) for pair in pairs for m in pair)


def gain_interval(
    pairs: Sequence[tuple[Scored, Scored]], drive_of: Mapping[str, str], *, samples: int = 1000, seed: int = 0
) -> Interval:
    """95% interval, in percentage points, of the mAP50 gain averaged over the seeds.

    Too narrow with the 45 drives of KITTI val: in a simulation it contained the true gain in 82 to 92% of the splits, and its lower
    end lay above the true gain in up to 12% (experiments/gate-interval-coverage). Three other ways did not reach 93% either.
    """
    if not same_images(pairs):
        raise ValueError("the models were validated on different images")
    images = pairs[0][0].stats.images
    drives, image_drive = np.unique([drive_of[i] for i in images], return_inverse=True)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(samples):
        # The same drives for every model of a sample: the seeds are no independent evidence about the drives.
        weights = np.bincount(rng.integers(len(drives), size=len(drives)), minlength=len(drives))[image_drive]
        gains.append(np.mean([c.stats.map50(weights) - b.stats.map50(weights) for b, c in pairs]))
    low, high = np.percentile(gains, [2.5, 97.5]) * 100
    return Interval(float(low), float(high), len(drives))


def quality_failures(pairs: Sequence[tuple[Scored, Scored]], interval: Interval | None) -> list[str]:
    out = [reason for b, c in pairs for reason in comparability(b, c)]
    out += _across_pairs(pairs) if pairs else []
    if sources := sorted({str(c.label_source) for _, c in pairs} - TRUSTED_LABELS):
        out.append(f"label_source {', '.join(sources)}: only labels of a person or a checked teacher count")
    if len({c.params.get("seed") for _, c in pairs}) < MIN_SEEDS:
        out.append(f"needs {MIN_SEEDS} seeds, got {len(pairs)} pair(s)")
    for b, c in pairs:
        gain = round((c.map50 - b.map50) * 100, 9)
        if not gain >= MIN_MAP50_GAIN_PP:
            out.append(f"seed {c.params.get('seed')}: mAP50 gain {gain:+.2f} pp, needs +{MIN_MAP50_GAIN_PP} pp")
    if interval is None:
        out.append("no confidence interval of the gain")
    elif interval.drives < 2:
        out.append("the interval needs at least 2 drives")
    elif not interval.low > 0:
        out.append(f"95% interval of the gain [{interval.low:+.2f}, {interval.high:+.2f}] pp includes no gain")
    return out


def changed(before: ValStats, after: ValStats) -> dict[str, int]:
    """Persons that only one of two models finds. The results say how many were found in an image, not which ones, so both
    numbers are the least it can be: one person lost and another gained in the same image do not show."""
    a, b = before.found(PERSON, MIN_CONFIDENCE), after.found(PERSON, MIN_CONFIDENCE)
    return {"found_before": int(a.sum()), "found_after": int(b.sum()),
            "lost_at_least": int((a - b).clip(0).sum()), "gained_at_least": int((b - a).clip(0).sum())}


def persons(pairs: Sequence[tuple[Scored, Scored]]) -> dict | None:
    """What a mean score hides: persons that the baseline found and the candidate misses. A report, not a reason to refuse:
    two trainings that differ in nothing but the seed lose persons too. ``same_training`` is that share, for comparison,
    if the baselines are such trainings."""
    if not same_images(pairs):
        return None
    baselines = [b for b, _ in pairs]
    again = [c["lost_at_least"] / c["found_before"] for a, b in permutations(baselines, 2)
             if (c := changed(a.stats, b.stats))["found_before"]] if not _across_pairs(pairs) else []
    return {"seeds": {c.params["seed"]: changed(b.stats, c.stats) for b, c in pairs},
            "same_training": {"lost_share_mean": float(np.mean(again)), "lost_share_max": float(max(again))} if again else None,
            "min_confidence": MIN_CONFIDENCE}


def release_failures(p99_ms: Mapping[str, float | None], budget_ms: float, carla: str) -> list[str]:
    """``p99_ms``: per seed, None when not measured. ``carla``: ``passed``, or why not."""
    out = [] if p99_ms else ["latency not measured"]
    for seed, p99 in p99_ms.items():
        if p99 is None:
            out.append(f"seed {seed}: latency not measured")
        elif not 0 < p99 <= budget_ms:
            out.append(f"seed {seed}: p99 latency {p99:.2f} ms is not within the budget of {budget_ms} ms")
    if carla != "passed":
        out.append(f"CARLA scenario: {carla}")
    return out
