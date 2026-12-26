"""Is a strategy better than a random choice? The rule of configs/training/frame_selection.yaml, applied to finished trainings.

Every strategy is compared with ``random`` seed by seed, on the same val pictures. The interval comes from drawing whole
recordings: pictures of one recording look alike, so drawing single pictures would make it too narrow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.common.val_stats import ValStats

SAMPLES = 1000


def recording_weights(recordings: Sequence[str], samples: int = SAMPLES, seed: int = 0) -> np.ndarray:
    """(samples, pictures): how often each picture counts when as many recordings are drawn as there are, with replacement."""
    names, of_picture = np.unique(np.asarray(recordings), return_inverse=True)
    rng = np.random.default_rng(seed)
    drawn = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=samples)
    return drawn[:, of_picture].astype(np.int16)


def resampled(stats: ValStats, weights: np.ndarray) -> np.ndarray:
    """mAP50 of one model for every row of ``weights``."""
    return np.array([stats.map50(w) for w in weights])


@dataclass(frozen=True)
class Verdict:
    strategy: str
    gains_pp: dict[int, float]  # seed -> mAP50 minus that of random, in percentage points
    mean_pp: float
    low_pp: float
    high_pp: float
    against: tuple[str, ...]  # why it does not count as better

    @property
    def better(self) -> bool:
        return not self.against


def judge(
    strategy: str, scores: Mapping[int, float], random: Mapping[int, float], resamples: Mapping[int, np.ndarray],
    random_resamples: Mapping[int, np.ndarray], *, min_gain_pp: float, interval: float,
) -> Verdict:
    """All arguments by seed. The resamples of all models must come from the same weights."""
    if not scores.keys() == random.keys() == resamples.keys() == random_resamples.keys() or not scores:
        raise ValueError(f"{strategy}: the seeds of the strategy and of random differ")
    gains = {seed: 100 * (scores[seed] - random[seed]) for seed in sorted(scores)}
    means = 100 * np.mean([resamples[s] - random_resamples[s] for s in gains], axis=0)
    tail = 50 * (1 - interval)
    low, high = (float(v) for v in np.percentile(means, [tail, 100 - tail]))
    mean = float(np.mean(list(gains.values())))
    against = []
    if not round(mean, 9) >= min_gain_pp:
        against.append(f"the mean gain is {mean:+.2f} points, {min_gain_pp:+.2f} are needed")
    if worse := [s for s, g in gains.items() if not g > 0]:
        against.append(f"no gain with seed {', '.join(map(str, worse))}")
    if not low > 0:
        against.append(f"the {100 * interval:g} % interval [{low:+.2f}, {high:+.2f}] includes no gain")
    return Verdict(strategy, gains, mean, low, high, tuple(against))
