"""Scene tags for the pictures of a finished drive (scripts/tag_drive.py): which pictures are asked about, where the tags are kept,
one line about them for an alert, and rare scenes for the label queue.

The tags are hints of a vision language model, never labels: on BDD100K it was right in 83% of the times of day, 56% of the places and
51% of the weather (experiments/vlm-scene-tagging), and it was not measured on other cameras. ``unknown`` is an answer and stays one.
"""

from __future__ import annotations

import io
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from src.platform.labeling.scene_tags import ANSWERS, UNKNOWN
from src.platform.training.hard_cases import HardFrame, usable

if TYPE_CHECKING:
    import pandas as pd

    from src.platform.monitoring.log_monitor_service import ObjectStore

PREFIX = "scene-tags"
FIELDS = tuple(ANSWERS)
COLUMNS = ("object_uri", "sequence_id", "frame_id", "timestamp", *FIELDS, "model", "revision", "prompt_hash")
PAUSE_S = 300.0  # the same sequence after a longer pause is another drive
RANDOM = "random"  # the reason of a frame of the control group; the others have scene_<tag>


def _drives(rows: pd.DataFrame) -> Any:
    """Number of the drive of each row: a sequence, cut where nothing came for ``PAUSE_S``. ``rows`` in the order of sequence and time.

    The folder of a picture does not help, it is a random one for each picture."""
    new = rows["sequence_id"].ne(rows["sequence_id"].shift()) | rows["timestamp"].diff().gt(PAUSE_S)
    return new.cumsum()


def to_ask(logs: pd.DataFrame, every: int) -> pd.DataFrame:
    """One of every ``every`` stored pictures of each drive, in the order of the drive. Weather and place do not change from picture to picture."""
    if every < 1:
        raise ValueError("every must be at least 1")
    rows = usable(logs)
    rows = rows[rows["object_uri"].notna()].sort_values(["sequence_id", "timestamp", "frame_id"]).drop_duplicates("object_uri")
    return rows[rows.groupby(_drives(rows)).cumcount() % every == 0][["object_uri", "sequence_id", "frame_id", "timestamp"]]


def key_of(day: str) -> str:
    return f"{PREFIX}/dt={day}/tags.parquet"


def load(store: ObjectStore, day: str) -> pd.DataFrame | None:
    """The tags of a day, None if nobody has asked for them."""
    import pandas as pd

    return pd.read_parquet(io.BytesIO(store.get(key_of(day)))) if key_of(day) in store.list(f"{PREFIX}/dt={day}/") else None


def save(store: ObjectStore, day: str, tags: pd.DataFrame) -> str:
    """Adds to the tags of the day. A picture that was asked about again keeps the newer answer."""
    import pandas as pd

    old = load(store, day)
    both = tags if old is None else pd.concat([old, tags])
    buffer = io.BytesIO()
    both[list(COLUMNS)].drop_duplicates("object_uri", keep="last").to_parquet(buffer, index=False)
    store.put(key_of(day), buffer.getvalue())
    return key_of(day)


def summary(tags: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {f: dict(Counter(tags[f]).most_common()) for f in FIELDS}


def line(tags: pd.DataFrame) -> str:
    """The commonest answers with their share, for people. ``unknown`` is shown like any other answer."""
    parts = []
    for field, found in summary(tags).items():
        shown = [f"{name} {n / len(tags):.0%}" for name, n in found.items() if n / len(tags) >= 0.2][:2]
        parts.append(f"{field}: {', '.join(shown) or 'mixed'}")
    return f"{'; '.join(parts)} (a hint of {', '.join(sorted(set(tags['model'])))} from {len(tags)} pictures)"


@dataclass(frozen=True)
class RareConfig:
    rare: Mapping[str, tuple[str, ...]]  # attribute -> the answers that the training pictures lack
    min_consecutive: int  # asked pictures of a drive in a row with the same rare answer
    frames: int
    random_share: float

    def __post_init__(self) -> None:
        wrong = [f"{f}: {a}" for f, answers in self.rare.items() for a in answers if a not in ANSWERS.get(f, ())]
        if wrong or not any(self.rare.values()):
            raise ValueError(f"rare needs answers of the model, and {UNKNOWN} is none of them: {wrong or 'it is empty'}")
        if self.min_consecutive < 1 or self.frames < 2 or not 0 < self.random_share < 1:
            raise ValueError("min_consecutive must be >= 1, frames >= 2 and random_share between 0 and 1")
        if not 0 < self.random_frames < self.frames:
            raise ValueError("both groups need at least one frame")

    @property
    def random_frames(self) -> int:
        return math.ceil(self.frames * self.random_share)

    @classmethod
    def load(cls, path: str | Path) -> RareConfig:
        raw = yaml.safe_load(Path(path).read_text())
        return cls(**raw | {"rare": {f: tuple(a) for f, a in raw["rare"].items()}})


def _rare(tags: pd.DataFrame, cfg: RareConfig) -> dict[Any, list[str]]:
    """Index of ``tags`` -> its rare answers, only those that ``min_consecutive`` asked pictures in a row share: one odd answer is often a wrong one."""
    found: dict[Any, list[str]] = {}
    tags = tags.sort_values(["sequence_id", "timestamp", "frame_id"])
    for _, drive in tags.groupby(_drives(tags)):
        for field, answers in cfg.rare.items():
            runs = drive[field].ne(drive[field].shift()).cumsum()
            for _, run in drive.groupby(runs):
                if len(run) >= cfg.min_consecutive and run[field].iloc[0] in answers:
                    for at in run.index:
                        found.setdefault(at, []).append(run[field].iloc[0])
    return found


def nominate(tags: pd.DataFrame, cfg: RareConfig, seed: int) -> list[HardFrame]:
    """Frames for the label queue: a random group from all pictures that have tags, drawn first, and then rare scenes from the rest.

    Both come from the same pictures, so what a training learns from one group can be compared with the other. The random group does not
    grow when there are few rare scenes; then the second group is smaller. The rare answers take turns, so that a long night does not push out the rain. No rare scene:
    no frames at all. ``tags``: one row per (sequence, frame), ``request_id`` included."""
    if tags.duplicated(["sequence_id", "frame_id"]).any():
        raise ValueError("a frame has tags twice")
    tags = tags.sort_values(["sequence_id", "frame_id"]).reset_index(drop=True)
    rare = _rare(tags, cfg)
    if not rare:
        return []
    order = np.random.default_rng(seed).permutation(len(tags)).tolist()
    drawn = min(cfg.random_frames, math.ceil(len(tags) * cfg.random_share))  # a short drive must not end up in this group as a whole
    chosen = {i: {RANDOM: 1.0} for i in order[:drawn]}
    left = [i for i in order if i in rare and i not in chosen]
    taken: Counter[str] = Counter()
    for _ in range(min(len(left), cfg.frames - cfg.random_frames)):
        best = min(left, key=lambda i: min(taken[a] for a in rare[i]))
        left.remove(best)
        taken.update(rare[best])
        chosen[best] = {f"scene_{a}": 1.0 for a in rare[best]}
    return [HardFrame(str(r.sequence_id), str(r.frame_id), float(RANDOM not in chosen[i]), str(r.request_id), chosen[i])
            for i, r in zip(sorted(chosen), tags.loc[sorted(chosen)].itertuples(), strict=True)]
