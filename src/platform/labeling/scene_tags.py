"""Tags for a picture from a vision language model (weather, time of day, kind of place), and the test it has to pass first.

The rule is in experiments/vlm-scene-tagging/spec.yaml: the model must be better than the same model that sees only a black picture.
Classes are those of BDD100K. ``scripts/eval_scene_tags.py`` runs it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from datasets.adapters.bdd100k.keyframes import recording_of

UNKNOWN = "unknown"
ANSWERS = {
    "weather": ("clear", "partly cloudy", "overcast", "rainy", "snowy", "foggy"),
    "timeofday": ("daytime", "dawn/dusk", "night"),
    "scene": ("city street", "highway", "residential", "parking lot", "tunnel", "gas stations"),
}
SCORED = {"weather": ANSWERS["weather"][:5], "timeofday": ANSWERS["timeofday"], "scene": ANSWERS["scene"][:3]}  # 100 recordings or more
SCHEMA = {
    "type": "object",
    "properties": {field: {"enum": [*names, UNKNOWN]} for field, names in ANSWERS.items()},
    "required": list(ANSWERS),
    "additionalProperties": False,
}
PROMPT = (
    "This picture is from the front camera of a car. Answer with one JSON object and nothing else, with these three keys:\n"
    + "\n".join(f'"{field}": one of {json.dumps(options["enum"])}' for field, options in SCHEMA["properties"].items())
    + f'\nweather is the sky and what falls from it, scene is the kind of place. Answer "{UNKNOWN}" if the picture does not show it.'
)
MIN_PICTURES, MIN_GAIN, MAX_MEMORY_GB, RESAMPLES = 500, 20.0, 7.5, 1000

Tags = Mapping[str, str]


def parse(answer: str) -> dict[str, str] | None:
    """The tags if ``answer`` is exactly one JSON object of SCHEMA, else None."""
    try:
        tags = json.loads(answer, object_pairs_hook=_once)
    except ValueError:
        return None
    if not isinstance(tags, dict) or set(tags) != set(ANSWERS):
        return None
    return tags if all(tags[f] in SCHEMA["properties"][f]["enum"] for f in ANSWERS) else None


def _once(pairs: list[tuple[str, object]]) -> dict:
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("a key stands twice")
    return dict(pairs)


def choose(labels: Mapping[str, Tags], count: int, seed: int = 0) -> list[str]:
    """``count`` pictures, one per recording, with the classes of every attribute as equal as possible. Name of the picture -> its labels."""
    usable = [n for n in sorted(labels) if all(labels[n][f] in SCORED[f] for f in SCORED)]
    order = [usable[i] for i in np.random.default_rng(seed).permutation(len(usable))]
    left = list({recording_of(n): n for n in reversed(order)}.values())[::-1]
    if len(left) < count:
        raise ValueError(f"only {len(left)} recordings with usable labels, {count} needed")
    taken: Counter[tuple[str, str]] = Counter()
    chosen = []
    for _ in range(count):  # the first picture whose classes were taken least, measured in shares of an equal split
        best = min(left, key=lambda n: sum(taken[f, labels[n][f]] * len(SCORED[f]) for f in SCORED))
        left.remove(best)
        chosen.append(best)
        taken.update((f, labels[best][f]) for f in SCORED)
    return sorted(chosen)


def pictures_hash(names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


def balanced_accuracy(truth: np.ndarray, right: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Mean over the classes in ``truth`` of the share that is right. ``weights``: how often each picture counts."""
    w = np.ones(len(truth)) if weights is None else weights
    return float(np.mean([np.average(right[at], weights=w[at]) for c in np.unique(truth) if w[at := truth == c].sum()]))


def evaluate(labels: Mapping[str, Tags], answers: Mapping[str, str], blind: Mapping[str, str], seed: int = 0) -> dict:
    """``answers`` and ``blind``: name of the picture -> what the model wrote, with the picture and with a black one."""
    names = sorted(labels)
    if set(answers) != set(names) or set(blind) != set(names):
        raise ValueError("the pictures of the labels, the answers and the blind answers are not the same")
    seen, unseen = ([parse(a[n]) or {} for n in names] for a in (answers, blind))
    recordings, index = np.unique([recording_of(n) for n in names], return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = [np.bincount(rng.integers(len(recordings), size=len(recordings)), minlength=len(recordings))[index] for _ in range(RESAMPLES)]
    out: dict = {"pictures": len(names), "recordings": len(recordings), "valid_json": sum(map(bool, seen)) / len(names),
                 "valid_json_blind": sum(map(bool, unseen)) / len(names), "attributes": {}}  # fmt: skip
    resampled = []
    for field, classes in SCORED.items():
        truth = np.array([labels[n][field] for n in names])
        if odd := set(truth) - set(classes):
            raise ValueError(f"{field}: {sorted(odd)} are not scored")
        with_picture, without = (np.array([t.get(field) == c for t, c in zip(tags, truth, strict=True)], float) for tags in (seen, unseen))
        chance = 1 / len(classes)

        def gain(w=None, a=with_picture, b=without, t=truth, least=chance) -> float:
            return (balanced_accuracy(t, a, w) - max(balanced_accuracy(t, b, w), least)) * 100

        resampled.append([gain(w) for w in weights])
        confusion = Counter((c, t.get(field, "invalid")) for c, t in zip(truth, seen, strict=True))
        out["attributes"][field] = {
            "balanced_accuracy": balanced_accuracy(truth, with_picture),
            "blind": balanced_accuracy(truth, without),
            "chance": chance,
            "gain_points": gain(),
            "gain_ci95": np.percentile(resampled[-1], [2.5, 97.5]).tolist(),
            "unknown": sum(t.get(field) == UNKNOWN for t in seen) / len(names),
            "confusion": {c: {a: n for (true, a), n in sorted(confusion.items()) if true == c} for c in classes},
        }
    fields = out["attributes"].values()
    out["balanced_accuracy"] = float(np.mean([f["balanced_accuracy"] for f in fields]))
    out["gain_points"] = float(np.mean([f["gain_points"] for f in fields]))
    out["gain_ci95"] = np.percentile(np.mean(resampled, axis=0), [2.5, 97.5]).tolist()
    return out


def failures(report: Mapping, memory_gb: float) -> list[str]:
    """The conditions of the rule that do not hold."""
    out = []
    if report["pictures"] < MIN_PICTURES:
        out.append(f"{report['pictures']} pictures, needed {MIN_PICTURES}")
    if not report["gain_points"] >= MIN_GAIN:
        out.append(f"mean balanced accuracy {report['gain_points']:+.1f} points against blind, needed {MIN_GAIN:+.0f}")
    if min(report["valid_json"], report["valid_json_blind"]) < 1:
        out.append(f"valid JSON: {report['valid_json']:.1%} of the answers, {report['valid_json_blind']:.1%} of the blind ones")
    if not memory_gb <= MAX_MEMORY_GB:
        out.append(f"{memory_gb:.2f} GB in use on the GPU, allowed {MAX_MEMORY_GB}")
    return out


def usable_tags(report: Mapping) -> list[str]:
    """The attributes that are good enough by themselves."""
    return [f for f, r in report["attributes"].items() if r["gain_points"] >= MIN_GAIN]
