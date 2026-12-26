#!/usr/bin/env python
"""Read the finished trainings of scripts/frame_selection.py and decide by the rule in configs/training/frame_selection.yaml.

    set -a; . ./.env; set +a
    python scripts/compare_selection.py --labels <keyframes.json.gz>

Needs exactly one finished training for every strategy and seed, all made with the same picks, labels and settings. Logs one
run with the decision, the gain of every seed, every class, night and day, and KITTI. "Not better" is a normal result.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from mlflow.entities import Run  # noqa: E402

from datasets.adapters.bdd100k import keyframes as kf  # noqa: E402
from src.common.val_stats import ValStats  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training.selection_report import (  # noqa: E402
    judge,
    recording_weights,
    resampled,
)

EXPERIMENT = "apcl/track-a/bdd100k-selection"
SETTINGS = REPO_ROOT / "configs" / "training" / "frame_selection.yaml"
RANDOM = "random"
CLASSES = ("Car", "Pedestrian", "Cyclist")  # the order of the detector
SAME = (  # a difference here would be mistaken for an effect of the choice
    "model", "weights_sha256", "model_config_hash", "split_hash", "val_split_hash", "picks_sha256", "bdd100k_labels_sha256",
    "bdd100k_eval_protocol", "train_epochs", "train_imgsz", "train_batch",
)
WORKERS = 6


def find_runs(settings: Mapping) -> dict[tuple[str, int], Run]:
    """(strategy, seed) -> its training. Raises if one is missing, double, or made under other conditions."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT], filter_string="tags.step = 'train' and attributes.status = 'FINISHED'", output_format="list"
    )
    found: dict[tuple[str, int], Run] = {}
    for run in runs:
        if run.data.tags.get("archived") == "true" or run.data.tags.get("source") != "real":
            continue
        key = run.data.params["strategy"], int(run.data.params["seed"])
        if key in found:
            raise ValueError(f"two trainings of {key}: {found[key].info.run_id} and {run.info.run_id}; archive one")
        found[key] = run
    wanted = {(s, seed) for s in settings["strategies"] for seed in settings["seeds"]}
    if found.keys() != wanted:
        raise ValueError(f"missing trainings: {sorted(wanted - found.keys())}, unexpected: {sorted(found.keys() - wanted)}")
    for name in SAME:
        if len(values := {run.data.params.get(name) for run in found.values()}) != 1 or None in values:
            raise ValueError(f"the trainings differ in {name}: {sorted(map(str, values))}")
    config = hash_config_file(SETTINGS)
    if other := {run.data.params["selection_config_hash"] for run in found.values()} - {config}:
        raise ValueError(f"the trainings were made with other rules than {SETTINGS.name} has now: {sorted(other)}")
    if any(int(run.data.params["train_epochs"]) != settings["training"]["epochs"] for run in found.values()):
        raise ValueError("the trainings did not run for the number of epochs of the settings")
    return found


def load_stats(run: Run, dataset: str, folder: Path) -> ValStats:
    path = mlflow.artifacts.download_artifacts(
        run_id=run.info.run_id, artifact_path=f"val_stats_{dataset}.npz", dst_path=str(folder / run.info.run_id)
    )
    stats = ValStats.load(Path(path))
    logged = run.data.metrics[f"last_{dataset}_mAP50"]
    if abs(stats.map50() - logged) > 1e-3:
        raise ValueError(f"run {run.info.run_id}: mAP50 {logged:.4f} was logged, its results per picture give {stats.map50():.4f}")
    return stats


def mean_over_seeds(per_model: Mapping[tuple[str, int], dict[str, float]], strategy: str) -> dict[str, float]:
    rows = [v for (s, _), v in per_model.items() if s == strategy]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def describe(stats: ValStats, frames: Mapping[str, kf.Keyframe]) -> dict[str, float]:
    """In percent: every class, and the mean over the classes for night, day and wet weather."""
    parts = {
        "night": [frames[n].timeofday == "night" for n in stats.images], "day": [frames[n].timeofday == "daytime" for n in stats.images],
        "rain_or_snow": [frames[n].weather in ("rainy", "snowy") for n in stats.images],
    }
    return {"mAP50": 100 * stats.map50(), **{CLASSES[c]: 100 * v for c, v in stats.ap50().items()},
            **{name: 100 * stats.map50(np.array(mask, dtype=float)) for name, mask in parts.items()}}


def compare(labels: Path) -> dict:
    settings = yaml.safe_load(SETTINGS.read_text())
    runs = find_runs(settings)
    if hashlib.sha256(labels.read_bytes()).hexdigest() != next(iter(runs.values())).data.params["bdd100k_labels_sha256"]:
        raise ValueError(f"{labels.name} is not the label file of the trainings")
    frames = kf.load(labels)["val"]
    with tempfile.TemporaryDirectory() as tmp:
        stats = {key: load_stats(run, "bdd100k", Path(tmp)) for key, run in runs.items()}
        kitti = {key: 100 * load_stats(run, "kitti", Path(tmp)).map50() for key, run in runs.items()}
    images = next(iter(stats.values())).images
    if set(images) != frames.keys() or any(not np.array_equal(s.images, images) for s in stats.values()):
        raise ValueError("the models were not all scored on the whole val split of BDD100K")
    recordings = [kf.recording_of(n) for n in images]
    weights = recording_weights(recordings)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        samples = dict(zip(stats, pool.map(resampled, stats.values(), [weights] * len(stats)), strict=True))

    def by_seed(values: Mapping, strategy: str) -> dict:
        return {seed: v for (s, seed), v in values.items() if s == strategy}

    scores = {key: s.map50() for key, s in stats.items()}
    verdicts = [
        judge(s, by_seed(scores, s), by_seed(scores, RANDOM), by_seed(samples, s), by_seed(samples, RANDOM),
              min_gain_pp=settings["min_gain_pp"], interval=settings["interval"])
        for s in settings["strategies"] if s != RANDOM
    ]  # fmt: skip
    details = {key: describe(s, frames) | {"KITTI": kitti[key]} for key, s in stats.items()}
    result = {
        "verdicts": [dataclasses.asdict(v) | {"better": v.better} for v in verdicts],
        "mean_percent": {s: mean_over_seeds(details, s) for s in settings["strategies"]},
        "models": {f"{s}-{seed}": {"run": runs[s, seed].info.run_id, **details[s, seed]} for s, seed in sorted(details)},
        "pictures": len(images), "recordings": len(set(recordings)), "interval": settings["interval"],
        "protocol": next(iter(runs.values())).data.params["bdd100k_eval_protocol"],
    }
    some = next(iter(runs.values())).data.params
    with start_apcl_run(
        EXPERIMENT, "compare", track="A", dataset="bdd100k", split="val", source="real", tags={"step": "compare"}
    ) as active:
        log_required_params(split_hash=some["split_hash"], seed=settings["seeds"][0], dataset_id="bdd100k", profile=some["profile"],
                            model_config_hash=hash_config_file(SETTINGS))
        mlflow.log_params({"picks_sha256": some["picks_sha256"], "seeds": ",".join(map(str, settings["seeds"]))})
        for v in verdicts:
            mlflow.log_metrics({f"{v.strategy}_gain_pp": v.mean_pp, f"{v.strategy}_low_pp": v.low_pp, f"{v.strategy}_high_pp": v.high_pp,
                                f"{v.strategy}_better": float(v.better), **{f"{v.strategy}_gain_pp_seed{s}": g for s, g in v.gains_pp.items()}})
        mlflow.log_dict(result, "comparison.json")
        return {"run_id": active.info.run_id, **result}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True, type=Path, help="keyframes.json.gz of scripts/frame_selection.py pack")
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    try:
        result = compare(args.labels)
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"run {result['run_id']}, {result['pictures']} pictures, {result['recordings']} recordings")
    for name, values in result["mean_percent"].items():
        print(f"{name:18s} " + "  ".join(f"{k} {v:.2f}" for k, v in values.items()))
    for v in result["verdicts"]:
        gains = ", ".join(f"seed {s} {g:+.2f}" for s, g in v["gains_pp"].items())
        print(f"{v['strategy']}: {'BETTER than random' if v['better'] else 'not shown to be better'}; mean {v['mean_pp']:+.2f} points ({gains}), "
              f"interval [{v['low_pp']:+.2f}, {v['high_pp']:+.2f}]" + "".join(f"\n  - {r}" for r in v["against"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
