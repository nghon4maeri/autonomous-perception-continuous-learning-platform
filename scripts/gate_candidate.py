#!/usr/bin/env python
"""Decide whether retrained detectors may replace the baseline, and log the decision to MLflow.

    set -a; . ./.env; set +a
    python scripts/gate_candidate.py --baseline <run seed 42> <run seed 43> --candidate <run seed 42> <run seed 43>

The runs are training runs of scripts/train_detection.py. The rules are in src/platform/training/gate.py. "rejected" is
a normal result (exit code 0). "eligible" changes nothing by itself: promoting a model is a decision of the owner.

The latency comes from the end of the training or from scripts/measure_latency.py, the result of the CARLA scenarios from
scripts/run_scenarios.py. What is missing counts as not passed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
from mlflow.entities import Run  # noqa: E402

from datasets.adapters.kitti.drives import load_object_drive_map  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.common.latency import PROTOCOL as LATENCY_PROTOCOL  # noqa: E402
from src.common.val_stats import ARTIFACT, ValStats  # noqa: E402
from src.platform.simulation.judge import RECORDING, RIG, RULES, SCENARIOS  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training import gate  # noqa: E402

EXPERIMENT = "apcl/track-c/kitti-retraining"
EVAL_EXPERIMENT = "apcl/track-a/kitti-detection-eval"
LATENCY_EXPERIMENT = "apcl/track-a/kitti-latency"
CARLA_EXPERIMENT = "apcl/track-a/carla-scenarios"
# Budget of one frame, encoded image to boxes, on this GPU (owner, 2026-12-25). YOLO11n needs 11 ms on the laptop and 14 ms
# in the training pod, so a model that is only a little slower still passes.
P99_BUDGET_MS = 20.0
LATENCY_GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"


def _has_stats(run_id: str) -> bool:
    return any(a.path == ARTIFACT for a in mlflow.artifacts.list_artifacts(run_id=run_id))


def _is_evaluation_of(evaluation: Run, training: Run) -> bool:
    """Finished, not archived, and made with the split and the settings of the training run."""
    e, t = evaluation.data.params, training.data.params
    try:
        same_settings = all(float(e[f"val_{k}"]) == float(t[f"train_{k}"]) for k in ("conf", "iou", "max_det", "imgsz"))
    except KeyError:
        return False
    return (
        evaluation.info.status == "FINISHED"
        and evaluation.data.tags.get("archived") != "true"
        and e.get("split_hash") == t.get("val_split_hash")
        and e.get("eval_protocol") == t.get("eval_protocol")
        and same_settings
        and _has_stats(evaluation.info.run_id)
    )


def load_scored(run_id: str) -> gate.Scored:
    """A training run with its per-image results. Runs from before these were logged use their latest evaluation run."""
    training = mlflow.get_run(run_id)
    tags = training.data.tags
    if training.info.status != "FINISHED" or tags.get("source") != "real" or tags.get("archived") == "true":
        raise ValueError(f"run {run_id} cannot be judged: status {training.info.status}, source {tags.get('source')}, "
                         f"archived {tags.get('archived', 'false')}")
    source = training
    if not _has_stats(run_id):
        found = mlflow.search_runs(
            experiment_names=[EVAL_EXPERIMENT], filter_string=f"tags.evaluated_run = '{run_id}'",
            order_by=["attributes.start_time DESC"], output_format="list",
        )
        usable = [r for r in found if _is_evaluation_of(r, training)]
        if not usable:
            raise ValueError(f"run {run_id} has no {ARTIFACT}; run scripts/eval_detection.py --run {run_id}")
        source = usable[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(run_id=source.info.run_id, artifact_path=ARTIFACT, dst_path=tmp)
        stats = ValStats.load(Path(path))
    params = dict(training.data.params)
    if source is not training:  # the labels it was scored on
        params["val_labels_sha256"] = source.data.params["val_labels_sha256"]
    return gate.Scored(
        run_id, params, source.data.metrics["mAP50"], stats, label_source=tags.get("label_source"),
        scored_by=None if source is training else source.info.run_id,
    )


def latency_of(run_id: str) -> tuple[str, float] | None:
    """(run that measured it, p99 in ms) of the newest measurement of a training run on the reference GPU."""
    training = mlflow.get_run(run_id)
    later = mlflow.search_runs(
        experiment_names=[LATENCY_EXPERIMENT], filter_string=f"tags.evaluated_run = '{run_id}'",
        order_by=["attributes.start_time DESC"], output_format="list",
    )
    for run in (*later, training):
        params, metrics = run.data.params, run.data.metrics
        if (
            run.info.status == "FINISHED"
            and run.data.tags.get("archived") != "true"
            and run.data.tags.get("source") == "real"
            and (run is training or params.get("split_hash") == training.data.params.get("val_split_hash"))
            and params.get("latency_imgsz") == training.data.params.get("train_imgsz")
            and params.get("latency_protocol") == LATENCY_PROTOCOL
            and params.get("latency_gpu") == LATENCY_GPU
            and "latency_p99_ms" in metrics
        ):
            return run.info.run_id, metrics["latency_p99_ms"]
    return None


def scenarios_of(run_id: str) -> tuple[str, bool, str] | None:
    """(run that judged it, whether every scenario passed, hash of the recordings) of the newest result under the present
    rules and with the present vehicle."""
    rig = hash_config_file(REPO_ROOT / RIG)
    found = mlflow.search_runs(
        experiment_names=[CARLA_EXPERIMENT], filter_string=f"tags.evaluated_run = '{run_id}'",
        order_by=["attributes.start_time DESC"], output_format="list",
    )
    for run in found:
        params, metrics = run.data.params, run.data.metrics
        if (
            run.info.status == "FINISHED"
            and run.data.tags.get("archived") != "true"
            and run.data.tags.get("source") == "carla"
            and params.get("rules") == RULES
            and params.get("scenarios") == ",".join(SCENARIOS)
            and params.get("profile") == RECORDING
            and params.get("model_config_hash") == rig
            and "split_hash" in params
            and "scenarios_failed" in metrics
        ):
            return run.info.run_id, metrics["scenarios_failed"] == 0, params["split_hash"]
    return None


def pair_by_seed(baselines: list[gate.Scored], candidates: list[gate.Scored]) -> list[tuple[gate.Scored, gate.Scored]]:
    def by_seed(models: list[gate.Scored]) -> dict[str, gate.Scored]:
        out = {m.params["seed"]: m for m in models}
        if len(out) != len(models):
            raise ValueError("two runs of one side have the same seed")
        return out

    b, c = by_seed(baselines), by_seed(candidates)
    if b.keys() != c.keys():
        raise ValueError(f"baseline seeds {sorted(b)} and candidate seeds {sorted(c)} differ")
    return [(b[s], c[s]) for s in sorted(b)]


def decide(baseline: list[str], candidate: list[str], kitti_root: Path, experiment: str = EXPERIMENT) -> dict:
    mlflow.set_tracking_uri(resolve_tracking_uri())
    pairs = pair_by_seed([load_scored(r) for r in baseline], [load_scored(r) for r in candidate])
    mapping = kitti_root / "devkit" / "mapping"
    drives = load_object_drive_map(mapping / "train_mapping.txt", mapping / "train_rand.txt")
    interval = gate.gain_interval(pairs, drives) if gate.same_images(pairs) else None
    latency = {c.params["seed"]: latency_of(c.run_id) for _, c in pairs}
    p99_ms = {seed: found[1] if found else None for seed, found in latency.items()}
    scenarios = {c.params["seed"]: scenarios_of(c.run_id) for _, c in pairs}
    if None in scenarios.values():
        carla = "not_run"
    elif len({recordings for _, _, recordings in scenarios.values()}) > 1:
        carla = "not_run on the same recordings for every seed"
    else:
        carla = "passed" if all(passed for _, passed, _ in scenarios.values()) else "failed"
    reasons = gate.quality_failures(pairs, interval) + gate.release_failures(p99_ms, P99_BUDGET_MS, carla)
    result = {
        "decision": "rejected" if reasons else "eligible",
        "reasons": reasons,
        "pairs": [
            {"seed": b.params["seed"], "baseline_run": b.run_id, "baseline_map50": b.map50,
             "candidate_run": c.run_id, "candidate_map50": c.map50, "gain_pp": (c.map50 - b.map50) * 100,
             "baseline_scored_by": b.scored_by or b.run_id, "candidate_scored_by": c.scored_by or c.run_id}
            for b, c in pairs
        ],
        "latency": {
            "budget_p99_ms": P99_BUDGET_MS, "protocol": LATENCY_PROTOCOL, "gpu": LATENCY_GPU,
            "seeds": {s: {"run": found[0], "p99_ms": found[1]} if found else None for s, found in latency.items()},
        },
        "carla": {
            "result": carla, "rules": RULES,
            "seeds": {s: {"run": found[0], "passed": found[1], "recordings": found[2]} if found else None for s, found in scenarios.items()},
        },
        "persons": (persons := gate.persons(pairs)),
        "interval_pp": dataclasses.asdict(interval) if interval else None,
        "split": "KITTI object val (3DOP)",
        "protocol": pairs[0][1].params.get("eval_protocol"),
    }
    params = pairs[0][1].params
    with start_apcl_run(
        experiment, f"gate-{params['model']}", track="C", dataset="kitti", split="val", source="real",
        tags={"step": "gate", "decision": result["decision"]},
    ) as run:
        log_required_params(
            split_hash=params["val_split_hash"], seed=int(params["seed"]), dataset_id="kitti",
            profile=params["profile"], model_config_hash=params["model_config_hash"],
        )
        mlflow.log_params({"latency_budget_ms": P99_BUDGET_MS, "seeds": ",".join(p["seed"] for p in result["pairs"])})
        mlflow.log_metrics({
            **{f"gain_pp_seed{p['seed']}": p["gain_pp"] for p in result["pairs"]},
            **({"gain_pp_ci_low": interval.low, "gain_pp_ci_high": interval.high} if interval else {}),
            **{f"latency_p99_ms_seed{s}": p99 for s, p99 in p99_ms.items() if p99 is not None},
            **({f"persons_{k}_seed{s}": v for s, c in persons["seeds"].items() for k, v in c.items()} if persons else {}),
            "reasons": len(reasons),
        })
        mlflow.log_dict(result, "gate.json")
        return {"run_id": run.info.run_id, **result}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", nargs="+", required=True, help="training runs without flywheel data, one per seed")
    ap.add_argument("--candidate", nargs="+", required=True, help="training runs with flywheel data, one per seed")
    ap.add_argument("--kitti-root", default=None)
    ap.add_argument("--experiment", default=EXPERIMENT)
    args = ap.parse_args(argv)
    try:
        result = decide(args.baseline, args.candidate, resolve_dataset_root("kitti", args.kitti_root), args.experiment)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
