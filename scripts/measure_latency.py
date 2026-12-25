#!/usr/bin/env python
"""Measure the time per frame of earlier training runs on the GPU, each as a separate MLflow run.

    set -a; . ./.env; set +a
    python scripts/measure_latency.py --run <training run id> [...]

A training measures its own weights at the end (scripts/train_detection.py). Use this for older runs, or to repeat a
measurement that something else on the machine has disturbed. The promotion gate takes the newest measurement of a model.
What is timed: src/perception/detection/latency.py.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.eval_detection import PROFILE, check_source  # noqa: E402
from scripts.train_detection import UsageError, split_hashes, val_images  # noqa: E402
from src.perception.detection.latency import log_latency  # noqa: E402
from src.perception.detection.trainer import _git_commit, describe_hardware  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)

EXPERIMENT = "apcl/track-a/kitti-latency"


def measure(run_id: str, kitti_root: Path, experiment: str = EXPERIMENT) -> tuple[str, dict[str, float]]:
    """-> (id of the measurement run, statistics)"""
    mlflow.set_tracking_uri(resolve_tracking_uri())
    source = mlflow.get_run(run_id)
    params = source.data.params
    _, val_hash, _ = split_hashes(kitti_root, PROFILE)
    check_source(source, val_hash)
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="best.pt", dst_path=tmp))
        with start_apcl_run(
            experiment, f"frame-{params['model']}-seed{params['seed']}", track="A", dataset="kitti", split="val",
            source="real", tags={"evaluated_run": run_id},
        ) as run:
            log_required_params(
                split_hash=val_hash, seed=int(params["seed"]), dataset_id="kitti", profile=PROFILE,
                model_config_hash=params["model_config_hash"], hardware=describe_hardware(True),
            )
            mlflow.log_params({
                "model": params["model"], "git_commit": _git_commit(),
                "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            })
            return run.info.run_id, log_latency(weights, val_images(kitti_root), int(params["train_imgsz"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", nargs="+", required=True, help="training run ids (artifact best.pt)")
    ap.add_argument("--kitti-root", default=None)
    args = ap.parse_args(argv)
    cuda = torch.cuda.is_available()
    print(f"torch.cuda.is_available() = {cuda}")
    if not cuda:
        print("error: the latency budget is defined for the GPU; check nvidia-smi", file=sys.stderr)
        return 2
    try:
        for source in args.run:
            run_id, s = measure(source, resolve_dataset_root("kitti", args.kitti_root))
            print(f"{source}: latency_run={run_id} mean={s['mean_ms']:.2f} p50={s['p50_ms']:.2f} "
                  f"p99={s['p99_ms']:.2f} max={s['max_ms']:.2f} ms", flush=True)
    except (UsageError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
