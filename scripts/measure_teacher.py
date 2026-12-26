#!/usr/bin/env python
"""Measure a trained teacher again, for example after configs/training/teacher.yaml has changed. Nothing is trained.

    set -a; . ./.env; set +a
    python scripts/measure_teacher.py --run <run of scripts/train_teacher.py>

Logs a new run with the same weights and the new report, and prints its id: the value for ``auto_label.py --teacher-run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import yaml  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts import train_teacher as tt  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)


def remeasure(run_id: str, kitti_root: Path) -> tuple[str, dict]:
    """-> (id of the new run, report)"""
    settings = yaml.safe_load(tt.SETTINGS.read_text())
    source = mlflow.get_run(run_id)
    tags, params = source.data.tags, source.data.params
    if source.info.status != "FINISHED" or tags.get("archived") == "true" or tags.get("source") != "real":
        raise ValueError(f"teacher run {run_id} is archived, unfinished or not trained on real data")
    adapter, _, held = tt.held_out(kitti_root, settings)
    with tempfile.TemporaryDirectory() as tmp:
        weights, old = (
            Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=tmp))
            for name in ("best.pt", tt.ARTIFACT)
        )
        report = json.loads(old.read_text())
        if hashlib.sha256(weights.read_bytes()).hexdigest() != report["weights_sha256"]:
            raise ValueError(f"teacher run {run_id}: best.pt is not the model that was measured")
        if report["holdout_drives"] != settings["holdout_drives"]:
            raise ValueError(f"teacher run {run_id} was trained with other held-out drives: it may have seen the new ones")
        report |= tt.measure(weights, adapter, held, report["imgsz"], settings)
        with start_apcl_run(
            tt.EXPERIMENT, f"measure-{report['model']}", track="A", dataset="kitti", split="train", source="real",
            tags={"step": "teacher", "evaluated_run": run_id},
        ) as run:
            log_required_params(
                split_hash=adapter.compute_split_hash(), seed=int(params["seed"]), dataset_id="kitti", profile=tt.PROFILE,
                model_config_hash=params["model_config_hash"],
            )
            mlflow.log_params({"teacher_config_hash": hash_config_file(tt.SETTINGS), "weights_sha256": report["weights_sha256"]})
            mlflow.log_artifact(str(weights))
            tt.log_report(run.info.run_id, report)
    return run.info.run_id, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="MLflow run of the teacher")
    ap.add_argument("--kitti-root", default=None)
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    try:
        run_id, report = remeasure(args.run, resolve_dataset_root("kitti", args.kitti_root))
    except (MlflowException, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"run_id": run_id, **report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
