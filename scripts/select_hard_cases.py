#!/usr/bin/env python
"""Select hard frames from the inference logs and log a checked training manifest to MLflow.

    set -a; . ./.env; set +a
    python scripts/select_hard_cases.py --dt 2026-12-24 --reference-run <run prefix> --current-run <run prefix> \\
        --matches datasets/metadata/kitti_tracking_object_overlap.json --label-source dataset_gt --allow-dataset-gt

Run scripts/collect_sensor_signals.py for the day first: without it only the brightness, the sharpness and the VLM count.

A run prefix is the start of the request ids of one replay. The last output line is JSON with the MLflow run id and the
sha256 of the manifest, the two values that ``train_detection.py --flywheel-run --flywheel-sha256`` needs.

Exit codes: 0 ok, 1 nothing usable or a leakage check failed (the MLflow run says why).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import DriveLeakageError  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.platform.monitoring.log_monitor_service import PREFIX, S3ObjectStore, read_logs  # noqa: E402
from src.platform.storage.minio_client import BUCKETS, get_client  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training import flywheel, sensor_signals  # noqa: E402
from src.platform.training.hard_cases import (  # noqa: E402
    SIGNALS,
    HardCaseConfig,
    reference_of,
    score_logs,
    select_frames,
)

EXPERIMENT = "apcl/track-c/kitti-retraining"
CONFIG = REPO_ROOT / "configs" / "training" / "hard_case.yaml"
PROFILE = "local-gpu"  # the full official split


def window(logs: pd.DataFrame, run_prefix: str) -> pd.DataFrame:
    rows = logs[logs["request_id"].str.startswith(run_prefix)]
    if rows.empty:
        raise ValueError(f"no logs for run {run_prefix!r}")
    return rows


def select(args: argparse.Namespace, logs: pd.DataFrame, kitti_root: Path) -> tuple[str, str]:
    """-> (MLflow run id, sha256 of the manifest)"""
    cfg = HardCaseConfig.load(args.config)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    train, val = (KITTIDetectionAdapter(root=kitti_root, split=s, profile=PROFILE) for s in ("train", "val"))
    tags = {"step": "select", "label_source": args.label_source}
    with start_apcl_run(
        args.experiment, f"select-{args.current_run}", track="C", dataset="kitti_tracking", split="train",
        source="real", tags=tags,
    ) as run:
        log_required_params(
            split_hash=train.compute_split_hash(), seed=args.seed, dataset_id="kitti", profile=PROFILE,
            model_config_hash=hash_config_file(args.config),
        )
        mlflow.log_params({
            "protected_split_hash": val.compute_split_hash(),
            "dt": args.dt,
            "reference_run": args.reference_run,
            "current_run": args.current_run,
        })
        mlflow.log_artifact(str(args.config))
        reference = reference_of(window(logs, args.reference_run))
        current = window(logs, args.current_run)
        scored = score_logs(current, reference, cfg)
        frames = select_frames(scored, cfg)
        mlflow.log_metrics({
            "reference_brightness": reference.brightness,
            "reference_blur_score": reference.blur_score,
            "frames_scored": int(scored["score"].notna().sum()),
            "frames_without_signal": int(scored["score"].isna().sum()),
            "frames_over_threshold": int((scored["score"] >= cfg.score_threshold).sum()),
            "frames_selected": len(frames),
            **{f"frames_with_{name}": int(scored[f"signal_{name}"].notna().sum()) for name in SIGNALS},
        })
        try:
            flywheel.check_replayed_frames(current, resolve_dataset_root("kitti_tracking", args.tracking_root))
            manifest = flywheel.build_manifest(
                frames, flywheel.GuardData.load(kitti_root, args.matches),
                label_source=args.label_source, allow_dataset_gt=args.allow_dataset_gt,
            )
        except (DriveLeakageError, ValueError, OSError) as e:
            mlflow.set_tag("rejected", str(e)[:500])
            raise
        data = flywheel.manifest_bytes(manifest)
        sha256 = hashlib.sha256(data).hexdigest()
        mlflow.log_metrics({
            "frames_already_in_train": manifest["already_in_train"], "frames_in_manifest": len(manifest["frames"]),
        })
        mlflow.log_param("manifest_sha256", sha256)
        mlflow.log_text(data.decode(), flywheel.MANIFEST_ARTIFACT)
        mlflow.log_text(args.matches.read_text(), flywheel.MATCHES_ARTIFACT)  # the training repeats the checks with it
        return run.info.run_id, sha256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dt", required=True, help="day of the logs, YYYY-MM-DD")
    ap.add_argument("--reference-run", required=True, help="request id prefix of the normal window")
    ap.add_argument("--current-run", required=True, help="request id prefix of the window to search")
    ap.add_argument("--matches", required=True, type=Path, help="result of scripts/kitti_drive_overlap.py")
    ap.add_argument("--label-source", required=True, choices=("auto", "dataset_gt"),
                    help="auto: the frames wait for a reviewer (scripts/label_queue.py)")
    ap.add_argument("--allow-dataset-gt", action="store_true", help="demonstration: use the labels of the dataset")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--kitti-root", default=None)
    ap.add_argument("--tracking-root", default=None)
    ap.add_argument("--seed", type=int, default=42, help="logged only; the selection has no random part")
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> tuple[str, str]:
    """Read the logs of the day and select. -> (MLflow run id, sha256 of the manifest)"""
    kitti_root = resolve_dataset_root("kitti", args.kitti_root)
    store = S3ObjectStore(BUCKETS["silver"], get_client("trainer"))
    logs = sensor_signals.attach(read_logs(store, f"{PREFIX}/dt={args.dt}"), sensor_signals.load(store, args.dt))
    return select(args, logs, kitti_root)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_id, sha256 = run(args)
    except (DriveLeakageError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"run_id": run_id, "sha256": sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
