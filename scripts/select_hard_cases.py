#!/usr/bin/env python
"""Select hard frames from the inference logs and log a checked training manifest to MLflow.

    set -a; . ./.env; set +a
    python scripts/select_hard_cases.py --dt 2026-12-24 --reference-run <run prefix> --current-run <run prefix> \\
        --matches datasets/metadata/kitti_tracking_object_overlap.json --label-source dataset_gt --allow-dataset-gt

Run scripts/collect_sensor_signals.py for the day first: without it only the brightness, the sharpness and the VLM count.

With --scene-tags the frames are rare scenes instead (night, rain) and a random group of the same size, by the tags of
scripts/tag_drive.py and configs/training/rare_scenes.yaml. Such frames always wait for a reviewer, and need no reference run.

A run prefix is the start of the request ids of one replay; ``stream-`` is everything that the camera stream answered. A scheduled
run uses ``--dt yesterday``, and ``--reference-dt`` for a reference that was logged on another day. The last output line is JSON with the MLflow run id and the
sha256 of the manifest, the two values that ``train_detection.py --flywheel-run --flywheel-sha256`` needs.

Exit codes: 0 ok, 1 nothing usable or a leakage check failed (the MLflow run says why).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import DriveLeakageError  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.platform.labeling import drive_tags  # noqa: E402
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
    HardFrame,
    Reference,
    reference_of,
    score_logs,
    select_frames,
    usable,
)

EXPERIMENT = "apcl/track-c/kitti-retraining"
CONFIG = REPO_ROOT / "configs" / "training" / "hard_case.yaml"
RARE_SCENES = REPO_ROOT / "configs" / "training" / "rare_scenes.yaml"
PROFILE = "local-gpu"  # the full official split


def window(logs: pd.DataFrame, run_prefix: str, day: str) -> pd.DataFrame:
    rows = logs[logs["request_id"].astype(str).str.startswith(run_prefix)]
    if rows.empty:
        raise flywheel.NothingNew(f"no logs for run {run_prefix!r} on {day}")
    return rows


def day_of(text: str) -> str:
    """``today`` and ``yesterday`` are days in UTC, like the folders of the logs."""
    days_ago = {"today": 0, "yesterday": 1}.get(text)
    return (date.fromisoformat(text) if days_ago is None else datetime.now(UTC).date() - timedelta(days=days_ago)).isoformat()


def hard_frames(args: argparse.Namespace, cfg: HardCaseConfig, current: pd.DataFrame, reference: Reference) -> list[HardFrame]:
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
    if not frames:
        raise flywheel.NothingNew(f"none of {len(current)} pictures of {args.dt} belongs to a hard episode")
    return frames


def rare_frames(args: argparse.Namespace, cfg: drive_tags.RareConfig, current: pd.DataFrame, tags: pd.DataFrame | None) -> list[HardFrame]:
    if tags is None:
        raise ValueError(f"no scene tags of {args.dt}: run scripts/tag_drive.py first")
    rows = usable(current).merge(tags[["object_uri", *drive_tags.FIELDS]], on="object_uri")
    rows = rows.drop_duplicates(["sequence_id", "frame_id"], keep="last")  # a drive that was replayed has the same pictures
    if rows.empty:
        raise ValueError(f"none of the {len(current)} pictures of {args.dt} has scene tags: run scripts/tag_drive.py for these drives first")
    frames = drive_tags.nominate(rows, cfg, args.seed)
    mlflow.log_metrics({"frames_with_tags": len(rows), "frames_selected": len(frames)})
    if not frames:
        raise flywheel.NothingNew(f"none of {len(rows)} pictures with scene tags of {args.dt} shows a rare scene")
    return frames


def select(args: argparse.Namespace, logs: pd.DataFrame, reference_logs: pd.DataFrame, kitti_root: Path,
           tags_of_day: pd.DataFrame | None = None) -> tuple[str, str]:
    """-> (MLflow run id, sha256 of the manifest). Why a selection was refused stands in the tag ``rejected`` of its run."""
    cfg = (drive_tags.RareConfig if args.scene_tags else HardCaseConfig).load(args.config)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    train, val = (KITTIDetectionAdapter(root=kitti_root, split=s, profile=PROFILE) for s in ("train", "val"))
    tags = {"step": "select", "label_source": args.label_source, "by": "scene_tags" if args.scene_tags else "hard_cases"} | ({"pipeline": args.pipeline} if args.pipeline else {})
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
            "current_run": args.current_run,
        } | ({} if args.scene_tags else {"reference_dt": args.reference_dt or args.dt, "reference_run": args.reference_run}))
        mlflow.log_artifact(str(args.config))
        try:
            try:
                reference = None if args.scene_tags else reference_of(window(reference_logs, args.reference_run, args.reference_dt or args.dt))
            except flywheel.NothingNew as e:
                raise ValueError(f"no reference: {e}") from None  # a fault of the settings, on every day
            guard = flywheel.GuardData.load(kitti_root, args.matches)
            everything = window(logs, args.current_run, args.dt)
            current = flywheel.of_training_drives(everything, guard) if args.skip_other_drives else everything
            mlflow.log_metric("rows_of_other_drives", len(everything) - len(current))
            if current.empty:
                raise flywheel.NothingNew(f"none of {len(everything)} pictures of {args.dt} comes from a training drive")
            if usable(current).empty:
                raise ValueError(f"no successful request among the {len(current)} pictures of {args.dt}")
            frames = rare_frames(args, cfg, current, tags_of_day) if args.scene_tags else hard_frames(args, cfg, current, reference)
            flywheel.check_replayed_frames(current, resolve_dataset_root("kitti_tracking", args.tracking_root))
            manifest = flywheel.build_manifest(
                frames, guard,
                label_source=args.label_source, allow_dataset_gt=args.allow_dataset_gt,
            )
        except (DriveLeakageError, ValueError, OSError) as e:
            mlflow.set_tags({"rejected": str(e)[:500]} | ({"nothing_new": "true"} if isinstance(e, flywheel.NothingNew) else {}))
            raise
        data = flywheel.manifest_bytes(manifest)
        sha256 = hashlib.sha256(data).hexdigest()
        mlflow.log_metrics({
            "frames_already_in_train": manifest["already_in_train"], "frames_in_manifest": len(manifest["frames"]),
        })
        if args.scene_tags:  # counted here: the pictures that the training already has are gone from both groups
            drawn = sum(drive_tags.RANDOM in f["signals"] for f in manifest["frames"])
            mlflow.log_metrics({"frames_random": drawn, "frames_rare": len(manifest["frames"]) - drawn})
        mlflow.log_param("manifest_sha256", sha256)
        mlflow.log_text(data.decode(), flywheel.MANIFEST_ARTIFACT)
        mlflow.log_text(args.matches.read_text(), flywheel.MATCHES_ARTIFACT)  # the training repeats the checks with it
        return run.info.run_id, sha256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dt", required=True, type=day_of, help="day of the logs (UTC): YYYY-MM-DD, today or yesterday")
    ap.add_argument("--reference-dt", type=day_of, help="day of the normal window (default: --dt)")
    ap.add_argument("--reference-run", help="request id prefix of the normal window")
    ap.add_argument("--current-run", required=True, help="request id prefix of the window to search")
    ap.add_argument("--matches", required=True, type=Path, help="result of scripts/kitti_drive_overlap.py")
    ap.add_argument("--label-source", required=True, choices=("auto", "dataset_gt"),
                    help="auto: the frames wait for a reviewer (scripts/label_queue.py)")
    ap.add_argument("--allow-dataset-gt", action="store_true", help="demonstration: use the labels of the dataset")
    ap.add_argument("--scene-tags", action="store_true", help="rare scenes and a random group instead of hard frames")
    ap.add_argument("--config", type=Path, default=None, help="default: hard_case.yaml, with --scene-tags rare_scenes.yaml")
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--kitti-root", default=None)
    ap.add_argument("--tracking-root", default=None)
    ap.add_argument("--seed", type=int, default=42, help="of the random group of --scene-tags; otherwise only logged")
    ap.add_argument("--skip-other-drives", action="store_true",
                    help="leave out val drives and unknown ones, as a camera stream has them; without it they are an error")
    ap.add_argument("--pipeline", help="name of the pipeline run; an MLflow tag")
    args = ap.parse_args(argv)
    if args.scene_tags:
        if args.label_source != "auto":
            ap.error("frames chosen by --scene-tags wait for a reviewer: --label-source auto")
        if args.reference_run or args.reference_dt:
            ap.error("--scene-tags has no reference")
    elif not args.reference_run:
        ap.error("--reference-run is missing")
    args.config = args.config or (RARE_SCENES if args.scene_tags else CONFIG)
    return args


def run(args: argparse.Namespace) -> tuple[str, str]:
    """Read the logs of the day and select. -> (MLflow run id, sha256 of the manifest)"""
    kitti_root = resolve_dataset_root("kitti", args.kitti_root)
    store = S3ObjectStore(BUCKETS["silver"], get_client("trainer"))
    logs = read_logs(store, f"{PREFIX}/dt={args.dt}")
    if args.scene_tags:
        return select(args, logs, logs, kitti_root, drive_tags.load(store, args.dt))
    logs = sensor_signals.attach(logs, sensor_signals.load(store, args.dt))
    other_day = args.reference_dt and args.reference_dt != args.dt
    return select(args, logs, read_logs(store, f"{PREFIX}/dt={args.reference_dt}") if other_day else logs, kitti_root)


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
