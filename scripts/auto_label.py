#!/usr/bin/env python
"""Label the selected hard frames with a teacher model, without a person.

    set -a; . ./.env; set +a
    python scripts/select_hard_cases.py ... --label-source auto            # frames that wait for labels
    python scripts/auto_label.py --run <run> --sha256 <hash> --teacher-run <run of scripts/train_teacher.py>

Logs a manifest with label_source=teacher and prints its MLflow run id and sha256 as JSON, the two values for
``train_detection.py --flywheel-run --flywheel-sha256``. A teacher whose labels were too weak on its held-out drives is
refused (configs/training/teacher.yaml). Runs on the CPU too: a few hundred frames take minutes.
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

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import DriveLeakageError  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.label_queue import image_path, picture_sizes  # noqa: E402
from scripts.select_hard_cases import EXPERIMENT, PROFILE  # noqa: E402
from scripts.train_teacher import ARTIFACT, SETTINGS  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.perception.detection.teacher import predict  # noqa: E402
from src.platform.labeling.auto_label import to_hide, to_labels, too_weak  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training import flywheel  # noqa: E402


def load_teacher(run_id: str, folder: Path) -> tuple[Path, dict]:
    """-> (weights, report of the training). Refuses a teacher that is unfinished, archived, altered or too weak."""
    run = mlflow.get_run(run_id)
    tags = run.data.tags
    if run.info.status != "FINISHED" or tags.get("archived") == "true" or tags.get("source") != "real":
        raise ValueError(f"teacher run {run_id} is archived, unfinished or not trained on real data")
    weights, report_path = (
        Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=str(folder)))
        for name in ("best.pt", ARTIFACT)
    )
    report = json.loads(report_path.read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["weights_sha256"]:
        raise ValueError(f"teacher run {run_id}: best.pt is not the model that was measured")
    if report["quality"].keys() != set(YOLO_CLASSES):
        raise ValueError(f"teacher run {run_id}: measured for {sorted(report['quality'])}, needed {YOLO_CLASSES}")
    limits = yaml.safe_load(SETTINGS.read_text())
    if reasons := too_weak(report["quality"], limits["min_precision"], limits["min_covered"]):
        raise ValueError(f"teacher run {run_id} is too weak to label: {'; '.join(reasons)}")
    return weights, report


def label_frames(args: argparse.Namespace, folder: Path) -> tuple[str, str]:
    """-> (MLflow run id, sha256 of the manifest)"""
    kitti_root = resolve_dataset_root("kitti", args.kitti_root)
    tracking_root = resolve_dataset_root("kitti_tracking", args.tracking_root)
    queue, matches = flywheel.fetch_manifest(args.run, args.sha256, folder)
    weights, report = load_teacher(args.teacher_run, folder)
    sizes = picture_sizes(queue, tracking_root)
    found = predict(weights, [tracking_root / image_path(ref) for ref in sizes], report["imgsz"])
    boxes, hidden = {}, {}
    for (ref, size), d in zip(sizes.items(), found, strict=True):
        boxes[ref] = to_labels(d, report["thresholds"], size, YOLO_CLASSES)
        hidden[ref] = to_hide(d, report["thresholds"], report["hide_from"], size, YOLO_CLASSES)
    manifest = flywheel.build_reviewed_manifest(
        queue, args.sha256, boxes, sizes, flywheel.GuardData.load(kitti_root, matches),
        teacher={"run": args.teacher_run, **report}, hidden=hidden,
    )
    data = flywheel.manifest_bytes(manifest)
    sha256 = hashlib.sha256(data).hexdigest()
    train, val = (KITTIDetectionAdapter(root=kitti_root, split=s, profile=PROFILE) for s in ("train", "val"))
    with start_apcl_run(
        EXPERIMENT, f"auto-label-{args.run[:8]}", track="C", dataset="kitti_tracking", split="train", source="real",
        tags={"step": "label", "label_source": "teacher", "queue_run": args.run, "teacher_run": args.teacher_run},
    ) as run:
        log_required_params(
            split_hash=train.compute_split_hash(), seed=0, dataset_id="kitti", profile=PROFILE,  # no random part
            model_config_hash=hash_config_file(SETTINGS),
        )
        mlflow.log_params({
            "protected_split_hash": val.compute_split_hash(), "queue_sha256": args.sha256, "manifest_sha256": sha256,
            "teacher_weights_sha256": report["weights_sha256"],
            **{f"threshold_{label}": t for label, t in report["thresholds"].items()},
        })
        labels = [b["label"] for found in boxes.values() for b in found]
        mlflow.log_metrics({
            "frames_labelled": len(boxes), "frames_without_objects": sum(not b for b in boxes.values()),
            "hidden_places": sum(map(len, hidden.values())),
            **{f"boxes_{label}": labels.count(label) for label in YOLO_CLASSES},
        })
        mlflow.log_text(data.decode(), flywheel.MANIFEST_ARTIFACT)
        mlflow.log_text(matches.read_text(), flywheel.MATCHES_ARTIFACT)
    return run.info.run_id, sha256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="MLflow run of the selection")
    ap.add_argument("--sha256", required=True, help="hash of its manifest")
    ap.add_argument("--teacher-run", required=True, help="MLflow run of the teacher")
    ap.add_argument("--kitti-root", default=None)
    ap.add_argument("--tracking-root", default=None)
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> tuple[str, str]:
    """-> (MLflow run id, sha256 of the manifest)"""
    mlflow.set_tracking_uri(resolve_tracking_uri())
    with tempfile.TemporaryDirectory() as tmp:
        return label_frames(args, Path(tmp))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_id, sha256 = run(args)
    except (DriveLeakageError, MlflowException, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"run_id": run_id, "sha256": sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
