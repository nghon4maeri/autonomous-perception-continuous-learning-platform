#!/usr/bin/env python
"""Train the teacher: a larger detector that labels the selected hard frames without a person.

    python scripts/train_teacher.py --model yolo11m --weights-dir <directory> --work-dir <directory>

It trains on the official KITTI object train split without the drives in configs/training/teacher.yaml. Those choose its best
epoch and its score thresholds, and show how good its labels are on drives it has never seen. The official val split is
not read. The run gets the artifacts ``best.pt`` and ``teacher.json`` for scripts/auto_label.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Collection
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import load_object_drive_map  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from datasets.adapters.schema import Annotation  # noqa: E402
from scripts.train_detection import labels_sha256, resolve_weights  # noqa: E402
from src.perception.detection.data_adapter import KITTI_TO_YOLO, YOLO_CLASSES, KITTIYOLOAdapter  # noqa: E402
from src.perception.detection.teacher import predict  # noqa: E402
from src.perception.detection.trainer import YOLOTrainer  # noqa: E402
from src.platform.labeling.auto_label import Truth, covered, match, pick_thresholds, quality  # noqa: E402
from src.platform.tracking.mlflow_helpers import hash_config_file, resolve_tracking_uri  # noqa: E402

EXPERIMENT = "apcl/track-a/kitti-teacher"
PROFILE = "local-gpu"  # the full official split
CONFIG = REPO_ROOT / "configs" / "detection" / "teacher_kitti.yaml"
SETTINGS = REPO_ROOT / "configs" / "training" / "teacher.yaml"
ARTIFACT = "teacher.json"
PROTOCOL = "ultralytics-val mAP@0.5 and mAP@0.5:0.95 on held-out drives of the KITTI object train split — not the official val split"


def split_by_drive(
    train_ids: Collection[str], val_ids: Collection[str], drive_of: dict[str, str], holdout: Collection[str]
) -> tuple[list[str], list[str]]:
    """Frames of the official train split -> (frames to train on, frames of the held-out drives)."""
    held = sorted(i for i in train_ids if drive_of[i] in holdout)
    if missing := sorted(set(holdout) - {drive_of[i] for i in held}):
        raise ValueError(f"held-out drives without a frame in the train split: {missing}")
    train = sorted(set(train_ids) - set(held))
    if shared := {drive_of[i] for i in train_ids} & {drive_of[i] for i in val_ids}:
        raise ValueError(f"drives in both official splits: {sorted(shared)[:3]}")
    return train, held


def truth_of(annotations: Collection[Annotation]) -> Truth:
    def boxes(items: list[Annotation]) -> np.ndarray:
        rows = [(a.bbox_2d.x_min, a.bbox_2d.y_min, a.bbox_2d.x_max, a.bbox_2d.y_max) for a in items]
        return np.array(rows, dtype=float).reshape(-1, 4)

    ours = [a for a in annotations if KITTI_TO_YOLO[a.class_name] is not None]
    unlabelled = [a for a in annotations if a.class_name == "DontCare"]
    return Truth(np.array([KITTI_TO_YOLO[a.class_name] for a in ours], dtype=int), boxes(ours), boxes(unlabelled))


def measure(weights: Path, adapter: KITTIDetectionAdapter, held: list[str], imgsz: int, settings: dict) -> dict:
    """What the teacher may label and hide, and how good that is on the held-out drives."""
    pictures = [adapter.root / "training" / "image_2" / f"{i}.png" for i in held]
    frames = [next(iter(adapter.iter_frames(i))) for i in held]
    truths = [truth_of(f.annotations) for f in frames]
    sizes = [(f.cameras["cam2"].width, f.cameras["cam2"].height) for f in frames]
    found = list(predict(weights, pictures, imgsz))
    matched = match(zip(found, truths, strict=True), YOLO_CLASSES)
    thresholds = {c: round(min(t + settings["keep_margin"], 0.95), 2) for c, t in pick_thresholds(matched).items()}
    share, area = covered(zip(found, truths, sizes, strict=True), thresholds, settings["hide_from"], YOLO_CLASSES)
    measured = {c: q | {"covered": share[c]} for c, q in quality(matched, thresholds).items()}
    return {"thresholds": thresholds, "hide_from": settings["hide_from"], "quality": measured, "hidden_area": area}


def log_report(run_id: str, report: dict) -> None:
    client = MlflowClient()  # by run id: does not depend on which experiment is active after the training
    client.log_dict(run_id, report, ARTIFACT)
    client.log_metric(run_id, "hidden_area", report["hidden_area"])
    for label, q in report["quality"].items():
        for name in ("precision", "recall", "covered"):
            client.log_metric(run_id, f"label_{name}_{label}", q[name])


def held_out(root: Path, settings: dict) -> tuple[KITTIDetectionAdapter, list[str], list[str]]:
    """-> (official train split, its frames to train on, its frames of the held-out drives)"""
    adapter, val = (KITTIDetectionAdapter(root=root, split=s, profile=PROFILE) for s in ("train", "val"))
    mapping = root / "devkit" / "mapping"
    drives = load_object_drive_map(mapping / "train_mapping.txt", mapping / "train_rand.txt")
    return adapter, *split_by_drive(adapter.list_sequences(), val.list_sequences(), drives, settings["holdout_drives"])


def train(args: argparse.Namespace) -> tuple[str, dict]:
    settings = yaml.safe_load(SETTINGS.read_text())
    root = resolve_dataset_root("kitti", args.kitti_root)
    adapter, ids, held = held_out(root, settings)
    print(f"{len(ids)} frames to train on, {len(held)} frames of {len(settings['holdout_drives'])} held-out drives")

    out = args.work_dir.expanduser().resolve() / args.model
    if (out / "yolo").exists():
        raise ValueError(f"{out / 'yolo'} exists; use an empty --work-dir")
    dataset = KITTIYOLOAdapter(root, out / "yolo", profile=PROFILE)
    dataset.write_frames(adapter, ids, "train")
    dataset.write_frames(adapter, held, "val")
    held_hash = hashlib.sha256("\n".join(held).encode()).hexdigest()
    result = YOLOTrainer(model_name=args.model, profile=PROFILE).train(
        dataset_yaml=dataset.write_dataset_yaml(), experiment_name=EXPERIMENT, run_name=f"teacher-{args.model}-seed{args.seed}",
        split_hash=adapter.compute_split_hash(), val_split_hash=held_hash, config_path=CONFIG, seed=args.seed,
        extra_params={"epochs": args.epochs} if args.epochs else None, project_dir=out / "runs",
        weights=resolve_weights(args.model, args.weights_dir), tags={"step": "teacher"}, eval_protocol=PROTOCOL,
        data_params={
            "teacher_config_hash": hash_config_file(SETTINGS), "teacher_train_frames": str(len(ids)),
            "train_labels_sha256": labels_sha256(out / "yolo", "train"), "val_labels_sha256": labels_sha256(out / "yolo", "val"),
        },
    )
    imgsz = yaml.safe_load(CONFIG.read_text())["imgsz"]
    report = {
        "model": args.model, "imgsz": imgsz, "holdout_drives": settings["holdout_drives"], "holdout_frames": len(held),
        "weights_sha256": hashlib.sha256(result.best_weights.read_bytes()).hexdigest(),
        **measure(result.best_weights, adapter, held, imgsz, settings),
    }
    log_report(result.run_id, report)
    return result.run_id, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="e.g. yolo11m; <model>.pt must be in --weights-dir")
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--work-dir", required=True, type=Path, help="dataset index and checkpoints, outside the repo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None, help="default: the config file")
    ap.add_argument("--kitti-root", default=None)
    args = ap.parse_args(argv)
    cuda = torch.cuda.is_available()
    print(f"torch.cuda.is_available() = {cuda}")
    if not cuda:
        print("error: training a teacher needs a GPU", file=sys.stderr)
        return 2
    os.environ["MLFLOW_TRACKING_URI"] = resolve_tracking_uri()
    run_id, report = train(args)
    print(json.dumps({"run_id": run_id, **report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
