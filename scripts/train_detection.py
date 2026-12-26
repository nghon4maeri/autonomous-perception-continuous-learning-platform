#!/usr/bin/env python
"""Driver for task 1.2 REAL detection training (YOLOv8n / YOLO11n on KITTI, 3DOP split).

Wraps KITTIYOLOAdapter (dataset build), KITTIDetectionAdapter (split hashes) and
YOLOTrainer (training + MLflow). Models are trained sequentially, never in parallel.
Runs go to experiment ``apcl/track-a/kitti-detection`` with source=real.

Usage:
    MLFLOW_TRACKING_URI=... python scripts/train_detection.py \
        --weights-dir ~/datasets/weights [--models yolov8n yolo11n] [--dry-run]

Exit codes: 0 ok, 1 failure, 2 usage/config error, 3 CUDA required but unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import DriveLeakageError  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from datasets.adapters.schema import Annotation, BoundingBox2D  # noqa: E402
from src.perception.detection.data_adapter import (  # noqa: E402
    TRACKING_PREFIX,
    YOLO_CLASSES,
    KITTIYOLOAdapter,
    ReviewedLabels,
    add_tracking_frames,
)
from src.perception.detection.trainer import YOLOTrainer  # noqa: E402
from src.platform.tracking.mlflow_helpers import require_experiment_prefix  # noqa: E402
from src.platform.training.flywheel import (  # noqa: E402
    MANIFEST_ARTIFACT,
    MATCHES_ARTIFACT,
    OWN_BOXES,
    TRAINABLE,
    GuardData,
    fetch_manifest,
    load_manifest,
    verify_manifest,
)

EXPERIMENT = "apcl/track-a/kitti-detection"
DEFAULT_MODELS = ("yolov8n", "yolo11n")
RESERVED_TAGS = {"track", "dataset", "split", "source", "promotion", "label_source"}
MANIFEST_NAME = "apcl_manifest.json"
MANIFEST_VERSION = 2  # 1: labels normalised with a fixed 1242x375, wrong for images of another size
EXIT_USAGE = 2
EXIT_NO_CUDA = 3

log = logging.getLogger("train_detection")


class UsageError(Exception):
    pass


def default_yolo_out() -> Path:
    base = os.environ.get("APCL_DATA_ROOT")
    if not base:
        raise UsageError("--yolo-out not given and APCL_DATA_ROOT is not set")
    return Path(base).expanduser() / "kitti" / "yolo_3dop"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--profile", default="local-gpu")
    ap.add_argument("--kitti-root", default=None, help="default: resolve_dataset_root('kitti')")
    ap.add_argument("--yolo-out", default=None, help="default: $APCL_DATA_ROOT/kitti/yolo_3dop")
    ap.add_argument("--weights-dir", default=None, help="directory holding <model>.pt")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=None,
                    help="config file (single model) or directory with <model>_kitti.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=None, help="data loader workers (never above the profile's cap)")
    ap.add_argument("--no-cache", action="store_true", help="read the images from disk every epoch")
    ap.add_argument("--experiment", default=EXPERIMENT, help="MLflow experiment (apcl/...)")
    ap.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE", help="extra MLflow run tag")
    ap.add_argument("--flywheel-run", default=None, help="MLflow run with a manifest of extra training frames")
    ap.add_argument("--flywheel-sha256", default=None, help="hash of that manifest (required with --flywheel-run)")
    ap.add_argument("--flywheel-dir", default=None, type=Path,
                    help="folder with the artifacts of --flywheel-run, where the MLflow server cannot be reached")
    ap.add_argument("--mlflow-uri", default=None, help="default: $MLFLOW_TRACKING_URI")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def parse_tags(pairs: list[str]) -> dict[str, str]:
    tags = dict(p.split("=", 1) for p in pairs if "=" in p)
    if len(tags) != len(pairs) or "" in tags:
        raise UsageError(f"--tag needs distinct KEY=VALUE pairs, got {pairs}")
    if reserved := RESERVED_TAGS & tags.keys():
        raise UsageError(f"--tag must not set {sorted(reserved)}: the trainer sets them")
    return tags


def train_overrides(args: argparse.Namespace) -> dict[str, Any] | None:
    given = {"epochs": args.epochs, "workers": args.workers, "cache": False if args.no_cache else None}
    return {k: v for k, v in given.items() if v is not None} or None


def resolve_config(model: str, config: str | None, n_models: int) -> Path:
    if config is None:
        path = REPO_ROOT / "configs" / "detection" / f"{model}_kitti.yaml"
    else:
        c = Path(config).expanduser()
        if c.is_dir():
            path = c / f"{model}_kitti.yaml"
        elif n_models > 1:
            raise UsageError("--config is a single file but several models were requested; "
                             "pass a directory containing <model>_kitti.yaml")
        else:
            path = c
    if not path.is_file():
        raise UsageError(f"config for {model} not found: {path}")
    return path


def resolve_weights(model: str, weights_dir: str | None) -> Path | None:
    if weights_dir is None:
        return None
    w = Path(weights_dir).expanduser() / f"{model}.pt"
    if not w.is_file():
        raise UsageError(f"weights file not found: {w}")
    return w


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def split_hashes(kitti_root: Path, profile: str) -> tuple[str, str, dict[str, int]]:
    """(train_hash, val_hash, expected frames per split) from the official 3DOP ImageSets.

    The profile cap (local-dev = 5) must not apply: local-gpu/cloud-scale mean the full split.
    """
    hashes, counts = {}, {}
    for split in ("train", "val"):
        ad = KITTIDetectionAdapter(root=kitti_root, split=split, profile=profile)
        hashes[split] = ad.compute_split_hash()
        counts[split] = len(ad.list_sequences_capped())
        if counts[split] != len(ad.list_sequences()):
            raise UsageError(f"profile {profile!r} caps the {split} split "
                             f"({counts[split]} of {len(ad.list_sequences())} frames); "
                             "real training needs the full split")
    return hashes["train"], hashes["val"], counts


def val_images(kitti_root: Path) -> list[Path]:
    """The images of the official val split."""
    frames = KITTIDetectionAdapter(root=kitti_root, split="val", profile="local-gpu").list_sequences()
    return [kitti_root / "training" / "image_2" / f"{frame}.png" for frame in frames]


def dataset_stats(yolo_out: Path) -> dict[str, dict[str, int]]:
    """Per split: labels, resolvable images (symlinks followed), broken image links."""
    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        imgs = list((yolo_out / "images" / split).glob("*.png"))
        lbls = list((yolo_out / "labels" / split).glob("*.txt"))
        stats[split] = {
            "images": sum(1 for p in imgs if p.exists()),
            "broken_images": sum(1 for p in imgs if not p.exists()),
            "labels": len(lbls),
        }
    return stats


def labels_sha256(yolo_out: Path, split: str, *, official_only: bool = False) -> str:
    """Identifies the label content. The split hash only covers the frame ids, not how labels were made.

    ``official_only`` leaves out the flywheel frames, to compare trainings with and without them.
    """
    h = hashlib.sha256()
    for p in sorted((yolo_out / "labels" / split).glob("*.txt")):
        if official_only and p.name.startswith(TRACKING_PREFIX):
            continue
        h.update(f"{p.name}\n{p.read_text()}\n".encode())
    return h.hexdigest()


def disk_used_bytes(path: Path) -> int:
    """Bytes used by the tree itself (symlinks counted as links, targets not followed)."""
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in (*dirs, *files):
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


def _manifest_matches(yolo_out: Path, kitti_root: Path, train_hash: str, val_hash: str, profile: str,
                      counts: dict[str, int], flywheel_sha256: str | None) -> bool:
    mpath = yolo_out / MANIFEST_NAME
    if not mpath.is_file() or not (yolo_out / "dataset.yaml").is_file():
        return False
    try:
        m = json.loads(mpath.read_text())
    except (OSError, ValueError):
        return False
    if (m.get("version"), m.get("kitti_root"), m.get("train_hash"), m.get("val_hash"), m.get("profile")) != (
            MANIFEST_VERSION, str(kitti_root), train_hash, val_hash, profile):
        return False
    if m.get("flywheel_sha256") != flywheel_sha256:
        return False
    stats = dataset_stats(yolo_out)
    return all(stats[s]["images"] == counts[s] and stats[s]["labels"] == counts[s]
               and stats[s]["broken_images"] == 0 for s in ("train", "val"))


@dataclass(frozen=True)
class Flywheel:
    """Extra training frames selected from production logs (src/platform/training/flywheel.py)."""

    run_id: str
    sha256: str
    label_source: str
    frames: tuple[tuple[str, str], ...]  # KITTI tracking (sequence, frame)
    reviewed: dict[tuple[str, str], ReviewedLabels] | None = None  # of a person or a teacher: the labels to train on


def load_flywheel(run_id: str, sha256: str, mlflow_uri: str, kitti_root: Path, folder: Path | None = None) -> Flywheel:
    """The manifest that a selection or a review has logged. The leakage checks are repeated against the dataset copy that
    is trained on. ``folder`` holds the two artifacts of the run when its MLflow server cannot be reached."""
    mlflow.set_tracking_uri(mlflow_uri)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            if folder:
                manifest, matches = load_manifest(folder / MANIFEST_ARTIFACT, sha256), folder / MATCHES_ARTIFACT
            else:
                manifest, matches = fetch_manifest(run_id, sha256, Path(tmp))
            source = manifest["label_source"]
            if source not in TRAINABLE:
                raise ValueError(f"label_source={source}: these frames have no labels yet "
                                 "(scripts/auto_label.py or scripts/label_queue.py)")
            refs = verify_manifest(manifest, GuardData.load(kitti_root, matches))
            frames = tuple((r.sequence or "", r.frame) for r in refs)
            reviewed = None
            if source in OWN_BOXES:
                reviewed = {key: reviewed_labels(f) for key, f in zip(frames, manifest["frames"], strict=True)}
        except (ValueError, DriveLeakageError, FileNotFoundError) as e:
            raise UsageError(f"flywheel manifest refused: {e}") from None
    return Flywheel(run_id, sha256, source, frames, reviewed)


def reviewed_labels(frame: dict[str, Any]) -> ReviewedLabels:
    boxes = [
        Annotation(YOLO_CLASSES.index(b["label"]), b["label"],
                   BoundingBox2D(b["x_min"], b["y_min"], b["x_max"], b["y_max"]))
        for b in frame["boxes"]
    ]
    return ReviewedLabels(tuple(frame["size"]), boxes, tuple(tuple(h) for h in frame.get("hidden", ())))


def ensure_dataset(kitti_root: Path, yolo_out: Path, profile: str, train_hash: str,
                   val_hash: str, counts: dict[str, int], flywheel: Flywheel | None = None) -> tuple[Path, bool]:
    """Reuse yolo_out if its manifest and contents match; otherwise rebuild. -> (yaml, reused).

    The hashes and ``counts`` describe the official split; ``flywheel`` frames are added to train only.
    """
    flywheel_sha256 = flywheel.sha256 if flywheel else None
    if flywheel:
        counts = {**counts, "train": counts["train"] + len(flywheel.frames)}
    if _inside(yolo_out, REPO_ROOT):
        raise UsageError(f"--yolo-out must not be inside the repo: {yolo_out}")
    if _inside(yolo_out, kitti_root) or _inside(kitti_root, yolo_out):
        raise UsageError(f"--yolo-out must be separate from the KITTI data: {yolo_out}")
    if _manifest_matches(yolo_out, kitti_root, train_hash, val_hash, profile, counts, flywheel_sha256):
        return yolo_out / "dataset.yaml", True
    manifest = yolo_out / MANIFEST_NAME
    existing = [sub for sub in ("images", "labels") if (yolo_out / sub).exists()]
    if existing and not manifest.exists():  # not a directory this script made: maybe a real dataset
        raise UsageError(f"--yolo-out {yolo_out} has {' and '.join(existing)} but no {MANIFEST_NAME}; "
                         "refusing to replace them, use another directory")
    for sub in existing:  # stale/partial build: drop only what we generate
        shutil.rmtree(yolo_out / sub)
    yolo_out.mkdir(parents=True, exist_ok=True)
    manifest.write_text("{}")  # marks the directory as ours, so an interrupted build can be replaced
    yaml_path = KITTIYOLOAdapter(kitti_root, yolo_out, profile=profile).build()
    if flywheel:
        add_tracking_frames(
            resolve_dataset_root("kitti_tracking"), flywheel.frames, yolo_out, flywheel.reviewed
        )
    stats = dataset_stats(yolo_out)
    for s in ("train", "val"):
        if stats[s]["images"] != counts[s] or stats[s]["labels"] != counts[s]:
            raise RuntimeError(f"YOLO dataset incomplete for {s}: expected {counts[s]} frames, "
                               f"got {stats[s]} (missing source images?)")
    manifest.write_text(json.dumps({
        "version": MANIFEST_VERSION, "train_hash": train_hash, "val_hash": val_hash,
        "profile": profile, "kitti_root": str(kitti_root), "counts": counts, "flywheel_sha256": flywheel_sha256,
    }, indent=2))
    return yaml_path, False


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    try:
        mlflow_uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
        if not mlflow_uri:
            raise UsageError("MLflow URI missing: pass --mlflow-uri or set MLFLOW_TRACKING_URI "
                             "(e.g. http://localhost:5000; the repo store is server-only)")
        tags = parse_tags(args.tag)
        require_experiment_prefix(args.experiment)
        kitti_root = resolve_dataset_root("kitti", args.kitti_root)
        yolo_out = Path(args.yolo_out).expanduser() if args.yolo_out else default_yolo_out()
        configs = {m: resolve_config(m, args.config, len(args.models)) for m in args.models}
        weights = {m: resolve_weights(m, args.weights_dir) for m in args.models}

        if bool(args.flywheel_run) != bool(args.flywheel_sha256) or (args.flywheel_dir and not args.flywheel_run):
            raise UsageError("--flywheel-run and --flywheel-sha256 belong together, --flywheel-dir needs both")
        flywheel = None
        if args.flywheel_run:
            flywheel = load_flywheel(args.flywheel_run, args.flywheel_sha256, mlflow_uri, kitti_root,
                                     args.flywheel_dir)

        train_hash, val_hash, counts = split_hashes(kitti_root, args.profile)
        print(f"split_hash train={train_hash} ({counts['train']} frames)  "
              f"val={val_hash} ({counts['val']} frames)  profile={args.profile}")

        cuda = torch.cuda.is_available()
        print(f"torch.cuda.is_available() = {cuda}")
        if not args.dry_run and not cuda and args.profile == "local-gpu":
            print("ERROR: CUDA unavailable; refusing to run a real local-gpu training on CPU. "
                  "Check nvidia-smi / driver.", file=sys.stderr)
            return EXIT_NO_CUDA

        dataset_yaml, reused = ensure_dataset(kitti_root, yolo_out, args.profile,
                                              train_hash, val_hash, counts, flywheel)
        stats = dataset_stats(yolo_out)
        print(f"dataset: {dataset_yaml} ({'reused' if reused else 'rebuilt'}); "
              f"images/labels {stats}; disk used {disk_used_bytes(yolo_out) / 1e6:.1f} MB "
              "(symlinked images, targets not counted)")
        data_params = {f"{s}_labels_sha256": labels_sha256(yolo_out, s) for s in ("train", "val")}
        if flywheel:
            tags["label_source"] = flywheel.label_source
            data_params |= {"base_train_labels_sha256": labels_sha256(yolo_out, "train", official_only=True),
                            "flywheel_run": flywheel.run_id, "flywheel_manifest_sha256": flywheel.sha256,
                            "flywheel_frames": str(len(flywheel.frames))}
        if args.dry_run:
            for m in args.models:
                print(f"plan: {m} config={configs[m]} weights={weights[m] or '<auto>'} "
                      f"seed={args.seed} "
                      f"overrides={train_overrides(args)} experiment={args.experiment} source=real")
            print("dry-run: no training performed")
            return 0
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE

    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    if mlflow_uri.startswith("sqlite:///"):
        Path(mlflow_uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    project_dir = yolo_out.parent / "runs_detect"
    summaries, failed = [], False
    for m in args.models:  # sequential: one GPU job at a time
        try:
            res = YOLOTrainer(model_name=m, profile=args.profile).train(
                dataset_yaml=dataset_yaml,
                experiment_name=args.experiment,
                run_name=f"{m}-kitti-{args.profile}-seed{args.seed}",
                split_hash=train_hash,
                val_split_hash=val_hash,
                config_path=configs[m],
                seed=args.seed,
                extra_params=train_overrides(args),
                pretrained=True,
                source="real",
                project_dir=project_dir,
                weights=weights[m],
                tags=tags,
                data_params=data_params,
                latency_images=val_images(kitti_root),
            )
        except Exception as exc:  # noqa: BLE001 - report, continue to next model
            log.exception("training %s failed", m)
            summaries.append(f"{m}: FAILED {type(exc).__name__}: {exc}")
            failed = True
            continue
        map50 = res.metrics.get("mAP50")
        map_s = f"{map50:.4f}" if map50 is not None else "n/a"
        summaries.append(f"{m}: run_id={res.run_id} val_mAP50={map_s} duration={res.duration_s:.0f}s")
    print("\n".join(summaries))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
