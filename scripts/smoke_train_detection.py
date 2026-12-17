#!/usr/bin/env python
"""CPU smoke test for the YOLOv8n / YOLO11n training path (task 1.2).

Builds a tiny SYNTHETIC KITTI-object fixture, converts it with KITTIYOLOAdapter,
and trains each variant for 1 epoch from scratch (no weight download) into the
MLflow experiment ``apcl/track-a/smoke-detection`` with ``source=fixture``.

It only proves that the plumbing works (config -> model.train(), required MLflow
params/tags/artifacts). The numbers are meaningless.

Usage:  python scripts/smoke_train_detection.py [--mlflow-uri sqlite:////abs/path/mlflow.db]
Exit code is non-zero on any failure.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from src.perception.detection.data_adapter import KITTIYOLOAdapter  # noqa: E402

SMOKE_EXPERIMENT = "apcl/track-a/smoke-detection"
MODELS = ("yolov8n", "yolo11n")
BANNER = "SMOKE ONLY — synthetic fixture, numbers are meaningless, never copy to baseline.json"

IMG = 128                    # fixture image side (px)
KITTI_W, KITTI_H = 1242, 375  # the adapter normalises labels by the nominal KITTI size
CLASSES = ("Car", "Pedestrian", "Cyclist")
COLORS = {"Car": (200, 40, 40), "Pedestrian": (40, 200, 40), "Cyclist": (40, 40, 200)}
P2 = "7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 0.000000e+00 7.215377e+02 1.728540e+02 2.163791e-01 0.000000e+00 0.000000e+00 1.000000e+00 2.745884e-03"


def make_fixture(root: Path, n_train: int = 8, n_val: int = 4, seed: int = 0) -> None:
    """Write a KITTI-object-style tree: training/{image_2,label_2,calib} + ImageSets lists.

    Boxes are drawn on 128x128 images; label_2 pixel coordinates are scaled to the nominal
    1242x375 KITTI frame so that the adapter's normalisation yields the drawn boxes.
    train and val index lists are disjoint.
    """
    rng = random.Random(seed)
    for sub in ("image_2", "label_2", "calib"):
        (root / "training" / sub).mkdir(parents=True, exist_ok=True)
    (root / "ImageSets").mkdir(parents=True, exist_ok=True)

    indices = [f"{i:06d}" for i in range(n_train + n_val)]
    for idx in indices:
        img = Image.new("RGB", (IMG, IMG), (90, 90, 90))
        draw = ImageDraw.Draw(img)
        lines = []
        for _ in range(rng.randint(1, 3)):
            cls = rng.choice(CLASSES)
            w, h = rng.randint(20, 50), rng.randint(20, 50)
            x0, y0 = rng.randint(0, IMG - w - 1), rng.randint(0, IMG - h - 1)
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=COLORS[cls])
            sx, sy = KITTI_W / IMG, KITTI_H / IMG
            bx = (x0 * sx, y0 * sy, (x0 + w) * sx, (y0 + h) * sy)
            lines.append(
                f"{cls} 0.00 0 -1.57 {bx[0]:.2f} {bx[1]:.2f} {bx[2]:.2f} {bx[3]:.2f} "
                "1.50 1.60 3.90 0.00 1.50 10.00 0.00"
            )
        img.save(root / "training" / "image_2" / f"{idx}.png")
        (root / "training" / "label_2" / f"{idx}.txt").write_text("\n".join(lines) + "\n")
        (root / "training" / "calib" / f"{idx}.txt").write_text(f"P2: {P2}\n")

    (root / "ImageSets" / "train.txt").write_text("\n".join(indices[:n_train]) + "\n")
    (root / "ImageSets" / "val.txt").write_text("\n".join(indices[n_train:]) + "\n")
    assert not set(indices[:n_train]) & set(indices[n_train:])


def run(mlflow_uri: str) -> list[tuple[str, str]]:
    """Run both variants; returns [(model, mlflow_run_id)]."""
    from src.perception.detection.trainer import YOLOTrainer

    if mlflow_uri.startswith("sqlite:///"):
        Path(mlflow_uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    prev_uri = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    try:
        with tempfile.TemporaryDirectory(prefix="apcl-smoke-") as tmp:
            tmp_path = Path(tmp)
            kitti_root = tmp_path / "kitti_fixture"
            make_fixture(kitti_root)
            adapter = KITTIYOLOAdapter(kitti_root, tmp_path / "yolo_ds", profile="local-dev")
            dataset_yaml = adapter.build()
            split_hash = adapter.compute_split_hash("train")
            val_split_hash = adapter.compute_split_hash("val")

            out: list[tuple[str, str]] = []
            for model in MODELS:
                res = YOLOTrainer(model_name=model, profile="local-dev").train(
                    dataset_yaml=dataset_yaml,
                    experiment_name=SMOKE_EXPERIMENT,
                    run_name=f"smoke-{model}",
                    split_hash=split_hash,
                    val_split_hash=val_split_hash,
                    config_path=REPO_ROOT / "configs" / "detection" / f"{model}_kitti.yaml",
                    pretrained=False,
                    source="fixture",
                    project_dir=tmp_path / "runs",
                    extra_params={"epochs": 1, "imgsz": 64, "batch": 2, "workers": 0, "plots": False},
                )
                out.append((model, res.run_id))
            return out
    finally:
        if prev_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = prev_uri


def default_mlflow_uri() -> str:
    """``$MLFLOW_TRACKING_URI`` if set, else a sqlite DB in a fresh temp dir (never the repo)."""
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    return f"sqlite:///{Path(tempfile.mkdtemp(prefix='apcl_smoke_mlflow_')) / 'mlflow.db'}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--mlflow-uri", default=None,
        help="default: $MLFLOW_TRACKING_URI, else a sqlite DB under a temp dir (never the repo)",
    )
    args = ap.parse_args(argv)
    if args.mlflow_uri is None:
        args.mlflow_uri = default_mlflow_uri()
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    bar = "!" * len(BANNER)
    print(f"\n{bar}\n{BANNER}\n{bar}\n")
    try:
        runs = run(args.mlflow_uri)
    except Exception as exc:  # noqa: BLE001 — report and exit non-zero
        logging.getLogger(__name__).exception("Smoke training failed")
        print(f"SMOKE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for model, run_id in runs:
        print(f"{model}: mlflow run_id={run_id} (experiment {SMOKE_EXPERIMENT}, source=fixture)")
    print(f"\n{BANNER}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
