#!/usr/bin/env python
"""Compare smaller versions of a trained detector on this machine: accuracy on KITTI val, time per frame, file size.

    set -a; . ./.env; set +a
    python scripts/compress_detection.py --run <training run id> --yolo-out <yolo dataset dir>

Versions: 32-bit and 8-bit ONNX on the CPU, 16-bit PyTorch on the GPU, each for a square picture and a wide one that
fits KITTI. Everything goes to one MLflow run. It takes about 5 minutes; keep the machine idle, the times are measured
at the end. The promotion gate does not read these times: it has its own measurement (scripts/measure_latency.py).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.eval_detection import PROFILE, check_source  # noqa: E402
from scripts.train_detection import (  # noqa: E402
    UsageError,
    ensure_dataset,
    labels_sha256,
    split_hashes,
    val_images,
)
from src.common.latency import latency_stats  # noqa: E402
from src.perception.detection.compression import PROTOCOL, OnnxCpu, export_onnx, quantize, score  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.perception.detection.latency import TorchSession, time_frames  # noqa: E402
from src.perception.detection.trainer import _git_commit, describe_hardware  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)

EXPERIMENT = "apcl/track-a/kitti-compression"
SIZES = ((640, 640), (224, 640))  # height, width
CALIBRATION, CPU_THREADS = 128, 4
RUNS = 500  # in each of two rounds
PAUSE_S = 20  # the scoring heats the machine up


def calibration_images(kitti_root: Path) -> list[Path]:
    """Pictures of the official training split, spread evenly."""
    ids = (kitti_root / "ImageSets" / "train.txt").read_text().split()
    picked = np.unique(np.linspace(0, len(ids) - 1, CALIBRATION).astype(int))
    folder = val_images(kitti_root)[0].parent
    return [folder / f"{ids[i]}.png" for i in picked]


def compare(weights: Path, kitti_root: Path, labels: Path, work: Path) -> dict[str, dict[str, Any]]:
    """Name of the version -> its numbers"""
    pictures, results = val_images(kitti_root), {}
    sessions = {}
    for size in SIZES:
        tag = f"{size[0]}x{size[1]}"
        full = export_onnx(weights, size, work / f"fp32_{tag}.onnx")
        small = quantize(full, calibration_images(kitti_root), size, work / f"int8_{tag}.onnx")
        for path in (full, small):
            results[f"cpu_{path.stem}"] = {"size_mb": path.stat().st_size / 1e6, **score(path, pictures, labels, size, YOLO_CLASSES)}
            sessions[f"cpu_{path.stem}"] = (size, lambda path=path: OnnxCpu(path, CPU_THREADS))
            print(path.stem, results[f"cpu_{path.stem}"], flush=True)
    if torch.cuda.is_available():
        for size in SIZES:
            name = f"gpu_fp16_{size[0]}x{size[1]}"
            results[name] = score(TorchSession(weights), pictures, labels, size, YOLO_CLASSES)
            sessions[name] = (size, lambda: TorchSession(weights))
            print(name, results[name], flush=True)
    time.sleep(PAUSE_S)
    samples: dict[str, list[float]] = {name: [] for name in sessions}
    for name in (*sessions, *reversed(sessions)):  # both orders, so that no version always runs on a warmer machine
        size, session = sessions[name]
        samples[name] += time_frames(session(), pictures, size, runs=RUNS)
    for name, values in samples.items():
        stats = latency_stats(values)
        results[name] |= {k: stats[k] for k in ("p50_ms", "p99_ms")}
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="training run id (artifact best.pt)")
    ap.add_argument("--yolo-out", required=True, type=Path)
    ap.add_argument("--kitti-root", default=None)
    args = ap.parse_args(argv)
    cuda = torch.cuda.is_available()
    print(f"torch.cuda.is_available() = {cuda}" + ("" if cuda else ": the versions for the GPU are left out"))
    try:
        kitti_root, yolo_out = resolve_dataset_root("kitti", args.kitti_root), args.yolo_out.expanduser()
        mlflow.set_tracking_uri(resolve_tracking_uri())
        source = mlflow.get_run(args.run)
        params = source.data.params
        train_hash, val_hash, counts = split_hashes(kitti_root, PROFILE)
        check_source(source, val_hash)
        ensure_dataset(kitti_root, yolo_out, PROFILE, train_hash, val_hash, counts)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(mlflow.artifacts.download_artifacts(run_id=args.run, artifact_path="best.pt", dst_path=tmp))
            with start_apcl_run(
                EXPERIMENT, f"compress-{params['model']}-seed{params['seed']}", track="A", dataset="kitti",
                split="val", source="real", tags={"evaluated_run": args.run},
            ) as run:
                log_required_params(
                    split_hash=val_hash, seed=int(params["seed"]), dataset_id="kitti", profile=PROFILE,
                    model_config_hash=params["model_config_hash"], hardware=describe_hardware(cuda),
                )
                mlflow.log_params({
                    "model": params["model"], "git_commit": _git_commit(), "cuda": cuda, "eval_protocol": PROTOCOL,
                    "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    "val_labels_sha256": labels_sha256(yolo_out, "val"), "calibration_images": CALIBRATION,
                    "cpu_threads": CPU_THREADS,
                })
                results = compare(weights, kitti_root, yolo_out / "labels" / "val", Path(tmp))
                mlflow.log_dict(results, "compression.json")
                mlflow.log_metrics({f"{name}/{k}": v for name, r in results.items() for k, v in r.items()})
                for path in sorted(Path(tmp).glob("*.onnx")):
                    mlflow.log_artifact(str(path))
                print(f"compression_run={run.info.run_id}")
                for name, r in results.items():
                    print(f"{name:20s} mAP50 {r['mAP50']:.4f}  mAP50_95 {r['mAP50_95']:.4f}  p50 {r['p50_ms']:.1f} ms  "
                          f"p99 {r['p99_ms']:.1f} ms")
    except (UsageError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
