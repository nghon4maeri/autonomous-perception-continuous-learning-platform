"""Model-forward latency benchmark: 10 warmup + 100 timed passes, batch=1.

Measures the network forward pass only (no image decode, letterbox, NMS or postprocess) on one
real KITTI val image letterboxed to ``--imgsz``. Two backends:

- ``torch-cuda-fp16``: the Ultralytics model in FP16 on CUDA (the §4.1 target configuration).
- ``ort-cpu-fp32``: the exported ONNX model on onnxruntime's CPU provider (the path
  ``InferencePublisher`` uses today; the env has no onnxruntime CUDA provider).

Every result is logged to MLflow (``apcl/track-a/kitti-latency``) with the source detection run
id, so each latency number in ``benchmarks/baseline.json`` has a run id.

Usage:
    python scripts/benchmark_latency.py --weights runs/.../best.pt --detector-run-id <id> \\
        --image /data/kitti/object/training/image_2/000001.png --mlflow-uri http://localhost:5000
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EXPERIMENT = "apcl/track-a/kitti-latency"
WARMUP = 10
RUNS = 100


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    """Mean, p50 and p99 (linear interpolation) of per-pass latencies in milliseconds."""
    if len(samples_ms) < 2:
        raise ValueError("need at least 2 timed passes")
    arr = np.asarray(samples_ms, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("latency samples must be finite and non-negative")
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def time_passes(
    run_once: Callable[[], None], warmup: int = WARMUP, runs: int = RUNS,
    sync: Callable[[], None] | None = None,
) -> list[float]:
    """Run ``warmup`` untimed passes, then ``runs`` timed passes; returns per-pass ms."""
    for _ in range(warmup):
        run_once()
    if sync:
        sync()
    out: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_once()
        if sync:
            sync()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def _input_tensor(image: Path, imgsz: int) -> np.ndarray:
    import cv2

    from src.common.image import letterbox

    img = cv2.imread(str(image))
    if img is None:
        raise FileNotFoundError(image)
    canvas, _, _ = letterbox(img, imgsz)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


def bench_torch_cuda_fp16(weights: Path, x: np.ndarray) -> list[float]:
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() = False — cannot run the CUDA FP16 benchmark")
    net = YOLO(str(weights)).model.fuse().cuda().half().eval()
    t = torch.from_numpy(x).cuda().half()

    def once() -> None:
        with torch.inference_mode():
            net(t)

    return time_passes(once, sync=torch.cuda.synchronize)


def export_onnx(weights: Path, imgsz: int) -> Path:
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install during export
    from ultralytics import YOLO

    out = YOLO(str(weights)).export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False)
    return Path(out)


def bench_ort_cpu_fp32(onnx_path: Path, x: np.ndarray) -> list[float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def once() -> None:
        sess.run(None, {name: x})

    return time_passes(once)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--model", required=True, help="model name, e.g. yolo11n")
    ap.add_argument("--detector-run-id", required=True, help="MLflow run that produced --weights")
    ap.add_argument("--image", type=Path, required=True, help="a real KITTI val image")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--backends", nargs="+", default=["torch-cuda-fp16", "ort-cpu-fp32"],
                    choices=["torch-cuda-fp16", "ort-cpu-fp32"])
    ap.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    args = ap.parse_args(argv)
    if not args.mlflow_uri:
        print("set --mlflow-uri or MLFLOW_TRACKING_URI", file=sys.stderr)
        return 2

    import mlflow

    from src.platform.tracking.mlflow_helpers import _hardware_string, start_apcl_run

    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri  # start_apcl_run reads it
    x = _input_tensor(args.image, args.imgsz)
    onnx_path = export_onnx(args.weights, args.imgsz) if "ort-cpu-fp32" in args.backends else None

    for backend in args.backends:
        if backend == "torch-cuda-fp16":
            samples = bench_torch_cuda_fp16(args.weights, x)
            artifact = args.weights
        else:
            assert onnx_path is not None
            samples = bench_ort_cpu_fp32(onnx_path, x)
            artifact = onnx_path
        stats = latency_stats(samples)
        with start_apcl_run(EXPERIMENT, f"{args.model}-{backend}", track="A", dataset="kitti",
                            split="val", source="real") as run:
            mlflow.log_params({
                "model": args.model, "backend": backend, "batch": 1, "imgsz": args.imgsz,
                "warmup": WARMUP, "runs": RUNS, "detector_mlflow_run_id": args.detector_run_id,
                "artifact_sha256": _sha256(artifact), "input_image": args.image.name,
                "hardware": _hardware_string(),
                "protocol": "model forward only (no decode/letterbox/NMS), batch=1, "
                            f"{WARMUP} warmup + {RUNS} timed passes, one real KITTI val image",
            })
            mlflow.log_metrics(stats)
            print(f"{args.model} {backend}: mean={stats['mean_ms']:.2f} ms "
                  f"p99={stats['p99_ms']:.2f} ms run_id={run.info.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
