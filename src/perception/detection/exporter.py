"""ONNX export and latency benchmark for trained YOLO detection models.

Latency benchmark rules:
- Always call torch.cuda.synchronize() around CUDA runs to get true wall-clock time.
- If CUDA not available: benchmark on CPU and log a warning.
- Warmup runs are excluded from timing stats.
- Results are logged as MLflow metrics on the given run_id.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Minimum frames per second threshold below which we log a warning
_FPS_WARNING_THRESHOLD = 10.0


@dataclass
class ExportResult:
    onnx_path: Path
    latency: LatencyStats


@dataclass
class LatencyStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    fps_p50: float
    device: str
    warmup_runs: int
    benchmark_runs: int

    def as_dict(self) -> dict[str, float | str | int]:
        return {
            "latency_p50_ms": self.p50_ms,
            "latency_p95_ms": self.p95_ms,
            "latency_p99_ms": self.p99_ms,
            "latency_mean_ms": self.mean_ms,
            "fps_p50": self.fps_p50,
            "device": self.device,
            "warmup_runs": self.warmup_runs,
            "benchmark_runs": self.benchmark_runs,
        }


class ModelExporter:
    """Exports a trained YOLO .pt model to ONNX and benchmarks latency.

    Usage::

        exporter = ModelExporter()
        result = exporter.export_and_benchmark(
            weights_path="runs/detect/yolov8n-baseline/weights/best.pt",
            run_id="abc123",
        )
    """

    def __init__(self, warmup_runs: int = 3, benchmark_runs: int = 100, imgsz: int = 640):
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.imgsz = imgsz

    def export_and_benchmark(self, weights_path: str | Path, run_id: str | None = None) -> ExportResult:
        from ultralytics import YOLO

        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")

        model = YOLO(weights_path)
        onnx_path = model.export(
            format="onnx",
            imgsz=self.imgsz,
            opset=17,
            dynamic=False,
            simplify=True,
        )
        onnx_path = Path(onnx_path)
        logger.info("Exported ONNX: %s", onnx_path)

        latency = self._benchmark_onnx(onnx_path)

        if run_id:
            with mlflow.start_run(run_id=run_id):
                mlflow.log_artifact(str(onnx_path))
                mlflow.log_metrics({k: v for k, v in latency.as_dict().items() if isinstance(v, (int, float))})
                latency_json = onnx_path.parent / "latency.json"
                latency_json.write_text(json.dumps(latency.as_dict(), indent=2))
                mlflow.log_artifact(str(latency_json))

        return ExportResult(onnx_path=onnx_path, latency=latency)

    def _benchmark_onnx(self, onnx_path: Path) -> LatencyStats:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for benchmarking — pip install onnxruntime"
            ) from exc

        cuda_available = torch.cuda.is_available()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_available else ["CPUExecutionProvider"]
        device = "cuda" if cuda_available else "cpu"

        if not cuda_available:
            logger.warning("CUDA not available — benchmarking on CPU (latency will be much higher).")

        sess = ort.InferenceSession(str(onnx_path), providers=providers)
        input_name = sess.get_inputs()[0].name
        dummy = np.random.rand(1, 3, self.imgsz, self.imgsz).astype(np.float32)

        # Warmup
        for _ in range(self.warmup_runs):
            sess.run(None, {input_name: dummy})

        # Benchmark
        times_ms: list[float] = []
        for _ in range(self.benchmark_runs):
            if cuda_available:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sess.run(None, {input_name: dummy})
            if cuda_available:
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.percentile(times_ms, 50))
        fps_p50 = 1000.0 / p50 if p50 > 0 else 0.0

        if fps_p50 < _FPS_WARNING_THRESHOLD:
            logger.warning(
                "FPS @ p50 (%.1f) is below %g — model may be too slow for real-time use.",
                fps_p50, _FPS_WARNING_THRESHOLD,
            )

        return LatencyStats(
            p50_ms=p50,
            p95_ms=float(np.percentile(times_ms, 95)),
            p99_ms=float(np.percentile(times_ms, 99)),
            mean_ms=float(np.mean(times_ms)),
            fps_p50=fps_p50,
            device=device,
            warmup_runs=self.warmup_runs,
            benchmark_runs=self.benchmark_runs,
        )
