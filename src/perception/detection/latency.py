"""Time per frame of a trained detector on the GPU, from the encoded image to the boxes.

One pass decodes the image, letterboxes it, runs the network (PyTorch, FP16, batch 1) and makes the boxes with the code
of the gateway (``InferencePublisher``). Reading the file is not timed: it depends on where the dataset is mounted, not
on the model.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch

from src.common.image import Size
from src.common.latency import PROTOCOL, RUNS, WARMUP, latency_stats


class TorchSession:
    """Stands in for the ONNX session of ``InferencePublisher``: same input and output, FP16 on the GPU."""

    def __init__(self, weights: Path) -> None:
        from ultralytics import YOLO

        self._net = YOLO(str(weights)).model.fuse().cuda().half().eval()

    def run(self, _outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        (blob,) = inputs.values()
        with torch.inference_mode():
            predictions = self._net(torch.from_numpy(blob).cuda().half())[0]
        return [predictions.float().cpu().numpy()]  # the copy waits for the GPU


def time_frames(session: Any, images: Sequence[Path], imgsz: Size, warmup: int = WARMUP, runs: int = RUNS) -> list[float]:
    """Milliseconds of each timed pass. The passes are spread evenly over ``images``."""
    import cv2

    from src.perception.detection.inference_publisher import InferencePublisher

    publisher = InferencePublisher(onnx_path="", producer=None, imgsz=imgsz)
    publisher._sess = session
    samples = []
    for i in np.linspace(0, len(images) - 1, warmup + runs).astype(int):
        encoded = np.frombuffer(images[i].read_bytes(), np.uint8)
        start = time.perf_counter()
        publisher.infer(None, cv2.imdecode(encoded, cv2.IMREAD_COLOR))  # infer() does not use the frame
        samples.append((time.perf_counter() - start) * 1000)
    return samples[warmup:]


def log_latency(weights: Path, images: Sequence[Path], imgsz: int) -> dict[str, float]:
    """Measure ``weights`` and log the result to the active MLflow run."""
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() = False: the latency budget is defined for the GPU")
    samples = time_frames(TorchSession(weights), images, imgsz)
    stats = latency_stats(samples)
    gpu = torch.cuda.get_device_name(0)
    mlflow.log_params({"latency_protocol": PROTOCOL, "latency_gpu": gpu, "latency_imgsz": imgsz})
    mlflow.log_dict({"protocol": PROTOCOL, "samples_ms": samples}, "latency.json")
    mlflow.log_metrics({f"latency_{name}": value for name, value in stats.items()})  # last: the gate looks for these
    return stats
