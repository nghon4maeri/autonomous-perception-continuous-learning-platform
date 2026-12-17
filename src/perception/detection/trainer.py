"""YOLOv8/v11 trainer with MLflow integration and hardware-safe profile configs.

Hardware constraints (RTX 4060 8GB VRAM, 16GB RAM, Ubuntu 24.04 WSL2):
- Always check CUDA availability before training — WSL2 passthrough may fail silently.
- Cap batch size per profile to stay within VRAM budget (peak 7.5 GB).
- Never run training simultaneously with CARLA or Kubernetes.

MLflow rules:
- Experiment must be under "apcl/" prefix.
- Log the 6 required params BEFORE training starts.
- Log split hash, seed, hardware string.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import torch

from src.platform.tracking.mlflow_helpers import (
    hash_config_file,
    log_required_params,
    log_required_tags,
    start_apcl_run,
)

logger = logging.getLogger(__name__)

# Profile-aware training configurations.
# batch is halved on CPU to avoid RAM exhaustion.
_PROFILE_CONFIGS: dict[str, dict[str, Any]] = {
    "local-dev": {
        "epochs": 10,
        "batch": 4,
        "imgsz": 416,  # smaller resolution → lower VRAM
        "workers": 2,
        "cache": False,  # do not cache dataset on dev (RAM constrained)
    },
    "local-gpu": {
        "epochs": 50,
        "batch": 16,
        "imgsz": 640,
        "workers": 4,
        "cache": "disk",
    },
    "cloud-scale": {
        "epochs": 100,
        "batch": 64,
        "imgsz": 640,
        "workers": 8,
        "cache": "ram",
    },
}


@dataclass
class TrainResult:
    run_id: str
    save_dir: Path
    best_weights: Path | None
    metrics: dict[str, float]
    cuda_used: bool
    duration_s: float


@dataclass
class YOLOTrainer:
    """Trains a YOLO model on a prepared YOLO-format dataset.

    Usage::

        trainer = YOLOTrainer(model_name="yolov8n", profile="local-dev")
        result = trainer.train(
            dataset_yaml="runs/kitti_yolo/dataset.yaml",
            experiment_name="apcl/track-a/kitti-detection",
            run_name="yolov8n-baseline",
            split_hash="a3f2b1c8",
            config_path="configs/detection/yolov8n_kitti.yaml",
        )
    """

    model_name: str = "yolov8n"
    profile: str = "local-dev"

    def train(
        self,
        dataset_yaml: str | Path,
        experiment_name: str,
        run_name: str,
        split_hash: str,
        config_path: str | Path,
        seed: int = 42,
        extra_params: dict[str, Any] | None = None,
    ) -> TrainResult:
        from ultralytics import YOLO

        cuda_available = torch.cuda.is_available()
        if not cuda_available:
            logger.warning(
                "torch.cuda.is_available() = False — training on CPU. "
                "WSL2 NVIDIA driver may not be loaded. Training will be very slow."
            )
        device = 0 if cuda_available else "cpu"

        cfg = dict(_PROFILE_CONFIGS.get(self.profile, _PROFILE_CONFIGS["local-dev"]))
        if not cuda_available:
            cfg["batch"] = max(1, cfg["batch"] // 2)  # halve batch for CPU RAM
            cfg["cache"] = False

        if extra_params:
            cfg.update(extra_params)

        with start_apcl_run(
            experiment_name, run_name,
            track="A", dataset="kitti", split="train",
        ) as run:
            log_required_params(
                split_hash=split_hash,
                seed=seed,
                dataset_id="kitti",
                profile=self.profile,
                model_config_hash=hash_config_file(config_path),
            )
            mlflow.log_params({
                "model": self.model_name,
                "device": str(device),
                "cuda": cuda_available,
                **{f"train_{k}": v for k, v in cfg.items()},
            })
            mlflow.log_artifact(str(config_path))

            model = YOLO(f"{self.model_name}.pt")
            t0 = time.monotonic()
            results = model.train(
                data=str(dataset_yaml),
                epochs=cfg["epochs"],
                batch=cfg["batch"],
                imgsz=cfg["imgsz"],
                workers=cfg["workers"],
                cache=cfg["cache"],
                device=device,
                seed=seed,
                project="runs/detect",
                name=run_name,
                exist_ok=True,
                verbose=False,
            )
            duration_s = time.monotonic() - t0

            metrics = self._extract_metrics(results)
            mlflow.log_metrics(metrics)
            mlflow.log_metric("train_duration_s", duration_s)

            save_dir = Path(results.save_dir)
            best_weights = save_dir / "weights" / "best.pt"
            if best_weights.exists():
                mlflow.log_artifact(str(best_weights))
            else:
                best_weights = None
                logger.warning("best.pt not found in %s", save_dir)

            return TrainResult(
                run_id=run.info.run_id,
                save_dir=save_dir,
                best_weights=best_weights,
                metrics=metrics,
                cuda_used=cuda_available,
                duration_s=duration_s,
            )

    @staticmethod
    def _extract_metrics(results: Any) -> dict[str, float]:
        rd = getattr(results, "results_dict", {}) or {}
        return {
            "mAP50": float(rd.get("metrics/mAP50(B)", 0.0)),
            "mAP50_95": float(rd.get("metrics/mAP50-95(B)", 0.0)),
            "precision": float(rd.get("metrics/precision(B)", 0.0)),
            "recall": float(rd.get("metrics/recall(B)", 0.0)),
            "box_loss": float(rd.get("train/box_loss", 0.0)),
            "cls_loss": float(rd.get("train/cls_loss", 0.0)),
        }
