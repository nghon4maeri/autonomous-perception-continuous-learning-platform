"""YOLOv8/v11 trainer with MLflow integration and hardware-safe profile configs.

Hardware constraints (RTX 4060 8GB VRAM, 16GB RAM, native Ubuntu 24.04 — not WSL2):
- Always check CUDA availability before training and log which device is used.
- If CUDA is unavailable (blocker B1) fall back to CPU with a warning and record
  the CPU device in the MLflow ``hardware`` param — never crash silently.
- Cap batch size per profile to stay within VRAM budget (peak 7.5 GB).
- Never run training simultaneously with CARLA or Kubernetes.

Hyperparameters: profile defaults < YAML config file < ``extra_params``. The config
may only contain known Ultralytics train arguments (explicit allow-list) plus an
optional ``model`` key that must equal ``model_name``; architecture is selected by
the weights file, never passed to ``model.train()``.

MLflow rules (mlflow-tracking rules):
- Experiment must be under "apcl/" prefix.
- Log the 6 required params (plus git_commit, eval_protocol) BEFORE training starts.
- Artifacts: best.pt, eval_results.json (per-class AP), the config file.
- source="fixture" is only accepted for ``apcl/.../smoke-*`` experiments.

With $APCL_CHECKPOINTS set (src/common/checkpoints.py) every epoch is kept there, and a training that finds its own
checkpoint goes on from it. The time in ``train_duration_s`` is then that of the last part only.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml

from src.common.checkpoints import Checkpoints, key_of
from src.common.val_stats import ARTIFACT as VAL_STATS_ARTIFACT
from src.common.val_stats import ValStatsRecorder
from src.perception.detection.latency import log_latency
from src.platform.tracking.mlflow_helpers import (
    _hardware_string,
    hash_config_file,
    log_required_params,
    start_apcl_run,
    validate_source,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

EVAL_PROTOCOL = (
    "ultralytics-val mAP@0.5 and mAP@0.5:0.95 on split val (KITTI ImageSets/val.txt) "
    "— not official KITTI R40"
)

# Ultralytics train/val hyperparameters a config file (or extra_params) may set.
# Arguments the trainer controls itself (data, device, project, name, seed,
# deterministic, exist_ok, verbose, pretrained, model) are deliberately excluded.
_ALLOWED_TRAIN_KEYS = frozenset({
    # schedule / data loading
    "epochs", "time", "patience", "batch", "imgsz", "cache", "workers", "save", "save_period",
    "rect", "cos_lr", "close_mosaic", "amp", "fraction", "profile", "freeze",
    "single_cls", "multi_scale", "val", "plots", "nbs", "overlap_mask", "mask_ratio", "dropout",
    # optimizer
    "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum",
    "warmup_bias_lr",
    # loss gains
    "box", "cls", "dfl", "pose", "kobj", "label_smoothing",
    # augmentation
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
    "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "copy_paste_mode",
    "auto_augment", "erasing", "crop_fraction",
    # validation
    "iou", "conf", "max_det", "half", "dnn",
})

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
    best_weights: Path
    metrics: dict[str, float]
    cuda_used: bool
    duration_s: float


def _git_commit() -> str:
    """$APCL_GIT_COMMIT (set in the training image, which has no .git), else HEAD of the checkout."""
    if commit := os.getenv("APCL_GIT_COMMIT"):
        return commit
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True,
            text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 — provenance is best-effort, never fatal
        return "unknown"


def _check_keys(params: dict[str, Any], origin: str) -> None:
    for key in params:
        if key not in _ALLOWED_TRAIN_KEYS:
            raise ValueError(
                f"Unknown or trainer-controlled train hyperparameter {key!r} in {origin}. "
                f"Allowed keys: {sorted(_ALLOWED_TRAIN_KEYS)}"
            )
    if "fraction" in params and params["fraction"] != 1.0:
        raise ValueError(
            f"'fraction' must be 1.0 (got {params['fraction']!r} in {origin}): it changes the "
            "training data without changing split_hash."
        )


def _apply_hardware_caps(
    cfg: dict[str, Any], profile_cfg: dict[str, Any], cuda_available: bool, profile: str
) -> dict[str, Any]:
    """Re-apply resource caps after config/extra_params were merged. ``profile_cfg`` is the
    effective profile default (already CPU-adjusted); values may go below it, never above."""
    out = dict(cfg)
    for key in ("batch", "workers"):
        if out[key] > profile_cfg[key]:
            logger.warning("%s=%s exceeds the %s profile cap; capped to %s",
                           key, out[key], profile, profile_cfg[key])
            out[key] = profile_cfg[key]
    if out.get("cache") and (not cuda_available or profile == "local-dev"):
        logger.warning("cache=%r disabled on %s (RAM constraint)", out["cache"],
                       "CPU" if not cuda_available else "local-dev")
        out["cache"] = False
    return out


def _load_config(config_path: str | Path, model_name: str) -> dict[str, Any]:
    raw = yaml.safe_load(Path(config_path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: config must be a YAML mapping")
    raw = dict(raw)
    cfg_model = raw.pop("model", None)
    if cfg_model is not None and cfg_model != model_name:
        raise ValueError(
            f"Config {config_path} is for model {cfg_model!r} but trainer model_name is "
            f"{model_name!r}; use the matching config."
        )
    _check_keys(raw, str(config_path))
    return raw


def log_val_stats(recorder: ValStatsRecorder) -> None:
    """Artifact ``val_stats.npz`` of the active run; the promotion gate resamples it."""
    if recorder.stats is None:
        logger.warning("no per-image validation results: the promotion gate will refuse this run")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / VAL_STATS_ARTIFACT
        recorder.stats.save(path)
        mlflow.log_artifact(str(path))


def describe_hardware(cuda: bool) -> str:
    """The ``hardware`` param. The helper's default names the GPU, which would misdescribe a CPU run."""
    base = _hardware_string()
    if cuda:
        return f"{base}, device=cuda:0 ({torch.cuda.get_device_name(0)})"
    return base.replace(os.getenv("APCL_GPU_NAME", "RTX 4060 8GB VRAM"), "CPU-only") + ", device=cpu (CUDA unavailable)"


@contextmanager
def _ultralytics_mlflow_off() -> Iterator[None]:
    """Disable Ultralytics' own MLflow callback while training; APCL logs the run itself.

    The callback (ultralytics 8.4.x reads SETTINGS per trainer) would otherwise try to
    re-log params into our run and upload extra files. In-memory only (never persisted); restored afterwards.
    """
    try:
        from ultralytics.utils import SETTINGS
    except ImportError:  # e.g. test doubles without ultralytics.utils
        yield
        return
    previous = dict.get(SETTINGS, "mlflow")
    # dict.__setitem__ bypasses SettingsManager/JSONDict._save: in memory only, nothing written to disk.
    dict.__setitem__(SETTINGS, "mlflow", False)
    try:
        yield
    finally:
        dict.__setitem__(SETTINGS, "mlflow", previous)


def _keep_epochs(checkpoints: Checkpoints) -> Any:
    """Callback for ``on_model_save``. The last epoch is left out: Ultralytics cannot go on from a finished training."""

    def keep(trainer: Any) -> None:
        done = trainer.epoch + 1
        if done >= trainer.epochs:
            return
        try:
            checkpoints.save(done, [p for p in (Path(trainer.last), Path(trainer.best)) if p.exists()])
        except OSError:  # e.g. a full disk; the training itself is fine
            logger.exception("the checkpoint of epoch %d was not kept", done)

    return keep


def _mean(x: Any) -> float:
    return float(np.mean(x))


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
        *,
        pretrained: bool = True,
        source: str = "real",
        project_dir: str | Path = "runs/detect",
        hardware: str | None = None,
        val_split_hash: str | None = None,
        weights: str | Path | None = None,
        tags: dict[str, str] | None = None,
        data_params: dict[str, str] | None = None,
        latency_images: Sequence[Path] | None = None,
        eval_protocol: str = EVAL_PROTOCOL,
        dataset: str = "kitti",
    ) -> TrainResult:
        """``data_params``: extra MLflow params that identify the training data (label hashes).
        ``latency_images``: measure the time per frame of the best weights on these images (needs CUDA).
        ``eval_protocol``: what the logged scores were measured on, when it is not the official val split.
        ``dataset``: the one that ``split_hash`` describes."""
        # Fail fast, before any MLflow run exists.
        validate_source(source, experiment_name)
        if source == "real" and not val_split_hash:
            raise ValueError(
                "val_split_hash is required for source='real' runs "
                "(adapter.compute_split_hash('val')); it identifies the evaluation data."
            )
        project_dir = Path(project_dir).resolve()  # Ultralytics treats relative projects as under runs_dir
        weights_sha256: str | None = None
        if weights is not None:
            weights = Path(weights).expanduser().resolve()
            if not weights.is_file():
                raise FileNotFoundError(f"weights override not found: {weights}")
            h = hashlib.sha256()
            with weights.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            weights_sha256 = h.hexdigest()
        file_cfg = _load_config(config_path, self.model_name)
        if extra_params:
            _check_keys(extra_params, "extra_params")

        from ultralytics import YOLO

        cuda_available = torch.cuda.is_available()
        if not cuda_available:
            logger.warning(
                "torch.cuda.is_available() = False — training on CPU. "
                "Check the NVIDIA driver / CUDA build; training will be very slow."
            )
            device: int | str = "cpu"
        else:
            device = 0
        logger.info("Training device: %s", device)

        # precedence: profile defaults < config hyperparams < extra_params
        cfg = dict(_PROFILE_CONFIGS.get(self.profile, _PROFILE_CONFIGS["local-dev"]))
        if not cuda_available:
            cfg["batch"] = max(1, cfg["batch"] // 2)  # halve batch for CPU RAM
            cfg["cache"] = False
        profile_cfg = dict(cfg)
        cfg.update(file_cfg)
        if extra_params:
            cfg.update(extra_params)
        cfg = _apply_hardware_caps(cfg, profile_cfg, cuda_available, self.profile)

        if weights is not None:
            weights_arg = str(weights)  # exact local file: Ultralytics must not auto-download
        else:
            weights_arg = f"{self.model_name}.pt" if pretrained else f"{self.model_name}.yaml"
        hardware_str = describe_hardware(cuda_available) if hardware is None else hardware

        checkpoints = Checkpoints.from_env(key_of({
            "model": self.model_name, "run": run_name, "seed": seed, "weights": weights_sha256 or weights_arg, "settings": cfg,
            "train": split_hash, "val": val_split_hash, "data": data_params,
        }))
        weights_dir = project_dir / run_name / "weights"
        resumed = checkpoints.restore(weights_dir) if checkpoints else 0
        if resumed:
            logger.warning("going on after epoch %d", resumed)
            tags = {**(tags or {}), "resumed_from_epoch": str(resumed)}

        with start_apcl_run(
            experiment_name, run_name,
            track="A", dataset=dataset, split="train", source=source, tags=tags,
        ) as run:
            log_required_params(
                split_hash=split_hash,
                seed=seed,
                dataset_id=dataset,
                profile=self.profile,
                model_config_hash=hash_config_file(config_path),
                hardware=hardware_str,
            )
            mlflow.log_params({
                "model": self.model_name,
                "weights": Path(weights_arg).name,
                **({"weights_sha256": weights_sha256} if weights_sha256 else {}),
                "git_commit": _git_commit(),
                "eval_protocol": eval_protocol,
                **({"val_split_hash": val_split_hash} if val_split_hash else {}),
                "device": str(device),
                "cuda": cuda_available,
                **(data_params or {}),
                **{f"train_{k}": v for k, v in cfg.items()},
            })
            mlflow.log_artifact(str(config_path))

            model = YOLO(str(weights_dir / "last.pt") if resumed else weights_arg)
            recorder = ValStatsRecorder()
            model.add_callback("on_val_batch_end", recorder)
            if checkpoints:
                model.add_callback("on_model_save", _keep_epochs(checkpoints))
            t0 = time.monotonic()
            with _ultralytics_mlflow_off():
                results = model.train(
                    **cfg,
                    data=str(dataset_yaml),
                    device=device,
                    seed=seed,
                    deterministic=True,
                    project=str(project_dir),
                    name=run_name,
                    exist_ok=True,
                    verbose=False,
                    **({"resume": True} if resumed else {}),
                )
            duration_s = time.monotonic() - t0

            # Ultralytics ships its own MLflow callback that may end/replace the active run.
            active = mlflow.active_run()
            if active is None or active.info.run_id != run.info.run_id:
                raise RuntimeError(
                    "The active MLflow run changed during model.train() (Ultralytics' built-in "
                    "MLflow callback?); metrics and artifacts would not reach the APCL run."
                )

            metrics = self._extract_metrics(results)
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.log_metric("train_duration_s", duration_s)
            mlflow.log_dict(
                self._eval_results(
                    results, self.model_name, val_split_hash, split_hash, seed, metrics, eval_protocol
                ),
                "eval_results.json",
            )

            trainer_obj = getattr(model, "trainer", None)
            real_dir = getattr(trainer_obj, "save_dir", None) or getattr(results, "save_dir", None)
            if real_dir is None:
                raise RuntimeError("Cannot determine the Ultralytics save_dir (no trainer.save_dir/results.save_dir).")
            save_dir = Path(real_dir)
            best_weights = save_dir / "weights" / "best.pt"
            if not best_weights.exists():
                raise RuntimeError(
                    f"best.pt not found in {save_dir}; a weights artifact is required (mlflow-tracking rules)."
                )
            mlflow.log_artifact(str(best_weights))
            log_val_stats(recorder)
            if latency_images and cuda_available:
                try:
                    log_latency(best_weights, latency_images, cfg["imgsz"])
                except Exception:  # noqa: BLE001 - keep the finished training; the promotion gate refuses it until measured
                    logger.exception("latency not measured; run scripts/measure_latency.py --run %s", run.info.run_id)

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
        """Only metrics actually reported by Ultralytics; absent ones are omitted."""
        rd = getattr(results, "results_dict", {}) or {}
        mapping = {
            "mAP50": "metrics/mAP50(B)",
            "mAP50_95": "metrics/mAP50-95(B)",
            "precision": "metrics/precision(B)",
            "recall": "metrics/recall(B)",
            "box_loss": "train/box_loss",
            "cls_loss": "train/cls_loss",
        }
        return {name: float(rd[key]) for name, key in mapping.items() if key in rd}

    @staticmethod
    def _eval_results(
        results: Any, model_name: str, val_split_hash: str | None, train_split_hash: str,
        seed: int, metrics: dict[str, float], eval_protocol: str = EVAL_PROTOCOL,
    ) -> dict[str, Any]:
        per_class: dict[str, dict[str, float]] = {}
        box = getattr(results, "box", None)
        names = getattr(results, "names", None) or {}
        if box is not None:
            # Only classes present in the val set appear in ap_class_index.
            for pos, cls_idx in enumerate(box.ap_class_index):
                name = names.get(int(cls_idx), str(int(cls_idx)))
                per_class[name] = {
                    "ap50": _mean(box.ap50[pos]),
                    "ap50_95": _mean(box.ap[pos]),
                }
        return {
            "model": model_name,
            "split": "val",
            "split_hash": val_split_hash,
            "train_split_hash": train_split_hash,
            "protocol": eval_protocol,
            "seed": seed,
            "metrics": metrics,
            "per_class": per_class,
        }
