#!/usr/bin/env python
"""Evaluate the weights of an earlier training run on the KITTI val split (3DOP), as a separate MLflow run.

    set -a; . ./.env; set +a
    python scripts/eval_detection.py --run <training run id> --yolo-out <yolo dataset dir>

Use it when the val labels changed after a model was trained: the run records the hash of the labels it used
(``val_labels_sha256``). The settings come from the training run, so the result can be compared with the
validation at the end of a training.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.train_detection import UsageError, ensure_dataset, labels_sha256, split_hashes  # noqa: E402
from src.common.val_stats import ValStatsRecorder  # noqa: E402
from src.perception.detection.trainer import (  # noqa: E402
    EVAL_PROTOCOL,
    YOLOTrainer,
    _git_commit,
    _ultralytics_mlflow_off,
    describe_hardware,
    log_val_stats,
)
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)

EXPERIMENT = "apcl/track-a/kitti-detection-eval"
PROFILE = "local-gpu"  # the full split

logger = logging.getLogger(__name__)


def val_settings(params: dict[str, str]) -> dict[str, Any]:
    """The settings of the validation at the end of the training run with these MLflow params."""
    try:
        return {
            "conf": float(params["train_conf"]),
            "iou": float(params["train_iou"]),
            "max_det": int(params["train_max_det"]),
            "imgsz": int(params["train_imgsz"]),
            "batch": 2 * int(params["train_batch"]),  # what the Ultralytics trainer uses for validation
        }
    except KeyError as e:
        raise UsageError(f"the training run has no param {e}; its validation settings are unknown") from None


def check_source(source: Any, val_hash: str) -> None:
    """Refuse a run that was not trained on real KITTI data with this val split."""
    run_id, params = source.info.run_id, source.data.params
    if source.data.tags.get("source") != "real" or params.get("dataset_id") != "kitti":
        raise UsageError(f"run {run_id} was not trained on real KITTI data")
    if params.get("val_split_hash") != val_hash:
        raise UsageError(f"run {run_id} has val split {params.get('val_split_hash')}, this dataset has {val_hash}")


def config_name(run_id: str) -> str:
    """The config file of the training run; the trainer logs it under its own file name."""
    names = [a.path for a in mlflow.artifacts.list_artifacts(run_id=run_id) if a.path.endswith((".yaml", ".yml"))]
    if len(names) != 1:
        raise UsageError(f"run {run_id} must have one config file, found {names}")
    return names[0]


def validate(weights: Path, dataset_yaml: Path, settings: dict[str, Any], recorder: ValStatsRecorder) -> Any:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    model.add_callback("on_val_batch_end", recorder)
    with tempfile.TemporaryDirectory() as tmp, _ultralytics_mlflow_off():
        return model.val(
            data=str(dataset_yaml), **settings, workers=4, plots=False, verbose=False,
            device=0 if torch.cuda.is_available() else "cpu", project=tmp, name="val",
        )


def evaluate(run_id: str, kitti_root: Path, yolo_out: Path, experiment: str = EXPERIMENT) -> tuple[str, dict[str, float]]:
    """-> (id of the evaluation run, metrics)"""
    mlflow.set_tracking_uri(resolve_tracking_uri())
    source = mlflow.get_run(run_id)
    params = source.data.params
    train_hash, val_hash, counts = split_hashes(kitti_root, PROFILE)
    check_source(source, val_hash)
    settings = val_settings(params)
    dataset_yaml, _ = ensure_dataset(kitti_root, yolo_out, PROFILE, train_hash, val_hash, counts)
    model_name, seed = params["model"], int(params["seed"])
    cuda = torch.cuda.is_available()
    if not cuda:
        logger.warning("torch.cuda.is_available() = False: evaluating on CPU, this is slow")
    with tempfile.TemporaryDirectory() as tmp:
        def artifact(name: str) -> Path:
            return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=tmp))

        weights, config = artifact("best.pt"), artifact(config_name(run_id))
        with start_apcl_run(
            experiment, f"eval-{model_name}-seed{seed}", track="A", dataset="kitti", split="val", source="real",
            tags={"evaluated_run": run_id},
        ) as run:
            log_required_params(
                split_hash=val_hash, seed=seed, dataset_id="kitti", profile=PROFILE,
                model_config_hash=hash_config_file(config), hardware=describe_hardware(cuda),
            )
            mlflow.log_params({
                "model": model_name,
                "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "val_labels_sha256": labels_sha256(yolo_out, "val"),
                "eval_protocol": EVAL_PROTOCOL,
                "git_commit": _git_commit(),
                "cuda": cuda,
                **{f"val_{k}": v for k, v in settings.items()},
            })
            mlflow.log_artifact(str(config))
            mlflow.log_artifact(str(weights))
            recorder = ValStatsRecorder()
            results = validate(weights, dataset_yaml, settings, recorder)
            metrics = YOLOTrainer._extract_metrics(results)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(
                YOLOTrainer._eval_results(results, model_name, val_hash, params["split_hash"], seed, metrics),
                "eval_results.json",
            )
            log_val_stats(recorder)
            return run.info.run_id, metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", nargs="+", required=True, help="training run ids (artifact best.pt)")
    ap.add_argument("--yolo-out", required=True, type=Path)
    ap.add_argument("--kitti-root", default=None)
    ap.add_argument("--experiment", default=EXPERIMENT)
    args = ap.parse_args(argv)
    try:
        kitti_root = resolve_dataset_root("kitti", args.kitti_root)
        for source in args.run:
            run_id, m = evaluate(source, kitti_root, args.yolo_out.expanduser(), args.experiment)
            print(f"{source}: eval_run={run_id} mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f}", flush=True)
    except (UsageError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
