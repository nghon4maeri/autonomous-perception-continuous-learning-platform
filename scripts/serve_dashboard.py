#!/usr/bin/env python
"""Show the state of the platform in the browser: the frames, the promotion gate, the splits and the pictures to learn from.

    (cd dashboard && npm ci --ignore-scripts && npm run build)      # once, and after a change of the page
    set -a; . ./.env; set +a
    python scripts/serve_dashboard.py [--bdd100k-labels <keyframes.json.gz>] [--onnx <best.onnx>]     # http://localhost:8090

It only reads: MLflow through the login in .env, and the datasets below $APCL_DATA_ROOT. With --onnx the frame screen also shows
what that model finds, computed on the CPU. There is no login, so it listens on this machine only.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.perception.detection.data_adapter import KITTI_TO_YOLO, YOLO_CLASSES  # noqa: E402
from src.platform.dashboard.app import create_app  # noqa: E402
from src.platform.dashboard.sources import Datasets, Experiments  # noqa: E402
from src.platform.tracking.mlflow_helpers import resolve_tracking_uri  # noqa: E402

TEACHER_SETTINGS = REPO_ROOT / "configs" / "training" / "teacher.yaml"
PAGE = REPO_ROOT / "dashboard" / "dist"


def mlflow_experiments(uri: str) -> Experiments:
    # An MLflow that is down must not hold the page for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    import mlflow

    mlflow.set_tracking_uri(uri)

    def content(run_id: str, name: str) -> bytes:
        return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name)).read_bytes()

    def load_dict(run_id: str, name: str) -> dict:
        return json.loads(content(run_id, name))

    def load_arrays(run_id: str, name: str) -> dict:
        with np.load(io.BytesIO(content(run_id, name)), allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        return arrays | {"row": {n: i for i, n in enumerate(arrays["names"].tolist())}}

    return Experiments(mlflow.MlflowClient(), load_dict, load_arrays, yaml.safe_load(TEACHER_SETTINGS.read_text()))


def detector(onnx: Path):
    """picture -> detections, with the code of the gateway"""
    import cv2

    from scripts.serve_gateway import build_predictor

    predict, _ = build_predictor(onnx)
    return lambda path: predict(cv2.imread(str(path)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--data-root", type=Path, default=os.getenv("APCL_DATA_ROOT"))
    ap.add_argument("--bdd100k-labels", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    args = ap.parse_args(argv)
    if not args.data_root or not Path(args.data_root).is_dir():
        print("error: set APCL_DATA_ROOT or --data-root to the folder of the datasets", file=sys.stderr)
        return 2
    for path in (args.bdd100k_labels, args.onnx):
        if path and not path.is_file():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
    page = PAGE if (PAGE / "index.html").is_file() else None
    if page is None:
        print("The page is not built (see --help): only the API answers.", file=sys.stderr)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    learned = {kitti: YOLO_CLASSES[i] for kitti, i in KITTI_TO_YOLO.items() if i is not None}
    datasets = Datasets(Path(args.data_root), args.bdd100k_labels, detector(args.onnx) if args.onnx else None, learned)
    app = create_app(datasets, mlflow_experiments(resolve_tracking_uri()), page)
    print(f"http://localhost:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
