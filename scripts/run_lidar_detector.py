#!/usr/bin/env python
"""3D detector: read LiDAR scans announced on Kafka from the object store, write the objects found in them.

    set -a; . ./.env; set +a
    python scripts/run_lidar_detector.py --rig configs/fusion/<vehicle>.yaml --run <MLflow run> --metrics-port 9106

The model comes from an MLflow run of scripts/train_det3d.py. It must fit the LiDAR: one that was trained with the intensity
of the KITTI sensor finds nothing in scans whose intensity means something else.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.perception.detection.pointpillars import PointPillars, ego_boxes  # noqa: E402
from src.platform.fusion.lidar import INPUT, LidarService, read_from  # noqa: E402
from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.ingestion.kafka_consumer import SensorConsumer  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.storage.minio_client import get_client  # noqa: E402
from src.platform.tracking.mlflow_helpers import resolve_tracking_uri  # noqa: E402

MAX_AGE_S = 0.5  # far too late for live fusion, which waits about 0.15 s; leaves room for clocks that differ a little
# The 0.1 in the model's config is for scoring: live, nearly all its persons would be false. On the official val split of KITTI
# 0.45 is close to the best F1 of all three classes (Car 0.88, Pedestrian 0.63, Cyclist 0.68, for run fc7c5a62). For
# 0abf91d2 (without intensity) F1 is a little better at 0.50 to 0.55 (Pedestrian 0.58 instead of 0.56), but there it finds
# fewer persons (51 to 57 % instead of 62 %). Measure it again for another model.
MIN_CONFIDENCE = 0.45
WEAK_CONFIDENCE = 0.1  # for a vehicle with camera_check: live fusion decides then, with the camera
WEIGHTS, CONFIG = "weights/weights.pth", "pointpillar_apcl.yaml"


def load_model(run_id: str, device: str) -> PointPillars:
    mlflow.set_tracking_uri(resolve_tracking_uri())
    with tempfile.TemporaryDirectory() as tmp:
        weights, config = (mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=a, dst_path=tmp) for a in (WEIGHTS, CONFIG))
        return PointPillars.load(Path(weights), Path(config), device)


def min_confidence(rig: Rig) -> float:
    return WEAK_CONFIDENCE if rig.camera_check else MIN_CONFIDENCE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", type=Path, required=True, help="the vehicle, a file in configs/fusion")
    ap.add_argument("--run", required=True, help="MLflow run of the 3D detector")
    ap.add_argument("--min-confidence", type=float, default=None,
                    help=f"objects below it are left out; default {MIN_CONFIDENCE}, or {WEAK_CONFIDENCE} if the vehicle has camera_check: "
                         "live fusion then applies its own thresholds, so a higher value here only hides weak persons from it")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--group", default="apcl-lidar-detector", help="Kafka consumer group")
    ap.add_argument("--metrics-port", type=int, default=None, help="Prometheus metrics on this port of 127.0.0.1")
    args = ap.parse_args(argv)
    if args.min_confidence is not None and not 0 < args.min_confidence < 1:  # above 1 nothing would be found, and that looks like a free road
        ap.error("--min-confidence must be between 0 and 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logging.warning("no GPU: the detector may be slower than the LiDAR")
    rig, model = Rig.load(args.rig), load_model(args.run, device)
    model.min_score = args.min_confidence or min_confidence(rig)
    camera, names = rig.to_camera(), {n: n for n in model.names}
    model.detect(np.zeros((1, 4), dtype=np.float32))  # the first call on a GPU is slow
    producer = SensorProducer(args.bootstrap, role="detector")
    service = LidarService(
        producer, lambda points: ego_boxes(model, points, camera, names, rig.road_z), read_from(get_client("reader")),
        position=rig.lidar.position, model="pointpillars", model_version=args.run,
    )
    if args.metrics_port is not None:
        from prometheus_client import start_http_server

        start_http_server(args.metrics_port, addr="127.0.0.1", registry=service.metrics.registry)

    stopping = threading.Event()  # looked at between two scans
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stopping.set())
    consumer = SensorConsumer(group_id=args.group, topics=[INPUT], role="detector", bootstrap_servers=args.bootstrap, max_age_s=MAX_AGE_S)
    items, skipped = consumer.messages(), 0
    logging.info("ready on %s", device)
    try:
        for item in items:
            if consumer.connected:
                service.metrics.kafka_contact.set_to_current_time()
            if item is not None:
                service.handle(*item)
            elif consumer.skipped > skipped:
                service.metrics.scans.labels(status="skipped").inc(consumer.skipped - skipped)
                skipped = consumer.skipped
            if stopping.is_set():
                logging.info("stopping")
                break
    finally:
        producer.flush()
        items.close()  # leaves the consumer group
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
