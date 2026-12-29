#!/usr/bin/env python
"""Camera detector: read pictures announced on Kafka from the object store, have the model on KServe find the objects in them.

    set -a; . ./.env; set +a
    python scripts/run_camera_detector.py --isvc-url http://<predictor>/v2/models/yolo11n/infer --model-version <MLflow run>

The results go to apcl.inference.results, where live fusion reads them, and one log per picture to apcl.inference.logs. Several
of these programs share the work: Kafka gives each of them some of the vehicles.

Pictures older than --max-age-s are skipped, because a vehicle has no use for them. So is a picture for which the model or the store
does not answer, and one that still waits when the next one of its camera comes. With 0 every picture is taken, e.g. to work
through a recorded drive: the program then waits for the model and the store. After a few minutes it gives up with an error, and
continues with the same picture when it is started again.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.perception.detection.remote import build_remote_predictor  # noqa: E402
from src.platform.ingestion.kafka_consumer import SensorConsumer  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.serving.camera_stream import INPUT, CameraService, Lanes, read_from  # noqa: E402
from src.platform.serving.kserve import ModelUnavailable  # noqa: E402
from src.platform.storage.minio_client import get_client  # noqa: E402

GROUP = "apcl-camera-detector"
GIVE_UP_S = 240  # below max.poll.interval.ms of the consumer, after which Kafka gives the picture to another reader


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--isvc-url", required=True, help="http://<predictor>/v2/models/<name>/infer")
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--model-version", required=True, help="MLflow run of the served weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-age-s", type=float, default=1.0, help="older pictures are skipped; 0: none is")
    ap.add_argument("--parallel", type=int, default=4, help="vehicles at the same time; with --max-age-s 0 always one")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--group", default=GROUP, help="Kafka consumer group")
    ap.add_argument("--metrics-port", type=int, default=None, help="Prometheus metrics on this port")
    ap.add_argument("--metrics-address", default="127.0.0.1")
    args = ap.parse_args(argv)
    if args.max_age_s < 0:
        ap.error("--max-age-s must not be negative")
    if args.parallel < 1:
        ap.error("--parallel must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    every = args.max_age_s == 0
    detect, _ = build_remote_predictor(args.isvc_url, args.imgsz)
    producer = SensorProducer(args.bootstrap, role="camera")
    service = CameraService(producer, detect, read_from(get_client("reader")), model=args.model,
                            model_version=args.model_version, tried_again=every)
    if args.metrics_port is not None:
        from prometheus_client import start_http_server

        start_http_server(args.metrics_port, addr=args.metrics_address, registry=service.metrics.registry)

    stopping = threading.Event()  # looked at between two pictures
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stopping.set())
    try:
        detect(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8))  # a model with other classes ends the program here
    except ModelUnavailable as exc:
        logging.warning("the model does not answer yet: %s", exc)
    # With an age limit only the present counts. Without one, a new group starts with the oldest picture that Kafka still has.
    consumer = SensorConsumer(
        group_id=args.group, topics=[INPUT], role="camera", bootstrap_servers=args.bootstrap, max_age_s=args.max_age_s or None,
        auto_offset_reset="earliest" if every else "latest", keep_until_done=every,
    )

    def work_until_done(item: tuple[str, dict]) -> bool:
        """-> False: given up, or told to stop"""
        start, wait = time.monotonic(), 1.0
        while service.handle(*item) == "unavailable":
            if time.monotonic() - start + wait > GIVE_UP_S or stopping.wait(wait):
                return False
            wait = min(2 * wait, 15.0)
        return True

    lanes = None if every else Lanes(service.handle, service.metrics.pictures.labels(status="skipped").inc, args.parallel)
    items, skipped = consumer.messages(), 0
    logging.info("ready")
    try:
        for item in items:
            if consumer.connected:
                service.metrics.kafka_contact.set_to_current_time()
            if stopping.is_set():  # after the consumer has noted that the last picture is done
                logging.info("stopping")
                break
            service.count_undelivered()
            if item is not None and lanes:
                lanes.add(*item)
            elif item is not None:
                if not work_until_done(item):
                    if stopping.is_set():
                        break
                    logging.error("no answer for %d s: giving up", GIVE_UP_S)
                    return 1
            elif consumer.skipped > skipped:
                service.metrics.pictures.labels(status="skipped").inc(consumer.skipped - skipped)
                skipped = consumer.skipped
    finally:
        if lanes:
            lanes.close()
        producer.flush()
        service.count_undelivered()
        items.close()  # leaves the consumer group
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
