#!/usr/bin/env python
"""Live fusion: read camera boxes, LiDAR boxes and the vehicle state from Kafka, write tracked objects with their risk.

    python scripts/run_live_fusion.py --rig configs/fusion/carla_ego.yaml --metrics-port 9105
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.fusion.service import INPUTS, FusionService  # noqa: E402
from src.platform.ingestion.kafka_consumer import SensorConsumer  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", type=Path, required=True, help="the vehicle, a file in configs/fusion")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--group", default="apcl-live-fusion", help="Kafka consumer group")
    ap.add_argument("--metrics-port", type=int, default=None, help="Prometheus metrics on this port")
    ap.add_argument("--metrics-address", default="127.0.0.1")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    rig = Rig.load(args.rig)
    producer = SensorProducer(args.bootstrap, role="fusion")
    service = FusionService(producer, rig.to_camera(), rig.classes, frame=rig.frame, config=rig.live_config())
    if args.metrics_port is not None:
        from prometheus_client import start_http_server

        start_http_server(args.metrics_port, addr=args.metrics_address, registry=service.metrics.registry)

    stopping = threading.Event()  # looked at between two messages, so that no message is cut in half
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stopping.set())
    consumer = SensorConsumer(group_id=args.group, topics=list(INPUTS), role="fusion", bootstrap_servers=args.bootstrap)
    items = consumer.messages()
    try:
        for item in items:
            if consumer.connected:
                service.metrics.kafka_contact.set_to_current_time()
            if item is not None:
                service.handle(*item)
            service.close_idle()
            if stopping.is_set():
                logging.info("stopping")
                break
    finally:
        service.close_idle(everything=True)
        producer.flush()
        items.close()  # leaves the consumer group
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
