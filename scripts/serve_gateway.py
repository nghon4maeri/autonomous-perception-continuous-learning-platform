#!/usr/bin/env python
"""Run the serving gateway with a local ONNX detector (task 3.3, before KServe exists).

Wires ``InferencePublisher`` (perception: letterbox, ONNX Runtime, postprocess) as the
gateway's predictor; the gateway itself (``src/platform/serving/gateway.py``) never imports
perception. Logs go to Kafka through a bounded queue; Kafka being down never fails a request.

ONNX Runtime providers: CUDA EP if the installed onnxruntime has it, else CPU. The ``apcl``
env currently ships the CPU-only ``onnxruntime`` (CUDA EP needs ``onnxruntime-gpu``).

Usage:
  python scripts/serve_gateway.py --onnx <best.onnx> --model yolo11n \\
      --model-version <mlflow run id> [--port 8080] [--bootstrap localhost:9092]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.detection.inference_publisher import InferencePublisher  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.observability.metrics import InferenceMetrics  # noqa: E402
from src.platform.serving.gateway import LogQueue, create_app  # noqa: E402

logger = logging.getLogger("serve_gateway")


class _NoPublish:
    """InferencePublisher needs a producer; the gateway publishes itself, so this one refuses."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"serve_gateway predictor must not publish (called {name})")


def build_predictor(onnx: Path, imgsz: int = 640, conf: float | None = None):
    """``(predict(img_bgr) -> list[Detection], publisher)``; the session loads lazily."""
    kw = {} if conf is None else {"conf": conf}
    publisher = InferencePublisher(onnx_path=onnx, producer=_NoPublish(), imgsz=imgsz, **kw)

    def predict(img):
        return publisher.infer(None, img)  # infer() does not use the frame

    return predict, publisher


def build_app(
    *, onnx: Path, model: str, model_version: str, imgsz: int = 640,
    bootstrap: str = "localhost:9092", kafka_client: Any = None, queue_size: int = 10_000,
    start_worker: bool = True,
):
    predict, publisher = build_predictor(onnx, imgsz)
    metrics = InferenceMetrics()
    producer = SensorProducer(bootstrap_servers=bootstrap, client=kafka_client)
    log_queue = LogQueue(producer, maxsize=queue_size, metrics=metrics)
    app = create_app(
        predict, log_queue=log_queue, metrics=metrics, model=model, model_version=model_version,
        start_worker=start_worker,
    )
    return app, publisher


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--model", default="yolo11n")
    p.add_argument("--model-version", default="unversioned",
                   help="registry version or MLflow run id of the served weights")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    p.add_argument("--queue-size", type=int, default=10_000)
    args = p.parse_args(argv)
    if not args.onnx.is_file():
        print(f"error: ONNX model not found: {args.onnx}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    app, publisher = build_app(
        onnx=args.onnx, model=args.model, model_version=args.model_version, imgsz=args.imgsz,
        bootstrap=args.bootstrap, queue_size=args.queue_size,
    )
    publisher._ensure_session()  # load + class-count check before accepting traffic
    logger.info("ONNX providers: %s", publisher._sess.get_providers())
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
