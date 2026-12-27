#!/usr/bin/env python
"""Run the serving gateway with a local ONNX detector (task 3.3, before KServe exists).

Wires ``InferencePublisher`` (perception: letterbox, ONNX Runtime, postprocess) as the
gateway's predictor; the gateway itself (``src/platform/serving/gateway.py``) never imports
perception. Logs go to Kafka through a bounded queue; Kafka being down never fails a request.

ONNX Runtime providers: CUDA EP if the installed onnxruntime has it, else CPU. The ``apcl``
env currently ships the CPU-only ``onnxruntime`` (CUDA EP needs ``onnxruntime-gpu``).

Access: the token of ``APCL_GATEWAY_TOKEN`` / ``APCL_GATEWAY_TOKEN_FILE`` is required on every
path but /healthz and /metrics. Without one the gateway starts only on a loopback ``--host`` with
no trusted proxy. The rate limit is per client address and per process (``--rate-limit 0`` = off).
``X-Forwarded-For`` is ignored unless the peer is listed in ``--forwarded-allow-ips``.

Usage:
  python scripts/serve_gateway.py --onnx <best.onnx> --model yolo11n \\
      --model-version <mlflow run id> [--port 8080] [--bootstrap localhost:9092]
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.detection.inference_publisher import InferencePublisher  # noqa: E402
from src.platform.ingestion.kafka_login import password_name  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.observability.metrics import InferenceMetrics  # noqa: E402
from src.platform.serving.auth import RateLimiter, load_token  # noqa: E402
from src.platform.serving.gateway import MAX_IMAGE_BYTES, LogQueue, create_app  # noqa: E402

logger = logging.getLogger("serve_gateway")


class _NoPublish:
    """InferencePublisher needs a producer; the gateway publishes itself, so this one refuses."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"serve_gateway predictor must not publish (called {name})")


def build_predictor(onnx: Path, imgsz: int = 640, conf: float | None = None, threads: int | None = None):
    """``(predict(img_bgr) -> list[Detection], publisher)``; the session loads lazily."""
    kw = {} if conf is None else {"conf": conf}
    publisher = InferencePublisher(onnx_path=onnx, producer=_NoPublish(), imgsz=imgsz, threads=threads, **kw)

    def predict(img):
        return publisher.infer(None, img)  # infer() does not use the frame

    return predict, publisher


class _NoKafka:
    """Refuses each message, so that the gateway counts it as dropped."""

    def produce(self, **_: Any) -> None:
        raise ConnectionError("no Kafka login")

    def poll(self, _: float) -> int:
        return 0

    def flush(self, _: float = 0) -> int:
        return 0


def build_app(
    *, onnx: Path, model: str, model_version: str, imgsz: int = 640,
    bootstrap: str = "localhost:9092", kafka_client: Any = None, queue_size: int = 10_000,
    start_worker: bool = True, token: str | None = None,
    rate_limiter: RateLimiter | None = None, threads: int | None = None,
):
    predict, publisher = build_predictor(onnx, imgsz, threads=threads)
    metrics = InferenceMetrics()
    if kafka_client is None and not os.getenv(password_name("gateway")):
        logger.warning("%s is not set: images are answered, but nothing is logged to Kafka", password_name("gateway"))
        kafka_client = _NoKafka()
    producer = SensorProducer(bootstrap_servers=bootstrap, client=kafka_client, role="gateway")
    log_queue = LogQueue(producer, maxsize=queue_size, metrics=metrics)
    app = create_app(
        predict, log_queue=log_queue, metrics=metrics, model=model, model_version=model_version,
        start_worker=start_worker, token=token, rate_limiter=rate_limiter,
    )
    return app, publisher


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--model", default="yolo11n")
    p.add_argument("--model-version", default="unversioned",
                   help="registry version or MLflow run id of the served weights")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--threads", type=int, default=os.getenv("APCL_GATEWAY_THREADS"),
                   help="CPU threads of the model; set it to the CPU limit of the container\n"
                        "(default: one per core of the machine)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    p.add_argument("--queue-size", type=int, default=10_000)
    p.add_argument("--rate-limit", type=float,
                   default=os.getenv("APCL_GATEWAY_RATE_LIMIT", "100"),
                   help="requests per second per client; 0 = no limit (default 100)")
    p.add_argument("--rate-burst", type=int,
                   default=os.getenv("APCL_GATEWAY_RATE_BURST", "200"))
    p.add_argument("--forwarded-allow-ips",
                   help="addresses of the reverse proxies whose X-Forwarded-For is believed")
    args = p.parse_args(argv)
    if args.threads is not None and args.threads < 1:
        p.error("--threads must be at least 1")
    try:
        token = load_token()
        limiter = RateLimiter(args.rate_limit, args.rate_burst) if args.rate_limit != 0 else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if token is None and (args.forwarded_allow_ips or not _is_loopback(args.host)):
        print("error: set APCL_GATEWAY_TOKEN or APCL_GATEWAY_TOKEN_FILE; without a token the "
              "gateway only serves a loopback --host with no proxy", file=sys.stderr)
        return 2
    if not args.onnx.is_file():
        print(f"error: ONNX model not found: {args.onnx}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    app, publisher = build_app(
        onnx=args.onnx, model=args.model, model_version=args.model_version, imgsz=args.imgsz,
        bootstrap=args.bootstrap, queue_size=args.queue_size, token=token, rate_limiter=limiter,
        threads=args.threads,
    )
    publisher._ensure_session()  # load + class-count check before accepting traffic
    logger.info("ONNX providers: %s", publisher._sess.get_providers())
    if token is None:
        logger.warning("no token configured: every local process can use the gateway")
    # uvicorn trusts X-Forwarded-For from 127.0.0.1 by default: a client could then pick its own
    # rate-limit key.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", ws_max_size=MAX_IMAGE_BYTES,
                proxy_headers=bool(args.forwarded_allow_ips),
                forwarded_allow_ips=args.forwarded_allow_ips)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
