#!/usr/bin/env python
"""Run the serving gateway: with the detector on KServe (--isvc-url), or with a local ONNX file (--onnx) where there is no cluster.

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
import time
import uuid
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.detection.inference_publisher import InferencePublisher  # noqa: E402
from src.perception.detection.remote import build_remote_predictor  # noqa: E402
from src.platform.ingestion.kafka_login import password_name  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.observability.metrics import InferenceMetrics  # noqa: E402
from src.platform.serving.auth import RateLimiter, load_token  # noqa: E402
from src.platform.serving.gateway import MAX_IMAGE_BYTES, ImageStore, LogQueue, create_app  # noqa: E402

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
    *, onnx: Path | None = None, isvc_url: str | None = None, parallel: int = 1, model: str, model_version: str, imgsz: int = 640,
    bootstrap: str = "localhost:9092", kafka_client: Any = None, queue_size: int = 10_000,
    start_worker: bool = True, token: str | None = None,
    rate_limiter: RateLimiter | None = None, threads: int | None = None,
    image_store: ImageStore | None = None, sample_rate: float = 0.0,
):
    if (onnx is None) == (isvc_url is None):
        raise ValueError("give either onnx or isvc_url")
    predict, backend = build_remote_predictor(isvc_url, imgsz) if isvc_url else build_predictor(onnx, imgsz, threads=threads)
    metrics = InferenceMetrics()
    if kafka_client is None and not os.getenv(password_name("gateway")):
        logger.warning("%s is not set: images are answered, but nothing is logged to Kafka", password_name("gateway"))
        kafka_client = _NoKafka()
    producer = SensorProducer(bootstrap_servers=bootstrap, client=kafka_client, role="gateway")
    log_queue = LogQueue(producer, maxsize=queue_size, metrics=metrics)
    app = create_app(
        predict, log_queue=log_queue, metrics=metrics, model=model, model_version=model_version,
        start_worker=start_worker, token=token, rate_limiter=rate_limiter, parallel=parallel,
        image_store=image_store, sample_rate=sample_rate,
    )
    return app, backend


MAX_KEPT_BYTES = 5 * 1024 * 1024
MAX_KEPT_PER_MINUTE = 60
MAX_KEPT_PER_DAY = 1024**3  # bytes
STORE_PAUSE_S = 60.0


def _now_utc() -> datetime:
    return datetime.now(UTC)


def raw_image_store(
    client: Any, clock: Callable[[], float] = time.monotonic, now_utc: Callable[[], datetime] = _now_utc
) -> ImageStore:
    """Keeps pictures in the Bronze bucket. The name holds nothing that a client sent, and is never used twice.

    Bronze keeps everything, and the pictures of failed requests are whatever a client sent: hence only PNG and JPEG up to
    ``MAX_KEPT_BYTES``, ``MAX_KEPT_PER_MINUTE`` and ``MAX_KEPT_PER_DAY``. The logs wait behind the uploads, so after an error there is a pause."""
    bucket = "apcl-raw"
    kept: deque[float] = deque()
    paused_until = float("-inf")
    day, day_bytes = now_utc().date(), 0

    def store(data: bytes, _request_id: str) -> str:
        nonlocal paused_until, day, day_bytes
        now, today = clock(), now_utc().date()
        if today != day:
            day, day_bytes = today, 0
        while kept and kept[0] <= now - 60:
            kept.popleft()
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")) or len(data) > MAX_KEPT_BYTES:
            raise ValueError("not kept: no PNG or JPEG, or too large")
        if now < paused_until or len(kept) >= MAX_KEPT_PER_MINUTE or day_bytes + len(data) > MAX_KEPT_PER_DAY:
            raise RuntimeError("not kept: enough for now, or the object store is away")
        kept.append(now)
        day_bytes += len(data)
        key = f"gateway/live/{today}/{uuid.uuid4().hex}"
        try:
            client.put_object(Bucket=bucket, Key=key, Body=data)
        except Exception:
            paused_until = clock() + STORE_PAUSE_S
            raise
        return f"s3://{bucket}/{key}"

    return store


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--isvc-url", help="model on KServe: http://<predictor>/v2/models/<name>/infer")
    where.add_argument("--onnx", type=Path, help="local model file")
    p.add_argument("--parallel", type=int, default=4,
                   help="images sent to KServe at the same time (default 4); a local model takes one")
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
    p.add_argument("--sample-rate", type=float, default=0.0,
                   help="share of the images (0..1) to keep in the object store, e.g. 0.01 for pictures in\n"
                        "alerts. Above 0 the images of failed requests are kept too (default 0: none)")
    p.add_argument("--forwarded-allow-ips",
                   help="addresses of the reverse proxies whose X-Forwarded-For is believed")
    args = p.parse_args(argv)
    if args.parallel < 1:
        p.error("--parallel must be at least 1")
    if not 0 <= args.sample_rate <= 1:
        p.error("--sample-rate must be between 0 and 1")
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
    if args.onnx and not args.onnx.is_file():
        print(f"error: ONNX model not found: {args.onnx}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    image_store = None
    if args.sample_rate > 0:
        from src.platform.storage.minio_client import get_client

        try:
            image_store = raw_image_store(get_client("ingest", timeout_s=5))
        except RuntimeError as exc:
            print(f"error: --sample-rate: {exc}", file=sys.stderr)
            return 2
    app, backend = build_app(
        onnx=args.onnx, isvc_url=args.isvc_url, parallel=args.parallel if args.isvc_url else 1, model=args.model, model_version=args.model_version, imgsz=args.imgsz,
        bootstrap=args.bootstrap, queue_size=args.queue_size, token=token, rate_limiter=limiter,
        threads=args.threads, image_store=image_store, sample_rate=args.sample_rate,
    )
    if args.onnx:
        backend._ensure_session()  # load + class-count check before accepting traffic
        logger.info("ONNX providers: %s", backend._sess.get_providers())
    elif not backend.ready():  # it may start later than the gateway, which answers 503 until then
        logger.warning("the model does not answer yet at %s", args.isvc_url)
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
