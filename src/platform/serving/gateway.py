"""Serving gateway (FastAPI): HTTP + WebSocket in front of a detector, logs never block.

Endpoints
---------
- ``POST /v1/detect?sequence_id=&frame_id=&camera_id=&timestamp=`` — body = raw image bytes
  (PNG/JPEG). Header ``X-Request-Id`` is used as ``request_id`` if present, else a UUID is
  generated (also when it does not match ``NAME``). 200 → ``{request_id, model, model_version, latency_ms, sequence_id, frame_id,
  detections}`` (``detections`` items as in ``apcl.inference.results``: ``bbox_2d`` absolute
  pixels x1, y1, x2, y2, image plane). 400 empty/undecodable image or a bad id, 413 too large, 500 model error, 503 model not reachable,
  503 + ``Retry-After`` when ``MAX_WAITING`` images or ``MAX_HELD_BYTES`` are here already, 408 when the image takes
  longer than ``UPLOAD_S`` to arrive. A WebSocket gets ``{request_id, error: busy}``; the server closes it (1009)
  when a message is larger than ``MAX_IMAGE_BYTES``.
- ``WS /v1/ws?sequence_id=`` — each binary message is one image; each reply is the same JSON
  (or ``{request_id, error}``). Frame ids are a per-connection counter.
- ``GET /healthz``, ``GET /metrics`` (Prometheus, ``src/platform/observability/metrics.py``).

``parallel`` images are worked on at the same time (1, because the model uses all its threads for one image and every
image in work needs memory); the others wait. ``latency_ms`` counts from the moment the image is here, waiting included.

With ``token`` every other path needs ``Authorization: Bearer <token>`` (401, WebSocket handshake
refused); with ``rate_limiter`` each client gets 429 + ``Retry-After`` when over its limit (each
WebSocket message counts). Both are in ``src/platform/serving/auth.py``.

Logging
--------------------
Every request enqueues one ``apcl.inference.logs`` message (and, on success, one
``apcl.inference.results`` message that ``result_ref`` points to) into ``LogQueue``: a bounded
in-memory queue drained by ONE background thread. The request path never touches Kafka or MinIO.

- Queue full → **drop-newest**: the incoming message is discarded (already queued messages keep
  their order) and ``apcl_gateway_log_dropped_total{reason="queue_full"}`` is incremented.
- Kafka/producer error → message dropped, ``reason="kafka_error"``; schema error →
  ``reason="invalid"``; asynchronous delivery failure reported by librdkafka's callback (e.g.
  broker down: ``produce`` succeeds, delivery fails later) → ``reason="kafka_delivery"``, read
  from the producer's monotonic ``delivery_errors_total``. Requests still succeed.
- Image sampling: with an ``image_store`` and ``sample_rate`` > 0, a deterministic fraction of
  requests (hash of ``request_id``), plus every failed request, has its image uploaded by the
  worker before the log is sent; ``object_uri`` is set only if the upload succeeds.

The predictor is injected (``Callable[[np.ndarray BGR], Sequence[Detection]]``) so this module
never imports perception code; ``scripts/serve_gateway.py`` wires the model on
KServe or a local ONNX model. The detector is called synchronously; the VLM path (task 3.15) will be async.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import math
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import anyio
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from src.common.image import image_stats
from src.common.types import Detection
from src.platform.ingestion.schemas import (
    MessageSchemaError,
    build_inference_log_message,
    build_inference_message,
)
from src.platform.observability.metrics import InferenceMetrics
from src.platform.serving.auth import Guard, RateLimiter, client_key
from src.platform.serving.kserve import ModelUnavailable

logger = logging.getLogger(__name__)

Predictor = Callable[[np.ndarray], Sequence[Detection]]
ImageStore = Callable[[bytes, str], str]  # (image bytes, request_id) -> s3:// object_uri

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_WAITING = 32
MAX_UPLOADS = 4  # pictures that wait for the object store; with more, a log goes out without its picture
MAX_HELD_BYTES = 64 * 1024 * 1024  # of all images here together, without what the server buffers per WebSocket
UPLOAD_S = 30
DEFAULT_SEQUENCE_ID = "gateway"
NAME = re.compile(r"[!-~]{1,128}")  # ids that clients send: they are copied into Kafka, so their size has a limit

# queue item: (kind "results" | "logs", payload, finalize(payload) -> payload | None)
_Item = tuple[str, dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]] | None]


class LogQueue:
    """Bounded queue + one worker thread producing to Kafka (drop-newest when full).

    ``producer`` is a ``SensorProducer``-like object (``publish_inference_result``,
    ``publish_inference_log``, ``flush``). ``drain()`` sends everything queued synchronously
    (tests, shutdown); ``start()``/``stop()`` run the background worker.
    """

    def __init__(self, producer: Any, maxsize: int = 10_000, *, metrics: InferenceMetrics) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self.producer = producer
        self.metrics = metrics
        self._q: queue.Queue[_Item] = queue.Queue(maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._delivery_seen = 0

    def _sync_delivery_errors(self) -> None:
        total = int(getattr(self.producer, "delivery_errors_total", 0) or 0)
        if total > self._delivery_seen:
            self.metrics.log_dropped.labels(reason="kafka_delivery").inc(total - self._delivery_seen)
            self._delivery_seen = total

    def put(self, item: _Item) -> bool:
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            self.metrics.log_dropped.labels(reason="queue_full").inc()
            return False
        finally:
            self.metrics.log_queue_depth.set(self._q.qsize())

    def _send(self, item: _Item) -> None:
        kind, payload, finalize = item
        try:
            if finalize is not None:
                payload = finalize(payload)
            if kind == "results":
                self.producer.publish_inference_result(
                    payload["sequence_id"], payload["frame_id"], payload
                )
            else:
                self.producer.publish_inference_log(payload)
        except MessageSchemaError as exc:
            self.metrics.log_dropped.labels(reason="invalid").inc()
            logger.error("dropping invalid %s message: %s", kind, exc)
        except Exception as exc:  # broker down, local buffer full, ...: never reach the request
            self.metrics.log_dropped.labels(reason="kafka_error").inc()
            logger.warning("dropping %s message, producer failed: %s", kind, exc)

    def drain(self) -> int:
        n = 0
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            self._send(item)
            n += 1
        self.metrics.log_queue_depth.set(self._q.qsize())
        self._sync_delivery_errors()
        return n

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                with contextlib.suppress(Exception):
                    if hasattr(self.producer, "poll"):
                        self.producer.poll(0)  # serve delivery callbacks while idle
                self._sync_delivery_errors()
                continue
            self._send(item)
            self.metrics.log_queue_depth.set(self._q.qsize())
            self._sync_delivery_errors()

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="gateway-log", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self.drain()
        with contextlib.suppress(Exception):
            self.producer.flush(timeout)
        self._sync_delivery_errors()


class _Refused(Exception):
    def __init__(self, status: int, error: str) -> None:
        super().__init__(error)
        self.status, self.error = status, error


class _Room:
    """The images that are here, from their arrival to the answer."""

    def __init__(self) -> None:
        self.images = self.held = 0

    @contextlib.contextmanager
    def place(self) -> Iterator[Callable[[int], None]]:
        """A place for one image. The function it gives takes the memory for some bytes of it."""
        if self.images >= MAX_WAITING:
            raise _Refused(503, "busy")
        taken = 0

        def take(count: int) -> None:
            nonlocal taken
            if taken + count > MAX_IMAGE_BYTES:
                raise _Refused(413, "image too large")
            if self.held + count > MAX_HELD_BYTES:
                raise _Refused(503, "busy")
            taken += count
            self.held += count

        self.images += 1
        try:
            yield take
        finally:
            self.images -= 1
            self.held -= taken


async def _read(request: Request, take: Callable[[int], None]) -> bytes:
    chunks = []
    try:
        with anyio.fail_after(UPLOAD_S):
            async for chunk in request.stream():
                take(len(chunk))
                chunks.append(chunk)
    except TimeoutError:
        raise _Refused(408, "upload too slow") from None
    return b"".join(chunks)


def _decode(data: bytes) -> np.ndarray | None:
    import cv2

    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return img if img is not None and img.size else None


def _sampled(request_id: str, rate: float) -> bool:
    h = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:4], "big")
    return h / 2**32 < rate


def create_app(
    predictor: Predictor,
    *,
    log_queue: LogQueue,
    metrics: InferenceMetrics,
    model: str,
    model_version: str,
    image_store: ImageStore | None = None,
    sample_rate: float = 0.0,
    start_worker: bool = False,
    token: str | None = None,
    rate_limiter: RateLimiter | None = None,
    parallel: int = 1,
) -> FastAPI:
    """Build the gateway app. ``start_worker`` runs ``log_queue`` for the app's lifetime.

    ``token=None`` means no authentication: whoever opens the port decides if that is safe
    (``scripts/serve_gateway.py`` allows it on a loopback address only).
    """
    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError(f"sample_rate must be in [0, 1], got {sample_rate}")

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            log_queue.start()
        try:
            yield
        finally:
            if start_worker:
                log_queue.stop()

    app = FastAPI(title="APCL gateway", lifespan=lifespan)
    app.add_middleware(Guard, token=token, limiter=rate_limiter)

    uploads = threading.Semaphore(MAX_UPLOADS)

    def _uploader(data: bytes, rid: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def finalize(payload: dict[str, Any]) -> dict[str, Any]:
            try:
                uri = image_store(data, rid)  # type: ignore[misc]
            except Exception as exc:
                logger.warning("image upload failed for %s: %s", rid, exc)
                return payload
            finally:
                uploads.release()
            return {**payload, "object_uri": uri}

        return finalize

    def handle(
        data: bytes, *, request_id: str | None, sequence_id: str | None, frame_id: str | None,
        timestamp: float | None, t0: float, received: float,
    ) -> tuple[int, dict[str, Any]]:
        rid = request_id or uuid.uuid4().hex
        seq = sequence_id or DEFAULT_SEQUENCE_ID
        fid = frame_id or rid
        # Two clocks: ``ts`` = the frame's sensor time (goes in apcl.inference.results);
        # ``received`` = when the gateway got the request (goes in apcl.inference.logs and so
        # decides the Silver dt partition). Replayed datasets send pseudo-timestamps (KITTI
        # frame index * 0.1 s), which would put every log in dt=1970-01-01 (found in the S2 E2E).
        ts = float(timestamp) if timestamp is not None else received

        code, error, stats, dets = 200, None, None, None
        img = _decode(data) if data else None
        if img is None:
            code, error = 400, "empty or undecodable image"
        else:
            stats = image_stats(img)
            try:
                dets = list(predictor(img))
            except ModelUnavailable as exc:
                logger.error("request %s: %s", rid, exc)
                code, error = 503, "model not reachable"
            except Exception:
                logger.exception("predictor failed for request %s", rid)
                code, error = 500, "model error"
        latency_s = time.perf_counter() - t0
        ok = code == 200
        metrics.inference_total.labels(model=model, status="success" if ok else "error").inc()
        metrics.inference_latency.labels(model=model).observe(latency_s)

        result = None
        if ok:
            result = build_inference_message(
                sequence_id=seq, frame_id=fid, timestamp=ts, model=model,
                model_version=model_version, detections=dets or [],
            )
            log_queue.put(("results", result, None))
        log = build_inference_log_message(
            request_id=rid, timestamp=received, model=model, model_version=model_version,
            latency_ms=latency_s * 1000.0, status="ok" if ok else "error", image_stats=stats,
            sequence_id=seq, frame_id=fid,
        )
        finalize = None
        if image_store is not None and data and (not ok or _sampled(rid, sample_rate)) and uploads.acquire(blocking=False):
            finalize = _uploader(data, rid)
        if log_queue.put(("logs", log, finalize)) is False and finalize is not None:
            uploads.release()

        if not ok:
            return code, {"request_id": rid, "error": error}
        return code, {
            "request_id": rid, "model": model, "model_version": model_version,
            "latency_ms": latency_s * 1000.0, "sequence_id": seq, "frame_id": fid,
            "detections": result["detections"],  # type: ignore[index]
        }

    slots = anyio.CapacityLimiter(parallel)
    room = _Room()

    async def work(data: bytes, **about: Any) -> tuple[int, dict[str, Any]]:
        task = functools.partial(handle, data, t0=time.perf_counter(), received=time.time(), **about)
        return await anyio.to_thread.run_sync(task, limiter=slots)

    @app.post("/v1/detect")
    async def detect(
        request: Request,
        sequence_id: str | None = None,
        frame_id: str | None = None,
        camera_id: str | None = None,
        timestamp: float | None = None,
    ) -> JSONResponse:
        rid = request.headers.get("x-request-id") or ""
        rid = rid if NAME.fullmatch(rid) else None
        try:
            if any(name and not NAME.fullmatch(name) for name in (sequence_id, frame_id)):
                raise _Refused(400, "bad id")
            if timestamp is not None and not (math.isfinite(timestamp) and timestamp >= 0):
                raise _Refused(400, "bad timestamp")
            with room.place() as take:
                data = await _read(request, take)
                code, body = await work(
                    data, request_id=rid, sequence_id=sequence_id, frame_id=frame_id, timestamp=timestamp
                )
        except _Refused as no:
            metrics.refused.labels(reason=no.error).inc()
            headers = {"Retry-After": "1"} if no.status == 503 else None
            return JSONResponse({"request_id": rid, "error": no.error}, status_code=no.status, headers=headers)
        return JSONResponse(body, status_code=code, headers={"X-Request-Id": body["request_id"]})

    @app.websocket("/v1/ws")
    async def ws_detect(ws: WebSocket) -> None:
        seq = ws.query_params.get("sequence_id") or DEFAULT_SEQUENCE_ID
        if not NAME.fullmatch(seq):
            await ws.close(1008)
            return
        await ws.accept()
        n = 0
        try:
            while True:
                data = await ws.receive_bytes()
                wait = rate_limiter.acquire(client_key(ws.scope)) if rate_limiter else 0
                if wait:
                    await ws.send_json(
                        {"request_id": None, "error": "rate limited", "retry_after": wait}
                    )
                    continue
                try:
                    with room.place() as take:
                        take(len(data))
                        _code, body = await work(
                            data, request_id=None, sequence_id=seq, frame_id=f"{n:06d}", timestamp=None
                        )
                except _Refused as no:
                    metrics.refused.labels(reason=no.error).inc()
                    await ws.send_json({"request_id": None, "error": no.error})
                    continue
                n += 1
                await ws.send_json(body)
        except WebSocketDisconnect:
            return

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def prometheus() -> Response:
        body, content_type = metrics.render()
        return Response(body, media_type=content_type)

    return app
