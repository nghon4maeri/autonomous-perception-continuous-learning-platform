"""The camera detector between Kafka topics: the stream side of the same model that the gateway serves over HTTP.

In:  ``apcl.sensor.camera`` (where a picture is stored). Out: ``apcl.inference.results`` (boxes, which live fusion reads) and
``apcl.inference.logs`` (which the log monitor reads, for drift and for retraining).

A picture that cannot be used goes to the dead letters. When the model, the object store or Kafka does not answer, the picture is
not to blame: it is ``unavailable``, and the program decides whether to try it again or to go on with the next one.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from botocore.exceptions import BotoCoreError, ClientError
from confluent_kafka import KafkaException

from src.common.image import image_stats
from src.common.types import Detection
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import (
    build_inference_log_message,
    build_inference_message,
    validate_message,
)
from src.platform.observability.metrics import CameraStreamMetrics
from src.platform.serving.kserve import ModelUnavailable

logger = logging.getLogger(__name__)

INPUT = TOPICS["camera"]
RAW_BUCKET = "apcl-raw"
MAX_IMAGE_BYTES = 20 * 2**20
_ADDRESS = re.compile(rf"s3://{RAW_BUCKET}/(.+)")


class StoreUnavailable(RuntimeError):
    """The object store gave no usable answer."""


def read_from(client: Any) -> Callable[[str], bytes]:
    """Reads pictures from the raw bucket and from nowhere else: the address comes from a message."""

    def read(uri: str) -> bytes:
        match = _ADDRESS.fullmatch(uri)
        if match is None:
            raise ValueError(f"a picture must be in the bucket {RAW_BUCKET}, not at {uri:.200}")
        try:
            answer = client.get_object(Bucket=RAW_BUCKET, Key=match[1])
            if answer["ContentLength"] > MAX_IMAGE_BYTES:
                raise ValueError(f"a picture of {answer['ContentLength']} bytes is too large")
            return answer["Body"].read()
        except (BotoCoreError, ClientError) as exc:
            if isinstance(exc, ClientError) and exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                raise ValueError(f"no picture at {uri:.200}") from exc
            raise StoreUnavailable(f"no answer from the object store: {exc}") from exc

    return read


def picture_of(content: bytes) -> np.ndarray:
    import cv2

    picture = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR) if content else None
    if picture is None or not picture.size:
        raise ValueError("not a picture")
    return picture


class CameraService:
    """``detect``: picture (BGR) -> objects with boxes in its pixels. ``tried_again``: the caller brings a picture again while it is
    unavailable, so that a try without a result is no row in the logs."""

    def __init__(
        self,
        producer: SensorProducer,
        detect: Callable[[np.ndarray], Sequence[Detection]],
        read: Callable[[str], bytes],
        *,
        model: str,
        model_version: str,
        tried_again: bool = False,
        metrics: CameraStreamMetrics | None = None,
    ) -> None:
        self.producer, self.detect, self.read = producer, detect, read
        self.model, self.model_version = model, model_version
        self.tried_again = tried_again
        self.metrics = metrics or CameraStreamMetrics()
        self._undelivered, self._counting = 0, threading.Lock()

    def handle(self, topic: str, message: dict[str, Any]) -> str:
        """Never raises because of a picture. -> ``ok``, ``failed`` or ``unavailable``"""
        self.count_undelivered()
        start, received, picture = time.perf_counter(), time.time(), None
        try:
            validate_message(topic, message)
            picture = picture_of(self.read(message["object_uri"]))
            objects = self.detect(picture)
            self.producer.publish_inference_result(message["sequence_id"], message["frame_id"], build_inference_message(
                sequence_id=message["sequence_id"], frame_id=message["frame_id"], timestamp=message["timestamp"],
                model=self.model, model_version=self.model_version, detections=objects,
            ))
            if self.tried_again and self.producer.flush():  # the picture is done only when Kafka has the result
                raise BufferError("Kafka did not take a message")
            status = "ok"
            self.metrics.objects.inc(len(objects))
        except (ModelUnavailable, StoreUnavailable, KafkaException, BufferError) as exc:  # BufferError: too much waits for Kafka
            status = "unavailable"
            logger.error("picture without a result: %.300s", exc)
        except Exception as exc:
            status = "failed"
            logger.warning("picture not used: %.300s", exc)
            self._bury(topic, message, exc)
        seconds = time.perf_counter() - start
        self.metrics.pictures.labels(status=status).inc()
        if status == "ok":
            self.metrics.compute.observe(seconds)
        if picture is not None and not (status == "unavailable" and self.tried_again):
            self._log(message, picture, received, seconds, status)
        return status

    def count_undelivered(self) -> None:
        """A message may fail to arrive after ``handle`` has returned, e.g. without the right to write to a topic. Call it regularly."""
        self.producer.poll()
        with self._counting:
            total = self.producer.delivery_errors_total
            self.metrics.undelivered.inc(total - self._undelivered)
            self._undelivered = total

    def _log(self, message: dict[str, Any], picture: np.ndarray, received: float, seconds: float, status: str) -> None:
        """One row per picture, as the gateway writes it. ``timestamp`` is the clock of this service: it decides the day of the row."""
        try:
            self.producer.publish_inference_log(build_inference_log_message(
                request_id=f"stream-{uuid.uuid4().hex}", timestamp=received, model=self.model, model_version=self.model_version,
                latency_ms=seconds * 1000, status="ok" if status == "ok" else "error", image_stats=image_stats(picture),
                sequence_id=message["sequence_id"], frame_id=message["frame_id"], object_uri=message["object_uri"],
            ))
        except Exception:
            logger.exception("the log of a picture was not sent")

    def _bury(self, topic: str, message: Any, exc: Exception) -> None:
        try:
            self.producer.publish_dlq(topic, message if isinstance(message, dict) else {"value": message}, str(exc))
        except Exception:
            logger.exception("the dead letter for a picture was not sent")


class Lanes:
    """Several vehicles at the same time, the pictures of each one after the other, so that its results keep their order.

    Only the newest picture of each camera of a vehicle waits: when a new one comes first, the old one is given to ``skipped`` instead of
    ``handle``. So a service with too much to do answers for fewer pictures, and not later and later.
    """

    def __init__(self, handle: Callable[[str, dict[str, Any]], object], skipped: Callable[[], object], threads: int) -> None:
        self.handle, self.skipped = handle, skipped
        self._waiting: dict[tuple[str, str], tuple[str, Any]] = {}  # by vehicle and camera, the longest waiting first
        self._busy: set[str] = set()  # vehicles
        self._change, self._closed = threading.Condition(), False
        self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(threads)]
        for thread in self._threads:
            thread.start()

    def add(self, topic: str, message: Any) -> None:
        names = message if isinstance(message, dict) else {}
        place = str(names.get("sequence_id")), str(names.get("camera_id"))
        with self._change:
            replaced = place in self._waiting
            self._waiting[place] = (topic, message)  # keeps the place in the queue
            self._change.notify()
        if replaced:
            self.skipped()

    def close(self) -> None:
        """Ends after the pictures that are being worked on. What still waits is skipped: a program that stops has little time."""
        with self._change:
            self._closed = True
            dropped = len(self._waiting)
            self._waiting.clear()
            self._change.notify_all()
        for _ in range(dropped):
            self.skipped()
        for thread in self._threads:
            thread.join()

    def _work(self) -> None:
        while True:
            with self._change:
                while not (free := [place for place in self._waiting if place[0] not in self._busy]):
                    if self._closed:
                        return
                    self._change.wait()
                vehicle = free[0][0]
                self._busy.add(vehicle)
                item = self._waiting.pop(free[0])
            try:
                self.handle(*item)
            except Exception:
                logger.exception("a picture was not handled")
            finally:
                with self._change:
                    self._busy.discard(vehicle)
                    self._change.notify_all()
