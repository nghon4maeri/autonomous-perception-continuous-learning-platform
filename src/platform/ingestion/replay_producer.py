"""Replay a dataset adapter's sequences into Kafka (Plan 13 task 1.1).

Flow per frame::

    SensorFrame (file:// URIs)
      -> validate_sensor_frame(allow_ingestion_frames=True)   [replay IS ingestion]
      -> ObjectStore.put_file()  (local file -> s3://apcl-raw/... object_uri, Bronze, immutable)
      -> apcl.sensor.camera / apcl.sensor.lidar message (timestamp = ORIGINAL frame timestamp,
         for KITTI tracking seconds, see below)

Rules enforced here:
- Sequences are replayed one after another, never interleaved; pacing restarts per sequence.
- Frame k is due at ``t_start + (ts_k - ts_0) * time_scale / speed`` (``speed=inf``: no waiting).
  ``time_scale`` converts timestamp units to seconds (KITTI/CARLA pseudo-timestamps are frame
  indices: 0.1 means 10 Hz). Late frames are never "caught up" faster than their due time;
  the lag is reported in ``ReplayStats.max_lag_s``.
- Timestamps must not decrease within a sequence (ValueError).
- Frames failing validation are dead-lettered (``apcl.pipeline.dlq``) and nothing is uploaded.
- ``--loop N`` replays the sequence list N times (0 = until interrupted). Pass ``k > 0`` rewrites
  each frame's ``frame_id`` to ``<id>__L<k>`` (``loop_frame_id``) and shifts its timestamp by
  ``k * period`` (period = span + one step of the sequence), so message keys, Bronze object keys and
  gateway request ids never repeat and timestamps stay monotonic. Looped data is load only: the
  ``__L<k>`` suffix (``parse_loop_frame_id``) and Bronze ``source=replay`` mark it so the training
  pipeline excludes it (same sequence repeated = leakage).
- ``--sink gateway`` POSTs each camera image to the serving gateway (``GatewayClient``,
  ``POST /v1/detect``) instead of uploading to MinIO and publishing to Kafka; LiDAR is skipped.
  Gateway failures are counted (``ReplayStats.gateway_errors``), never raised.
- KITTI tracking into Kafka also sends where the vehicle is (``apcl.vehicle.state``, from the GPS/IMU file of the drive), each time
  before the sensors of that moment: live fusion uses nothing without it. The times in all messages are then seconds, not frame
  numbers, whatever the playback speed. Without that file (``oxts``) a warning is logged and only the sensors are sent; a file that
  cannot be read stops the replay before the first message of that drive. With ``--loop`` the vehicle jumps back to the start at
  every pass, so the risks of that moment mean nothing.
- LiDAR whose coordinate_frame is not ``lidar`` (e.g. CARLA's still left-handed ``carla_world``)
  is NOT published: unconverted Unreal data must not enter Kafka. Camera messages still go out.

CLI::

    python -m src.platform.ingestion.replay_producer --dataset carla --root /data/carla \
        --dry-run --speed inf
    python -m src.platform.ingestion.replay_producer --dataset kitti_tracking --root ... \
        --loop 3 --sink gateway --gateway-url http://localhost:8080
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from datasets.adapters.schema import CoordinateFrame, SensorFrame
from datasets.adapters.uri import uri_to_local_path
from datasets.adapters.validation import validate_sensor_frame

from ..serving.auth import authorize
from .kafka_producer import TOPICS
from .schemas import MessageSchemaError, build_camera_message, build_lidar_message, validate_message

logger = logging.getLogger(__name__)

RAW_BUCKET = "apcl-raw"
_PENDING_URI = f"s3://{RAW_BUCKET}/pending"  # placeholder for pre-upload validation


# --------------------------------------------------------------------------- object stores


class ObjectStore(Protocol):
    """Where replayed sensor files live. Objects are immutable and content-addressed."""

    def put_file(self, local_path: Path, *, dataset_id: str, source: str) -> str:
        """Store the file and return its ``s3://`` object URI."""
        ...

    def local_path(self, uri: str) -> Path:
        """Resolve an ``object_uri`` produced by this store to a readable local file."""
        ...


class InMemoryObjectStore:
    """Offline store: no bytes are copied, URIs map back to the original local files.

    URI layout: ``s3://apcl-raw/{dataset_id}/{source}/{sha256[:8]}/{filename}``.
    """

    def __init__(self) -> None:
        self._paths: dict[str, Path] = {}

    def put_file(self, local_path: Path, *, dataset_id: str, source: str) -> str:
        path = Path(local_path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        uri = f"s3://{RAW_BUCKET}/{dataset_id}/{source}/{digest}/{path.name}"
        self._paths.setdefault(uri, path)
        return uri

    def local_path(self, uri: str) -> Path:
        try:
            return self._paths[uri]
        except KeyError:
            raise KeyError(f"Unknown object_uri (not stored by this store): {uri}") from None


class BronzeObjectStore:
    """MinIO Bronze store (apcl-raw) backed by ``BronzeWriter`` (content-addressed, immutable).

    ``put_file``'s ``dataset_id``/``source`` always win: the writer given at construction is
    only reused when it targets the same pair, otherwise a writer for that pair is created.
    """

    def __init__(self, writer: Any = None) -> None:
        self._writers: dict[tuple[str, str], Any] = {}
        if writer is not None:
            self._writers[(writer.dataset_id, writer.source)] = writer
        self._paths: dict[str, Path] = {}

    def _writer_for(self, dataset_id: str, source: str) -> Any:
        key = (dataset_id, source)
        if key not in self._writers:
            from src.platform.storage.bronze_writer import BronzeWriter

            self._writers[key] = BronzeWriter(dataset_id=dataset_id, source=source)
        return self._writers[key]

    def put_file(self, local_path: Path, *, dataset_id: str, source: str) -> str:
        path = Path(local_path)
        result = self._writer_for(dataset_id, source).write_bytes(path.read_bytes(), path.name)
        uri = result.object_uri or f"s3://{RAW_BUCKET}/{result.key}"
        self._paths.setdefault(uri, path)
        return uri

    def local_path(self, uri: str) -> Path:
        try:
            return self._paths[uri]
        except KeyError:
            raise KeyError(f"Unknown object_uri (not uploaded by this store): {uri}") from None


# --------------------------------------------------------------------------- replay


@dataclass
class ReplayStats:
    sequence_id: str
    frames: int  # frames read from the adapter (including dropped ones)
    messages: int  # camera, lidar and vehicle state messages published
    dropped: int  # frames dead-lettered (validation failed)
    max_lag_s: float  # worst lateness vs. the pacing schedule (0.0 = never late)
    undelivered: int = 0  # messages not confirmed delivered by the final flush
    loop_index: int = 0  # pass number (0 = first pass, unchanged ids)
    gateway_errors: int = 0  # --sink gateway: POSTs that failed or returned non-2xx
    first_ts: float | None = None  # first/last finite ORIGINAL timestamp and their count
    last_ts: float | None = None
    n_ts: int = 0

    def period(self) -> float:
        """Timestamp shift between passes: span + one mean step (1.0 for a single frame)."""
        if self.first_ts is None or self.last_ts is None:
            return 0.0
        span = self.last_ts - self.first_ts
        step = span / (self.n_ts - 1) if self.n_ts > 1 and span > 0 else 1.0
        return span + step


_LOOP_RE = re.compile(r"^(?P<base>.+)__L(?P<k>[1-9][0-9]*)$")


def loop_frame_id(frame_id: str, loop_index: int) -> str:
    """``frame_id`` for pass ``loop_index``: unchanged for pass 0, ``<id>__L<k>`` after."""
    if loop_index < 0:
        raise ValueError(f"loop_index must be >= 0, got {loop_index}")
    return frame_id if loop_index == 0 else f"{frame_id}__L{loop_index}"


def parse_loop_frame_id(frame_id: str) -> tuple[str, int]:
    """Inverse of ``loop_frame_id``: ``(original_frame_id, loop_index)``."""
    m = _LOOP_RE.match(frame_id)
    return (m["base"], int(m["k"])) if m else (frame_id, 0)


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")


def new_replay_run_id(now: float | None = None) -> str:
    """One id per replay process: ``<UTC yyyymmddThhmmssZ>-<6 hex>`` (sortable, no slash)."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() if now is None else now))
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def _transform_image(data: bytes, suffix: str, fn: Callable[[Any], Any]) -> bytes:
    """Decode, apply ``fn`` to the colour channels (an alpha channel is kept), re-encode in the
    same format. PNG round-trips losslessly; JPEG is re-encoded at quality 100 (not identity)."""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cannot decode image bytes for augmentation")
    if img.dtype.kind not in "ui":
        raise ValueError(f"augment needs an integer image, got {img.dtype}")
    out = img.copy()
    colour = (..., slice(0, 3)) if img.ndim == 3 and img.shape[2] == 4 else (...,)
    out[colour] = fn(img[colour])
    ext = suffix.lower() if suffix else ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if ext in (".jpg", ".jpeg") else []
    try:
        ok, buf = cv2.imencode(ext, out, params)
    except cv2.error as exc:  # e.g. no encoder for the suffix
        raise ValueError(f"cannot re-encode augmented image as {suffix!r}: {exc}") from exc
    if not ok:
        raise ValueError(f"cannot re-encode augmented image as {suffix!r}")
    return buf.tobytes()


@dataclass(frozen=True)
class BrightnessAugment:
    """Controlled drift injection: pixel values x ``factor`` (0 < f <= 1), applied
    to the bytes POSTed to the gateway, in memory; the dataset file is never written.

    With PNG input, f=1.0 is an identity (the control run uses it).
    """

    factor: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.factor) and 0.0 < self.factor <= 1.0):
            raise ValueError(f"brightness factor must be in (0, 1], got {self.factor!r}")

    def describe(self) -> str:
        return f"brightness={self.factor:g}"

    def apply(self, data: bytes, suffix: str) -> bytes:
        import numpy as np

        def scale(px):
            scaled = np.rint(px.astype(np.float32) * self.factor)
            return np.clip(scaled, 0, np.iinfo(px.dtype).max).astype(px.dtype)

        return _transform_image(data, suffix, scale)


@dataclass(frozen=True)
class GaussianBlurAugment:
    """Defocus-like blur injection: Gaussian blur with ``sigma`` pixels (0 < sigma <= 20, kernel
    size chosen by OpenCV) on the POSTed bytes, in memory. Mean brightness is preserved."""

    sigma: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sigma) and 0.0 < self.sigma <= 20.0):
            raise ValueError(f"blur sigma must be in (0, 20], got {self.sigma!r}")

    def describe(self) -> str:
        return f"blur={self.sigma:g}"

    def apply(self, data: bytes, suffix: str) -> bytes:
        import cv2

        return _transform_image(data, suffix, lambda px: cv2.GaussianBlur(px, (0, 0), self.sigma))


Augment = BrightnessAugment | GaussianBlurAugment
_AUGMENTS: dict[str, type[Augment]] = {
    "brightness": BrightnessAugment, "blur": GaussianBlurAugment,
}


def parse_augment(spec: str) -> Augment:
    """``brightness=<f>`` or ``blur=<sigma>`` (one augmentation per replay run)."""
    key, sep, value = spec.partition("=")
    key = key.strip()
    if not sep or key not in _AUGMENTS:
        raise ValueError(
            f"unsupported augment {spec!r}; use brightness=<factor in (0, 1]> or "
            "blur=<sigma in (0, 20]>"
        )
    try:
        number = float(value.strip())
    except ValueError as exc:
        raise ValueError(f"{key} value must be a number, got {value.strip()!r}") from exc
    return _AUGMENTS[key](number)


class GatewayClient:
    """POSTs one camera image to the serving gateway: ``POST {url}/v1/detect?...``.

    Body = raw image bytes (``Content-Type`` from the suffix); query = sequence_id, frame_id,
    camera_id, timestamp; header ``X-Request-Id = <replay_run_id>/<seq>/<frame>/<camera>``.
    ``replay_run_id`` is fixed for the client's life (one per replay run), so ids are unique
    across runs (the log monitor's dedup key is ``request_id``) while a Kafka redelivery of the
    same request inside a run keeps its id and is still dropped as a duplicate. Loop passes
    differ through the ``__L<k>`` frame suffix. stdlib only (no extra dependency).
    """

    _TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

    def __init__(
        self,
        url: str,
        timeout: float = 5.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
        run_id: str | None = None,
        augment: Augment | None = None,
    ) -> None:
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"gateway url must be http(s)://, got {url!r}")
        self.run_id = run_id if run_id is not None else new_replay_run_id()
        if not _RUN_ID_RE.fullmatch(self.run_id):
            raise ValueError(f"replay run id must match {_RUN_ID_RE.pattern}, got {self.run_id!r}")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._open = opener
        self.augment = augment

    def request_id(self, sequence_id: str, frame_id: str, camera_id: str) -> str:
        return f"{self.run_id}/{sequence_id}/{frame_id}/{camera_id}"

    def post_frame(
        self, *, sequence_id: str, frame_id: str, camera_id: str, timestamp: float, image_path: Path
    ) -> bool:
        query = urllib.parse.urlencode({
            "sequence_id": sequence_id, "frame_id": frame_id, "camera_id": camera_id,
            "timestamp": repr(float(timestamp)),
        })
        data = Path(image_path).read_bytes()
        if self.augment is not None:
            # Fail loudly: a skipped frame would make the paired control/injection runs differ.
            try:
                data = self.augment.apply(data, Path(image_path).suffix)
            except ValueError as exc:
                raise ValueError(f"augment failed for {image_path}: {exc}") from exc
        req = urllib.request.Request(
            f"{self.url}/v1/detect?{query}",
            data=data,
            method="POST",
            headers={
                "Content-Type": self._TYPES.get(Path(image_path).suffix.lower(),
                                                "application/octet-stream"),
                "X-Request-Id": self.request_id(sequence_id, frame_id, camera_id),
            },
        )
        try:
            with self._open(authorize(req), timeout=self.timeout) as resp:
                ok = 200 <= int(resp.status) < 300
        except (urllib.error.URLError, OSError, ValueError) as exc:
            logger.warning("gateway POST failed for %s/%s: %s", sequence_id, frame_id, exc)
            return False
        if not ok:
            logger.warning("gateway returned %s for %s/%s", resp.status, sequence_id, frame_id)
        return ok


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"


class SequenceSplitError(ValueError):
    """An explicit sequence is outside the adapter's split; raised before anything is published."""


class ReplayProducer:
    """Replays adapter sequences into Kafka with timestamp-faithful pacing.

    Args:
        adapter: DatasetAdapter (list_sequences_capped / iter_frames / dataset_id).
        producer: SensorProducer-like (publish_camera, publish_lidar, publish_dlq, flush).
        object_store: Where sensor files are put; their s3:// URIs go in ``object_uri``.
        speed: Playback speed multiplier (>0); ``math.inf`` = as fast as possible.
        time_scale: Seconds per timestamp unit (>0); 0.1 for frame-index timestamps at 10 Hz.
        source: Bronze ``source`` segment of the object key.
        gateway: optional ``GatewayClient``-like (``post_frame``); when set, cameras are POSTed
            there instead of uploaded + published (``--sink gateway``).
        motion: sequence id -> (pose, velocity) in odom for every frame number, see ``kitti_motion``. When set, the vehicle
            state is published too and the times in the messages are seconds (frame number / RATE_HZ of KITTI).
        clock / sleep: Injectable for deterministic tests.
    """

    def __init__(
        self,
        adapter: Any,
        producer: Any,
        object_store: ObjectStore,
        *,
        speed: float = 1.0,
        time_scale: float = 1.0,
        source: str = "replay",
        gateway: Any = None,
        motion: Callable[[str], Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not speed > 0:
            raise ValueError(f"speed must be > 0 (use math.inf for no pacing), got {speed}")
        if not time_scale > 0:
            raise ValueError(f"time_scale must be > 0, got {time_scale}")
        self.adapter = adapter
        self.producer = producer
        self.object_store = object_store
        self.speed = speed
        self.time_scale = time_scale
        self.source = source
        self.gateway = gateway
        self.motion = motion
        self._clock = clock
        self._sleep = sleep
        self._staging: Path | None = None

    # ------------------------------------------------------------------ staging

    def _stage(self, src: Path, name: str) -> Path:
        """Give the file a unique, descriptive object name (sequence_frame_sensor.ext).

        Object keys are content-addressed, so two sensors with identical bytes and the same
        file name (e.g. cam2/000000.png and cam3/000000.png) would collapse onto one URI.
        The staged entry is a symlink (copy fallback) living until interpreter exit, so URIs
        stay resolvable via ``object_store.local_path`` after the replay.
        """
        if self._staging is None:
            self._staging = Path(tempfile.mkdtemp(prefix="apcl-replay-"))
            atexit.register(shutil.rmtree, self._staging, ignore_errors=True)
        root = self._staging.resolve()
        dst = root / name
        # Lexical containment check (never resolve dst: it may be a planted link).
        if (
            not name
            or name in (".", "..")
            or os.path.normpath(dst) != str(dst)
            or Path(os.path.normpath(dst)).parent != root
        ):
            raise ValueError(f"staging name escapes the staging directory: {name!r}")
        for attempt in (1, 2):
            if os.path.lexists(dst):
                dst.unlink()  # remove the link/file itself; never write through it
            try:
                os.symlink(src.resolve(), dst)
                return dst
            except FileExistsError:
                if attempt == 2:
                    raise
            except OSError:
                shutil.copy2(src, dst)  # dst was unlinked above, so nothing is followed
                return dst
        return dst  # pragma: no cover

    # ------------------------------------------------------------------ one sequence

    def _check_split(self, sequence_ids: Sequence[str]) -> None:
        """Replayed sequences must belong to the adapter's split (dataset-integrity rule: e.g.
        tracking val 0017-0020 must never be replayed as "train" traffic)."""
        allowed = set(self.adapter.list_sequences())
        outside = [seq for seq in sequence_ids if seq not in allowed]
        if outside:
            raise SequenceSplitError(
                f"sequence(s) {', '.join(outside)} are not in split "
                f"{getattr(self.adapter, 'split', '?')!r} of {self.adapter.dataset_id}"
            )

    def replay_sequence(
        self, sequence_id: str, loop_index: int = 0, ts_offset: float = 0.0
    ) -> ReplayStats:
        """Replay one sequence. Pass ``loop_index > 0`` suffixes frame ids and adds
        ``ts_offset`` to every timestamp (see module docstring)."""
        self._check_split([sequence_id])
        loop_frame_id("x", loop_index)  # validates loop_index
        frames = messages = dropped = gateway_errors = 0
        first_ts = last_ts = None
        n_ts = 0
        max_lag = 0.0
        t_start = ts0 = prev_ts = None
        warned_lidar = False
        undelivered = 0
        motion = self.motion(sequence_id) if self.motion is not None else ()
        if self.motion is not None:  # not at the top: the image of the monitors has no KITTI code
            from datasets.adapters.kitti.oxts import RATE_HZ
        warned_motion = not len(motion)  # kitti_motion has said that there is none
        try:
            for frame in self.adapter.iter_frames(sequence_id):
                ts = float(frame.timestamp)
                frames += 1
                if math.isfinite(ts):
                    first_ts = ts if first_ts is None else first_ts
                    last_ts, n_ts = ts, n_ts + 1
                if loop_index:
                    ts = ts + ts_offset
                    frame = dataclasses.replace(
                        frame, frame_id=loop_frame_id(frame.frame_id, loop_index), timestamp=ts
                    )
                if not math.isfinite(ts):
                    dropped += 1
                    self._dead_letter(frame, [f"timestamp is not finite: {ts}"])
                    continue
                if prev_ts is not None and ts < prev_ts:
                    raise ValueError(
                        f"Sequence {sequence_id!r}: timestamp order violated at frame "
                        f"{frame.frame_id} ({ts} < {prev_ts}); temporal order must be preserved"
                    )
                prev_ts = ts

                # --- pacing
                if t_start is None:
                    t_start, ts0 = self._clock(), ts
                elif not math.isinf(self.speed):
                    due = t_start + (ts - ts0) * self.time_scale / self.speed
                    wait = due - self._clock()
                    if wait > 0:
                        self._sleep(wait)
                    else:
                        max_lag = max(max_lag, -wait)

                if self.motion is not None:  # before the sensors, and also when their files are refused: the vehicle moved
                    number = round(ts - ts_offset)
                    ts /= RATE_HZ  # not time_scale: that is only the playback
                    frame = dataclasses.replace(frame, timestamp=ts)
                    if number < len(motion):
                        self._publish_state(frame, *motion[number])
                        messages += 1
                    elif not warned_motion:
                        logger.warning("Sequence %s: no vehicle state from frame %d on, its file is too short", sequence_id, number)
                        warned_motion = True

                # --- plan: validate frame AND Kafka messages, stage files; nothing uploaded yet
                items, problems, skipped_lidar = self._plan(frame, sequence_id)
                if skipped_lidar and not warned_lidar:
                    logger.warning(
                        "Sequence %s: lidar coordinate_frame=%s is not 'lidar' (unconverted "
                        "data); lidar messages are NOT published, cameras only.",
                        sequence_id,
                        CoordinateFrame(frame.lidar.coordinate_frame).value,
                    )
                    warned_lidar = True
                if problems:
                    dropped += 1
                    self._dead_letter(frame, problems)
                    continue

                # --- gateway sink: POST cameras, no upload, no Kafka
                if self.gateway is not None:
                    for kind, cam_id, staged in items:
                        if kind != "camera":
                            continue
                        if self.gateway.post_frame(
                            sequence_id=frame.sequence_id, frame_id=frame.frame_id,
                            camera_id=cam_id, timestamp=ts, image_path=staged,
                        ):
                            messages += 1
                        else:
                            gateway_errors += 1
                    continue

                # --- upload + publish
                for kind, cam_id, staged in items:
                    uri = self.object_store.put_file(
                        staged, dataset_id=frame.dataset_id, source=self.source
                    )
                    if kind == "camera":
                        self.producer.publish_camera(
                            frame.sequence_id, frame.frame_id,
                            build_camera_message(frame, cam_id, uri),
                        )
                    else:
                        self.producer.publish_lidar(
                            frame.sequence_id, frame.frame_id, build_lidar_message(frame, uri)
                        )
                    messages += 1
        finally:
            flushed = self.producer.flush()
            undelivered = flushed if isinstance(flushed, int) else 0
        return ReplayStats(
            sequence_id, frames, messages, dropped, max_lag, undelivered,
            loop_index=loop_index, gateway_errors=gateway_errors,
            first_ts=first_ts, last_ts=last_ts, n_ts=n_ts,
        )

    def _publish_state(self, frame: SensorFrame, pose: np.ndarray, velocity: np.ndarray) -> None:
        from src.fusion.live import VehicleState
        from src.platform.fusion.service import build_vehicle_state_message

        state = VehicleState(frame.timestamp, pose, velocity, CoordinateFrame.ODOM)
        self.producer.publish_vehicle_state(build_vehicle_state_message(frame.sequence_id, state))

    def _plan(
        self, frame: SensorFrame, sequence_id: str
    ) -> tuple[list[tuple[str, str | None, Path]], list[str], bool]:
        """Everything that can fail, before any upload.

        Returns (items, problems, skipped_unconverted_lidar); items are
        (kind, camera_id, staged_path) in publish order. Any problem drops the whole frame.
        """
        # Replay is ingestion: ingestion-only frames (carla_world) are allowed in.
        problems = validate_sensor_frame(frame, allow_ingestion_frames=True)
        if problems:
            return [], problems, False

        sources: list[tuple[str, str | None, Path, str]] = []  # kind, cam, local, name
        stem = f"{_safe(sequence_id)}_{_safe(frame.frame_id)}"
        for cam_id, cam in frame.cameras.items():
            local = self._local_or_none(cam.image_uri)
            if local is None or not local.is_file():
                problems.append(
                    f"camera[{cam_id}] image file not found or unsupported: {cam.image_uri}"
                )
            else:
                sources.append(("camera", cam_id, local, f"{stem}_{_safe(cam_id)}{local.suffix}"))

        skipped_lidar = False
        if frame.lidar is not None:
            if CoordinateFrame(frame.lidar.coordinate_frame) is not CoordinateFrame.LIDAR:
                skipped_lidar = True
            else:
                lidar_path = self._local_or_none(frame.lidar.point_cloud_uri)
                if lidar_path is not None and lidar_path.is_file():
                    sources.append(("lidar", None, lidar_path, f"{stem}_lidar{lidar_path.suffix}"))
                else:
                    logger.debug(
                        "No lidar file for %s/%s: %s",
                        sequence_id, frame.frame_id, frame.lidar.point_cloud_uri,
                    )
        if problems:
            return [], problems, skipped_lidar

        # Kafka messages must validate before anything is uploaded.
        try:
            for kind, cam_id, _local, _name in sources:
                if kind == "camera":
                    msg = build_camera_message(frame, cam_id, _PENDING_URI)
                    validate_message(TOPICS["camera"], msg)
                else:
                    msg = build_lidar_message(frame, _PENDING_URI)
                    validate_message(TOPICS["lidar"], msg)
        except MessageSchemaError as exc:
            return [], [str(exc)], skipped_lidar

        items: list[tuple[str, str | None, Path]] = []
        try:
            for kind, cam_id, local, name in sources:
                items.append((kind, cam_id, self._stage(local, name)))
        except ValueError as exc:
            return [], [str(exc)], skipped_lidar
        return items, [], skipped_lidar

    @staticmethod
    def _local_or_none(uri: str) -> Path | None:
        if "#" in uri:  # container formats (e.g. Waymo) are not plain files
            return None
        try:
            return uri_to_local_path(uri)
        except ValueError:
            return None

    def _dead_letter(self, frame: SensorFrame, problems: list[str]) -> None:
        logger.warning(
            "Dropping frame %s/%s: %s", frame.sequence_id, frame.frame_id, "; ".join(problems)
        )
        ts = float(frame.timestamp)
        payload = {
            "dataset_id": frame.dataset_id,
            "sequence_id": frame.sequence_id,
            "frame_id": frame.frame_id,
            "timestamp": ts if math.isfinite(ts) else str(ts),
            "issues": list(problems),
        }
        self.producer.publish_dlq(
            TOPICS["camera"], payload, "validation_failed: " + "; ".join(problems)
        )

    # ------------------------------------------------------------------ many sequences

    def replay(
        self, sequence_ids: Sequence[str] | None = None, loops: int = 1
    ) -> list[ReplayStats]:
        """Replay sequences strictly one after another (default: the profile-capped list).

        ``loops`` passes over the whole list (0 = until KeyboardInterrupt; the stats collected
        so far are returned). Pass k shifts each sequence by k times its pass-0 period.
        """
        if loops < 0:
            raise ValueError(f"loops must be >= 0 (0 = forever), got {loops}")
        ids = list(sequence_ids) if sequence_ids is not None else self.adapter.list_sequences_capped()
        if sequence_ids is not None:
            self._check_split(ids)  # all of them, before the first one is published
        stats: list[ReplayStats] = []
        periods: dict[str, float] = {}
        passes = itertools.count() if loops == 0 else range(loops)
        try:
            for k in passes:
                for seq in ids:
                    s = self.replay_sequence(seq, loop_index=k, ts_offset=k * periods.get(seq, 0.0))
                    if k == 0:
                        periods[seq] = s.period()
                    stats.append(s)
        except KeyboardInterrupt:
            if loops != 0:
                raise
            logger.info("replay interrupted after %d sequence passes", len(stats))
        return stats


# --------------------------------------------------------------------------- CLI


class _DryRunProducer:
    """Validates and counts messages; sends nothing (no confluent_kafka, no broker)."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def _count(self, topic: str, payload: dict[str, Any]) -> None:
        validate_message(topic, payload)
        self.counts[topic] = self.counts.get(topic, 0) + 1

    def publish_camera(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        self._count(TOPICS["camera"], payload)

    def publish_lidar(self, sequence_id: str, frame_id: str, payload: dict[str, Any]) -> None:
        self._count(TOPICS["lidar"], payload)

    def publish_vehicle_state(self, payload: dict[str, Any]) -> None:
        self._count(TOPICS["vehicle"], payload)

    def publish_dlq(
        self, original_topic: str, original_payload: dict[str, Any], error: str, retry_count: int = 0
    ) -> None:
        self.counts[TOPICS["dlq"]] = self.counts.get(TOPICS["dlq"], 0) + 1

    def flush(self, timeout: float = 10.0) -> int:
        return 0


class _DryRunGateway:
    """--sink gateway --dry-run: counts POSTs, sends nothing."""

    def __init__(self) -> None:
        self.posts = 0

    def post_frame(self, **_kw: Any) -> bool:
        self.posts += 1
        return True


def _build_adapter(dataset: str, root: Path, split: str, profile: str) -> Any:
    if dataset == "carla":
        from datasets.adapters.carla.adapter import CARLAAdapter

        return CARLAAdapter(root, split=split, profile=profile)
    from datasets.adapters.kitti.adapter import KITTITrackingAdapter

    return KITTITrackingAdapter(root, split=split, profile=profile)


def kitti_motion(adapter: Any) -> Callable[[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Sequence id -> (pose 4x4, velocity) in odom for every picture; empty if the drive has no GPS/IMU file."""
    split = "testing" if adapter.split == "test" else "training"

    def load(sequence_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
        from datasets.adapters.kitti.oxts import load_ego_motion

        path = Path(adapter.root) / split / "oxts" / f"{sequence_id}.txt"
        if not path.is_file():
            logger.warning(
                "Sequence %s: no vehicle state is sent, live fusion will use nothing of it (%s is missing)", sequence_id, path
            )
            return []
        poses, velocities = load_ego_motion(adapter.root, sequence_id, split)
        return list(zip(poses, velocities, strict=True))

    return load


class _TimeScaleError(ValueError):
    pass


def _resolve_time_scale(args: argparse.Namespace, adapter: Any) -> float:
    """--time-scale if given, else a per-dataset default (frame-index timestamps need one)."""
    if args.time_scale is not None:
        return args.time_scale
    if args.dataset == "kitti_tracking":
        return 0.1  # KITTI tracking: frame index at 10 Hz
    # carla: timestamps are frame numbers; the step is the simulator's fixed_delta_seconds.
    ids = args.sequence if args.sequence else adapter.list_sequences_capped()
    deltas: set[float] = set()
    for seq in ids:
        meta = Path(adapter.root) / seq / "metadata.json"
        try:
            value = json.loads(meta.read_text()).get("fixed_delta_seconds")
        except (OSError, ValueError):
            value = None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            deltas.add(float(value))
        else:
            deltas.add(math.nan)
    if len(deltas) == 1 and not math.isnan(next(iter(deltas))):
        return next(iter(deltas))
    if math.isinf(args.speed):
        return 1.0  # pacing is disabled, the scale is irrelevant
    reason = "differs between runs" if len(deltas) > 1 else "is missing from metadata.json"
    raise _TimeScaleError(
        f"--time-scale is required for carla: 'fixed_delta_seconds' {reason} "
        "(CARLA timestamps are frame numbers). Pass --time-scale or use --speed inf."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="replay_producer",
        description="Replay dataset sequences into Kafka (sensor topics) with original pacing.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["carla", "kitti_tracking"],
        help="Sequence-structured datasets only (KITTI detection frames are not a time series).",
    )
    parser.add_argument("--root", required=True, type=Path, help="Dataset root directory.")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--profile", default="local-dev")
    parser.add_argument(
        "--sequence", action="append", default=None, help="Sequence id (repeatable); default: all."
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed; 'inf' = no pacing.")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=None,
        help="Seconds per timestamp unit. Default: kitti_tracking 0.1 (10 Hz frame index); "
        "carla: 'fixed_delta_seconds' from the runs' metadata.json (required if absent, "
        "unless --speed inf).",
    )
    parser.add_argument("--source", default="replay", help="Bronze source segment.")
    parser.add_argument(
        "--loop", type=int, default=1,
        help="Passes over the sequence list (load test); 0 = until Ctrl-C. Default 1.",
    )
    parser.add_argument(
        "--sink", choices=["kafka", "gateway"], default="kafka",
        help="kafka = MinIO + sensor topics (default); gateway = POST cameras to --gateway-url.",
    )
    parser.add_argument(
        "--gateway-url", default=os.getenv("APCL_GATEWAY_URL", "http://localhost:8080")
    )
    parser.add_argument(
        "--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count messages without Kafka or MinIO.",
    )
    parser.add_argument(
        "--augment",
        default=None,
        help="Controlled drift injection, gateway sink only: brightness=<factor in (0, 1]> "
        "darkens, blur=<sigma in (0, 20]> blurs the POSTed bytes in memory (dataset files "
        "untouched).",
    )
    parser.add_argument(
        "--replay-run-id",
        default=None,
        help="Fixed replay_run_id (prefix of every request_id; [A-Za-z0-9._-]{1,40}); "
        "default: generated.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.loop < 0:
        parser.error("--loop must be >= 0")
    augment = None
    if args.augment is not None:
        if args.sink != "gateway":
            parser.error("--augment needs --sink gateway (Bronze/Kafka data is never altered)")
        try:
            augment = parse_augment(args.augment)
        except ValueError as exc:
            parser.error(str(exc))
    if args.replay_run_id is not None:
        if args.sink != "gateway":
            parser.error("--replay-run-id needs --sink gateway")
        if not _RUN_ID_RE.fullmatch(args.replay_run_id):
            parser.error(f"--replay-run-id must match {_RUN_ID_RE.pattern}")
    gateway: Any = None
    try:
        adapter = _build_adapter(args.dataset, args.root, args.split, args.profile)
        if args.sink == "gateway":
            # Dead letters are only validated/counted (no Kafka needed for a gateway load test).
            producer = _DryRunProducer()
            store = InMemoryObjectStore()
            gateway = GatewayClient(args.gateway_url, run_id=args.replay_run_id, augment=augment)
            logger.info(
                "replay_run_id=%s (prefix of every X-Request-Id / inference log "
                "request_id of this run) augment=%s%s",
                gateway.run_id,
                augment.describe() if augment else "none",
                " (not applied: --dry-run)" if augment and args.dry_run else "",
            )
            if args.dry_run:
                gateway = _DryRunGateway()
        elif args.dry_run:
            producer: Any = _DryRunProducer()
            store: ObjectStore = InMemoryObjectStore()
        else:
            from .kafka_producer import SensorProducer

            producer = SensorProducer(bootstrap_servers=args.bootstrap, role="replay")
            store = BronzeObjectStore()
        time_scale = _resolve_time_scale(args, adapter)
        replayer = ReplayProducer(
            adapter,
            producer,
            store,
            speed=args.speed,
            time_scale=time_scale,
            source=args.source,
            gateway=gateway,
            motion=kitti_motion(adapter) if args.dataset == "kitti_tracking" and args.sink == "kafka" else None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    except _TimeScaleError as exc:
        parser.error(str(exc))
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    try:
        stats = replayer.replay(args.sequence, loops=args.loop)
    except SequenceSplitError as exc:  # other errors may come mid-publish: keep their traceback
        logger.error("%s", exc)
        return 2
    for s in stats:
        logger.info(
            "sequence=%s loop=%d frames=%d messages=%d dropped=%d max_lag_s=%.3f "
            "undelivered=%d gateway_errors=%d",
            s.sequence_id, s.loop_index, s.frames, s.messages, s.dropped, s.max_lag_s,
            s.undelivered, s.gateway_errors,
        )
    if isinstance(gateway, GatewayClient):
        logger.info("replay_run_id=%s finished", gateway.run_id)
    if args.dry_run:
        logger.info("dry-run message counts: %s", producer.counts)
    if gateway is not None and sum(s.gateway_errors for s in stats):
        logger.error("%d gateway requests failed", sum(s.gateway_errors for s in stats))
        return 1
    undelivered = sum(s.undelivered for s in stats)
    if undelivered > 0:
        logger.error("%d messages were not delivered", undelivered)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
