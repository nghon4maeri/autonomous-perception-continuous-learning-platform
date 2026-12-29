"""One small picture for an alert: what the camera saw when it went off.

The logs of the last minutes (Silver) say which picture; it comes from ``apcl-raw``. Two S3 identities, each with only its
own bucket: ``silver`` for the logs, ``reader`` for the pictures, which can read and list ``apcl-raw`` but not write
(``configs/docker/seaweedfs-compose.yml``).

An alert must not wait for its picture: every read has a short timeout, ``for_alert`` and ``for_sample`` give up after
``deadline_s``, and every problem ends in ``None``, i.e. an alert as text. Logs carry ``object_uri`` when the camera stream
wrote them, or the gateway with ``--sample-rate``.
"""

from __future__ import annotations

import logging
import re
import struct
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

logger = logging.getLogger(__name__)

RAW_BUCKET = "apcl-raw"
READ_TIMEOUT_S = 3.0
DEADLINE_S = 10.0
MAX_IMAGE_BYTES = 20 * 2**20
MAX_PIXELS = 40_000_000  # a small file can hold a picture that needs gigabytes
MAX_WIDTH = 960
MAX_JPEG_BYTES = 256 * 1024
MAX_AGE_S = 900.0  # the drift window (600 s), the delay of the log monitor and the waiting times of the alert rules
SLOW_MS = 100.0  # the threshold of GatewayP99LatencyHigh
NEWEST_OBJECTS = 16  # per Kafka partition and day: MAX_AGE_S, as the log monitor writes one a minute
REFERENCE_WAIT_S = 3.0
TRIES = 3  # pictures of failed requests are often the broken ones

DRIFT_ALERTS = frozenset({"APCLInputDrift"})
ERROR_ALERTS = frozenset({"GatewayErrorRateHigh", "CameraPicturesWithoutResult"})
SLOW_ALERTS = frozenset({"GatewayP99LatencyHigh"})
SPIKE_ALERTS = frozenset({"LatencySpikes", "latency_spike"})

_ADDRESS = re.compile(rf"s3://{RAW_BUCKET}/(.+)")
_PART = re.compile(r"part-(p\d+)-(\d+)-\d+\.parquet$")
_JPEG_SIZES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def key_of(uri: Any) -> str:
    """Key in ``apcl-raw``; ``ValueError`` for any other place. The address comes from a log, so it is not trusted."""
    match = _ADDRESS.fullmatch(uri) if isinstance(uri, str) else None
    # HTTP clients resolve "..", which could lead out of the bucket.
    if match is None or not match[1].isprintable() or {".", "..", ""} & set(match[1].split("/")):
        raise ValueError(f"not a picture in {RAW_BUCKET}")
    return match[1]


def _pixels(data: bytes) -> int:
    """Width x height by the header of a PNG or JPEG, before anything is unpacked."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return width * height
    if data[:2] == b"\xff\xd8":
        at = 2
        while at + 9 <= len(data) and data[at] == 0xFF:
            marker = data[at + 1]
            if marker == 0xFF:  # filling
                at += 1
                continue
            if marker in _JPEG_SIZES:
                height, width = struct.unpack(">HH", data[at + 5 : at + 9])
                return width * height
            if marker < 0xC0 or 0xD0 <= marker <= 0xD9:  # no length follows; none belongs before the size
                break
            at += 2 + struct.unpack(">H", data[at + 2 : at + 4])[0]
    raise ValueError("neither a PNG nor a JPEG")


def decode(data: bytes) -> np.ndarray:
    import cv2
    import numpy as np

    if not 0 < _pixels(data) <= MAX_PIXELS:
        raise ValueError("the picture has too many pixels")
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if picture is None or not picture.size:
        raise ValueError("not a picture")
    return picture


def _panel(picture: np.ndarray, lines: Sequence[str], width: int) -> np.ndarray:
    """The picture ``width`` wide with ``lines`` in its upper left corner."""
    import cv2

    height = min(max(1, round(picture.shape[0] * width / picture.shape[1])), 2 * width)
    out = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
    font, scale, step = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 18
    # The font has no letters beyond ASCII.
    lines = ["".join(c if " " <= c <= "~" else "?" for c in line)[: max(1, width // 8)] for line in lines]
    if lines:
        wide = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines) + 12
        box = out[: step * len(lines) + 6, :wide]
        box[:] = box // 4
    for i, line in enumerate(lines):
        cv2.putText(out, line, (6, step * (i + 1) - 3), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def to_jpeg(picture: np.ndarray) -> bytes:
    """At most ``MAX_WIDTH`` wide and ``MAX_JPEG_BYTES`` large."""
    import cv2

    width = min(picture.shape[1], MAX_WIDTH)
    for quality in (80, 65, 50, 35):
        shape = (width, max(1, round(picture.shape[0] * width / picture.shape[1])))
        small = picture if width == picture.shape[1] else cv2.resize(picture, shape, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(data) <= MAX_JPEG_BYTES:
            return data.tobytes()
        width = max(1, width * 3 // 4)
    raise ValueError("the picture does not get small enough")


def side_by_side(reference: np.ndarray, current: np.ndarray, left: Sequence[str], right: Sequence[str]) -> np.ndarray:
    import numpy as np

    width = (MAX_WIDTH - 4) // 2
    panels = [_panel(reference, left, width), _panel(current, right, width)]
    out = np.full((max(p.shape[0] for p in panels), 2 * width + 4, 3), 255, np.uint8)
    out[: panels[0].shape[0], :width] = panels[0]
    out[: panels[1].shape[0], width + 4 :] = panels[1]
    return out


def _number(row: Mapping[str, Any], name: str, form: str = ".1f") -> str:
    value = row.get(name)
    return format(value, form) if isinstance(value, (int, float)) and value == value else "?"


def _frame(row: Mapping[str, Any]) -> str:
    return f"{row.get('sequence_id')}/{row.get('frame_id')}"


def _look(row: Mapping[str, Any]) -> str:
    return f"brightness {_number(row, 'brightness')}  blur_score {_number(row, 'blur_score', '.0f')}"


class _Newest:
    """A log store that only shows the newest objects of each partition, so that ``read_logs`` stays quick."""

    def __init__(self, store: Any) -> None:
        self.store, self.get = store, store.get

    def list(self, prefix: str) -> list[str]:
        parts: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for key in self.store.list(prefix):
            if match := _PART.search(key):
                parts[match[1]].append((int(match[2]), key))
        return sorted(key for found in parts.values() for _, key in sorted(found)[-NEWEST_OBJECTS:])


class AlertImages:
    def __init__(
        self, logs: Any, raw: Any, *, reference_run_id: str | None = None, reference_dt: str | None = None,
        deadline_s: float = DEADLINE_S, clock: Callable[[], float] = time.time,
    ) -> None:
        """``logs``: store of the Silver logs (``list``/``get``). ``raw``: S3 client that reads ``apcl-raw``."""
        self.logs, self.raw = logs, raw
        self.reference_run_id, self.reference_dt = reference_run_id, reference_dt
        self.deadline_s, self.clock = deadline_s, clock
        self._references: Future[pd.DataFrame] | None = None
        self._loader = ThreadPoolExecutor(1, thread_name_prefix="alert-reference")
        # One at a time: it bounds the memory, and a store that hangs holds up one thread and not one per alert.
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="alert-images")
        self._free = threading.Semaphore(1)

    @classmethod
    def from_env(cls, **kw: Any) -> AlertImages:
        from src.platform.monitoring.log_monitor_service import S3ObjectStore
        from src.platform.storage.minio_client import get_client

        silver = S3ObjectStore(client=get_client("silver", timeout_s=READ_TIMEOUT_S))
        return cls(silver, get_client("reader", timeout_s=READ_TIMEOUT_S), **kw)

    def prepare(self) -> None:
        """Start to read the logs of the reference run, a whole day, which can take longer than an alert may wait. What was
        found is kept; after an error or without a picture the next call tries again."""
        if not (self.reference_run_id and self.reference_dt):
            return
        last = self._references
        if last is None or (last.done() and (last.exception() is not None or last.result().empty)):
            self._references = self._loader.submit(self._read_references)

    def _read_references(self) -> pd.DataFrame:
        from src.platform.monitoring.log_monitor_service import PREFIX, read_logs

        df = read_logs(self.logs, f"{PREFIX}/dt={self.reference_dt}")
        df = df[df["request_id"].str.startswith(f"{self.reference_run_id}/", na=False)]
        return df[df["object_uri"].notna() & (df["status"] == "ok") & df["brightness"].notna()]

    def for_alert(self, alertname: str) -> bytes | None:
        """JPEG for a Prometheus alert, or None if there is nothing to show."""
        return self._in_time(lambda end: self._for_alert(alertname, end))

    def for_sample(self, uri: str, lines: Sequence[str] = ()) -> bytes | None:
        """JPEG of one picture that is already known."""
        return self._in_time(lambda end: to_jpeg(_panel(*self._single(uri, lines))))

    def _in_time(self, make: Callable[[float], bytes | None]) -> bytes | None:
        if not self._free.acquire(timeout=self.deadline_s):
            logger.warning("no picture for the alert: the one before it still takes")
            return None
        end = time.monotonic() + self.deadline_s

        def work() -> bytes | None:
            try:
                return make(end)
            finally:
                self._free.release()

        try:
            return self._worker.submit(work).result(timeout=self.deadline_s)
        except FutureTimeout:
            logger.warning("no picture for the alert: not ready after %.0f s", self.deadline_s)
        except Exception as exc:
            logger.warning("no picture for the alert: %s", type(exc).__name__)
            logger.debug("no picture for the alert", exc_info=True)
        return None

    def _single(self, uri: str, lines: Sequence[str]) -> tuple[np.ndarray, Sequence[str], int]:
        picture = self._picture(uri)
        return picture, lines, min(picture.shape[1], MAX_WIDTH)

    def _picture(self, uri: str) -> np.ndarray:
        answer = self.raw.get_object(Bucket=RAW_BUCKET, Key=key_of(uri))
        body = answer["Body"]
        try:
            data = b"" if answer.get("ContentLength", 0) > MAX_IMAGE_BYTES else body.read(MAX_IMAGE_BYTES + 1)
        finally:
            body.close()
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError("the picture is empty or too large")
        return decode(data)

    def _recent(self) -> pd.DataFrame:
        """Rows of the last ``MAX_AGE_S`` with a picture, newest first."""
        import pandas as pd

        from src.platform.monitoring.log_monitor_service import PREFIX, read_logs

        now = self.clock()
        days = {datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d") for t in (now, now - MAX_AGE_S)}
        df = pd.concat([read_logs(_Newest(self.logs), f"{PREFIX}/dt={day}") for day in sorted(days)], ignore_index=True)
        df = df[df["object_uri"].notna() & (df["timestamp"] >= now - MAX_AGE_S) & (df["timestamp"] <= now + 60)]
        return df.sort_values("timestamp", ascending=False, kind="stable")

    def _for_alert(self, alertname: str, end: float) -> bytes | None:
        known = DRIFT_ALERTS | ERROR_ALERTS | SLOW_ALERTS | SPIKE_ALERTS
        if alertname not in known:
            return None
        rows = self._recent()
        spike = rows["anomalies"].map(lambda flags: flags is not None and "latency_spike" in list(flags)).astype(bool)
        if alertname in DRIFT_ALERTS:
            if self.reference_run_id:
                rows = rows[~rows["request_id"].str.startswith(f"{self.reference_run_id}/", na=False)]
            rows = rows[rows["status"] == "ok"]
        elif alertname in ERROR_ALERTS:
            rows = rows[rows["status"] != "ok"]
        elif alertname in SLOW_ALERTS:
            rows = rows[spike | (rows["latency_ms"] > SLOW_MS)]
        else:
            rows = rows[spike]
        for row in rows.head(TRIES).to_dict("records"):
            if time.monotonic() >= end:
                break
            try:
                picture = self._picture(row["object_uri"])
            except Exception as exc:
                logger.warning("cannot show one picture of the alert: %s", type(exc).__name__)
                continue
            if alertname in DRIFT_ALERTS:
                return self._drift(row, picture, end)
            flags = ", ".join(row["anomalies"]) if row["anomalies"] is not None else ""
            lines = [f"{row['status']}  latency {_number(row, 'latency_ms')} ms", f"flags: {flags or 'none'}", _frame(row)]
            return to_jpeg(_panel(picture, lines, min(picture.shape[1], MAX_WIDTH)))
        return None

    def _drift(self, row: Mapping[str, Any], picture: np.ndarray, end: float) -> bytes:
        try:
            if time.monotonic() < end and (reference := self._reference(row, end)) is not None:
                other = self._picture(reference["object_uri"])
                left = ["Reference", _look(reference), _frame(reference)]
                return to_jpeg(side_by_side(other, picture, left, ["Current", _look(row), _frame(row)]))
        except Exception as exc:
            logger.warning("no reference picture: %s", type(exc).__name__)
        return to_jpeg(_panel(picture, ["Current", _look(row), _frame(row)], min(picture.shape[1], MAX_WIDTH)))

    def _reference(self, row: Mapping[str, Any], end: float) -> dict[str, Any] | None:
        """The same frame of the reference run, or else the one of ordinary brightness."""
        if not (self.reference_run_id and self.reference_dt):
            return None
        self.prepare()
        assert self._references is not None
        df = self._references.result(timeout=max(0.0, min(REFERENCE_WAIT_S, (end - time.monotonic()) / 2)))
        if df.empty:
            return None
        frame = str(row.get("frame_id")).split("__L")[0]
        same = df[(df["sequence_id"] == row.get("sequence_id")) & (df["frame_id"].str.split("__L").str[0] == frame)]
        if not same.empty:
            return same.iloc[0].to_dict()
        return df.loc[(df["brightness"] - df["brightness"].median()).abs().idxmin()].to_dict()
