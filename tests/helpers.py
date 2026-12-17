"""Shared synthetic fixtures/fakes for ingestion contract, replay and golden-path tests.

Nothing here touches a network, a broker or a real dataset: PNGs are tiny files written to
tmp_path, Kafka is a recording fake, time is a fake clock.
"""

from __future__ import annotations

import json
import struct
import zlib
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from datasets.adapters.schema import (
    CameraData,
    CoordinateFrame,
    LiDARData,
    SensorFrame,
)
from datasets.adapters.uri import to_file_uri

# --------------------------------------------------------------------------- files


def write_png(path: Path, width: int = 64, height: int = 48, shade: int = 0) -> Path:
    """Write a small valid RGB PNG (no cv2 needed). `shade` varies the content per frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = b"\x00" + bytes([shade % 256, (shade * 3) % 256, 128]) * width  # filter byte + pixels
    raw = row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return path


def write_bin(path: Path, n_points: int = 8) -> Path:
    """KITTI-style (N, 4) float32 point cloud."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.arange(n_points * 4, dtype=np.float32).tobytes())
    return path


def write_carla_run(
    root: Path, scenario: str, run: str, n_frames: int, width: int = 64, height: int = 48
) -> str:
    """Write a CARLA-adapter-layout run (RGB only; no lidar dir). Returns 'scenario/run'."""
    run_dir = root / scenario / run
    for i in range(n_frames):
        write_png(run_dir / "rgb" / f"{i:08d}.png", width, height, shade=10 * i)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "camera": {
                    "width": width,
                    "height": height,
                    "intrinsic": [[50.0, 0.0, width / 2], [0.0, 50.0, height / 2], [0.0, 0.0, 1.0]],
                },
            }
        )
    )
    return f"{scenario}/{run}"


def write_kitti_tracking_seq(root: Path, seq: str, n_frames: int) -> None:
    for i in range(n_frames):
        write_png(root / "training" / "image_02" / seq / f"{i:06d}.png", 64, 48, shade=10 * i)


# --------------------------------------------------------------------------- frames


def make_frame(
    tmp_path: Path,
    sequence_id: str = "seqA",
    index: int = 0,
    *,
    timestamp: float | None = None,
    cameras: tuple[str, ...] = ("cam2",),
    lidar: bool = False,
    lidar_file_exists: bool = True,
    dataset_id: str = "fakeds",
    intrinsic: bool = True,
) -> SensorFrame:
    """A valid SensorFrame whose files really exist under tmp_path."""
    frame_id = f"{index:06d}"
    cams = {}
    for cam in cameras:
        img = write_png(tmp_path / sequence_id / cam / f"{frame_id}.png", 64, 48, shade=index * 7)
        cams[cam] = CameraData(
            image_uri=to_file_uri(img),
            width=64,
            height=48,
            intrinsic_matrix=[[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]]
            if intrinsic
            else None,
        )
    lid = None
    if lidar:
        bin_path = tmp_path / sequence_id / "velodyne" / f"{frame_id}.bin"
        if lidar_file_exists:
            write_bin(bin_path)
        lid = LiDARData(
            point_cloud_uri=to_file_uri(bin_path),
            point_cloud_format="kitti_bin",
            coordinate_frame=CoordinateFrame.LIDAR,
        )
    return SensorFrame(
        dataset_id=dataset_id,
        sequence_id=sequence_id,
        frame_id=frame_id,
        timestamp=float(index) if timestamp is None else timestamp,
        cameras=cams,
        lidar=lid,
    )


def make_invalid_frame(sequence_id: str = "seqA", index: int = 0, timestamp: float | None = None):
    """Fails validate_sensor_frame(): camera image_uri is not file://."""
    return SensorFrame(
        dataset_id="fakeds",
        sequence_id=sequence_id,
        frame_id=f"{index:06d}",
        timestamp=float(index) if timestamp is None else timestamp,
        cameras={"cam2": CameraData(image_uri="relative/not-a-uri.png", width=64, height=48)},
    )


class FakeAdapter:
    """Duck-typed DatasetAdapter: only what ReplayProducer may rely on."""

    dataset_id = "fakeds"

    def __init__(self, sequences: dict[str, list[SensorFrame]], capped: list[str] | None = None):
        self._sequences = sequences
        self._capped = capped
        self.iterated: list[str] = []

    def list_sequences(self) -> list[str]:
        return list(self._sequences)

    def list_sequences_capped(self) -> list[str]:
        return list(self._capped) if self._capped is not None else self.list_sequences()

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        self.iterated.append(sequence_id)
        yield from self._sequences[sequence_id]


# --------------------------------------------------------------------------- Kafka fake


class FakeKafkaClient:
    """Stands in for confluent_kafka.Producer: produce/poll/flush, records (key, value)."""

    def __init__(self) -> None:
        self.topics: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        self.poll_calls = 0
        self.flush_calls = 0

    def produce(self, topic: str, key: Any = None, value: Any = None, on_delivery: Any = None, **_):
        assert isinstance(value, (bytes, str)), "value must be serialised JSON, not a Python object"
        text = value.decode() if isinstance(value, bytes) else value
        key_s = key.decode() if isinstance(key, bytes) else key
        self.topics[topic].append((key_s, json.loads(text)))

    def poll(self, timeout: float = 0) -> int:
        self.poll_calls += 1
        return 0

    def flush(self, timeout: float | None = None) -> int:
        self.flush_calls += 1
        return 0

    def messages(self, topic: str) -> list[tuple[str, dict[str, Any]]]:
        return list(self.topics.get(topic, []))

    def total(self) -> int:
        return sum(len(v) for v in self.topics.values())


# --------------------------------------------------------------------------- time fakes


class FakeClock:
    """Deterministic clock: only sleep() advances it (plus explicit advance())."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def positive_sleeps(self) -> list[float]:
        return [s for s in self.sleeps if s > 1e-9]


# --------------------------------------------------------------------------- ONNX fake


class FakeOnnxSession:
    """Returns crafted YOLOv8 raw output of shape (1, 4+nc, N), nc=3 by default: rows cx, cy, w, h, 3 class scores.

    `boxes_per_call(call_index)` returns a list of (cx, cy, w, h, class_id, score) in 640-px
    input coordinates. Remaining anchors are all-zero (score 0 -> filtered by conf threshold).
    """

    N_ANCHORS = 16  # > 4+nc so postprocess detects the (1, 4+nc, N) layout

    def __init__(
        self,
        boxes_per_call,
        n_classes: int = 3,
        output_shape: list | None = None,
        transposed: bool = False,
    ) -> None:
        self._boxes_per_call = boxes_per_call
        self.n_classes = n_classes
        self.transposed = transposed  # emit (1, N, 4+nc) instead of (1, 4+nc, N)
        # What get_outputs() reports (may hold str/None dims). If it is fully static, run() also
        # emits exactly that shape; otherwise run() emits the real n_classes/transposed layout.
        self._output_shape = output_shape
        self.calls = 0

    def _static_shape(self) -> tuple[int, ...] | None:
        shp = self._output_shape
        if shp is not None and len(shp) == 3 and all(isinstance(d, (int, np.integer)) for d in shp):
            return tuple(int(d) for d in shp)
        return None

    def get_outputs(self) -> list[Any]:
        shape = self._output_shape
        if shape is None:
            c, n = 4 + self.n_classes, self.N_ANCHORS
            shape = [1, n, c] if self.transposed else [1, c, n]
        return [type("NodeArg", (), {"name": "output0", "shape": shape})()]

    def run(self, _output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        (blob,) = feeds.values()
        assert blob.ndim == 4 and blob.shape[0] == 1 and blob.shape[1] == 3
        static = self._static_shape()
        if static is not None:
            channels_last = static[1] > static[2]
            n_cls = min(static[1], static[2]) - 4
            out = np.zeros(static, dtype=np.float32)
        else:
            channels_last = self.transposed
            n_cls = self.n_classes
            c, n = 4 + n_cls, self.N_ANCHORS
            out = np.zeros((1, n, c) if channels_last else (1, c, n), dtype=np.float32)
        for i, (cx, cy, w, h, cls, score) in enumerate(self._boxes_per_call(self.calls)):
            if channels_last:
                out[0, i, :4] = (cx, cy, w, h)
                out[0, i, 4 + cls] = score
            else:
                out[0, :4, i] = (cx, cy, w, h)
                out[0, 4 + cls, i] = score
        self.calls += 1
        return [out]
