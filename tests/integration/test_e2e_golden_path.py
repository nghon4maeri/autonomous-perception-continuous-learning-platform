"""Golden path (Plan 13 task 1.1): replay -> Kafka -> consumer -> inference -> tracking.

    CARLA-style synthetic run (6 frames, real PNGs)
      -> ReplayProducer -> apcl.sensor.camera  (+ InMemoryObjectStore for s3:// objects)
      -> consumer: validate, resolve object_uri, rebuild SensorFrame (file:// image_uri)
      -> InferencePublisher (fake ONNX session, REAL cv2) -> apcl.inference.results
      -> TrackManager with a REAL boxmot ByteTrack -> Annotations

The default-suite test uses an in-memory fake Kafka (no services). The @integration twin runs the
same pipeline against a real broker and skips cleanly if none is reachable.
Needs cv2 + boxmot (declared dependencies; the minimal base env lacks them -> skip there).
"""

from __future__ import annotations

import math
import os
import socket
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from datasets.adapters.carla.adapter import CARLAAdapter
from datasets.adapters.schema import CameraData, SensorFrame
from datasets.adapters.uri import to_file_uri
from datasets.adapters.validation import validate_sensor_frame
from tests.helpers import FakeKafkaClient, FakeOnnxSession, write_carla_run

N_FRAMES = 6
CAMERA_TOPIC = "apcl.sensor.camera"
INFERENCE_TOPIC = "apcl.inference.results"

Fetch = Callable[[str, str, int], list[tuple[str, dict[str, Any]]]]


def _moving_car(call_index: int) -> list[tuple]:
    """One stable Car box in 640-px input coords, drifting 8 px (= 0.8 px in a 64-px image)."""
    return [(320.0 + 8.0 * call_index, 240.0, 200.0, 160.0, 0, 0.9)]


def _rebuild_frame(msg: dict[str, Any], local_path: Path) -> SensorFrame:
    """What a downstream consumer does: s3 object_uri -> local file -> SensorFrame (camera only)."""
    return SensorFrame(
        dataset_id=msg["dataset_id"],
        sequence_id=msg["sequence_id"],
        frame_id=msg["frame_id"],
        timestamp=msg["timestamp"],
        cameras={
            msg["camera_id"]: CameraData(
                image_uri=to_file_uri(local_path),  # SensorFrame URIs are always file://
                width=msg["width"],
                height=msg["height"],
                intrinsic_matrix=msg.get("intrinsic_matrix"),
            )
        },
    )


def _longest_run_with_id(ids_per_frame: list[set[str]], track_id: str) -> int:
    best = run = 0
    for ids in ids_per_frame:
        run = run + 1 if track_id in ids else 0
        best = max(best, run)
    return best


def _run_golden_path(tmp_path: Path, producer: Any, fetch: Fetch, *, strict_order: bool) -> dict:
    # Interface imports first: a missing interface must fail loudly, not hide behind a skip.
    from src.platform.ingestion.replay_producer import InMemoryObjectStore, ReplayProducer
    from src.platform.ingestion.schemas import validate_message

    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("boxmot")
    from src.perception.detection.data_adapter import YOLO_CLASSES
    from src.perception.detection.inference_publisher import InferencePublisher
    from src.perception.tracking.track_manager import TrackManager
    from src.perception.tracking.tracker_factory import TrackerFactory

    # ---- 1. synthetic CARLA run (unique scenario so a shared real broker cannot cross-talk)
    scenario = f"golden_{uuid.uuid4().hex[:8]}"
    seq = write_carla_run(tmp_path / "carla", scenario, "run_001", n_frames=N_FRAMES)
    adapter = CARLAAdapter(tmp_path / "carla", split="train")
    assert seq in adapter.list_sequences()

    # ---- 2. replay (no pacing) into Kafka + object store
    store = InMemoryObjectStore()
    replayer = ReplayProducer(adapter, producer, store, speed=math.inf, source="golden")
    stats = replayer.replay([seq])
    producer.flush()
    assert len(stats) == 1
    assert (stats[0].sequence_id, stats[0].frames, stats[0].dropped) == (seq, N_FRAMES, 0)
    assert stats[0].messages == N_FRAMES  # camera only: the fixture has no lidar

    # ---- 3. consume camera topic: all frames, in timestamp order, valid, resolvable
    cam_msgs = fetch(CAMERA_TOPIC, seq, N_FRAMES)
    assert len(cam_msgs) == N_FRAMES, "frames lost between producer and consumer"
    timestamps = [m["timestamp"] for _, m in cam_msgs]
    if strict_order:
        assert timestamps == sorted(timestamps)
    cam_msgs = sorted(cam_msgs, key=lambda km: km[1]["timestamp"])  # partitions may interleave
    timestamps = [m["timestamp"] for _, m in cam_msgs]
    assert timestamps == [float(i) for i in range(N_FRAMES)]
    assert len({m["frame_id"] for _, m in cam_msgs}) == N_FRAMES  # no duplicates

    frames: list[SensorFrame] = []
    local_paths: list[Path] = []
    for key, msg in cam_msgs:
        validate_message(CAMERA_TOPIC, msg)
        assert key == f"{msg['sequence_id']}/{msg['frame_id']}"
        assert msg["object_uri"].startswith("s3://")
        assert msg["coordinate_frame"] == "camera"
        local = store.local_path(msg["object_uri"])
        assert local.exists()
        frame = _rebuild_frame(msg, local)
        assert validate_sensor_frame(frame) == [], validate_sensor_frame(frame)
        frames.append(frame)
        local_paths.append(local)

    # ---- 4+5. inference (fake ONNX session) + REAL ByteTrack
    publisher = InferencePublisher(
        onnx_path="fake.onnx", producer=producer, model="yolov8n", model_version="golden"
    )
    publisher._sess = FakeOnnxSession(_moving_car)
    publisher._input_name = "images"
    tracker = TrackerFactory.create("bytetrack", class_names=YOLO_CLASSES)
    manager = TrackManager(tracker=tracker, publisher=publisher)
    manager.reset()

    results = []
    for frame, local in zip(frames, local_paths, strict=True):
        img = cv2.imread(str(local))
        assert img is not None and img.shape[:2] == (48, 64)
        results.append(manager.process_frame(frame, img))
    producer.flush()

    # ---- 6. assertions
    assert len(results) == N_FRAMES
    assert [r.frame_id for r in results] == [f.frame_id for f in frames]
    for r in results:
        for ann in r.annotations:
            assert isinstance(ann.tracking_id, str)
            assert ann.tracking_id != ""
            assert ann.bbox_2d is not None
    for r in results:
        for t in r.tracks:
            assert isinstance(t.track_id, str)

    ids_per_frame = [{a.tracking_id for a in r.annotations} for r in results]
    all_ids = set().union(*ids_per_frame)
    assert len(all_ids) == 1, f"one physical object must keep one ID, got {sorted(all_ids)}"
    (the_id,) = all_ids
    assert _longest_run_with_id(ids_per_frame, the_id) >= 4

    inf_msgs = fetch(INFERENCE_TOPIC, seq, N_FRAMES)
    assert len(inf_msgs) == N_FRAMES
    inf_msgs = sorted(inf_msgs, key=lambda km: km[1]["timestamp"])
    assert [m["frame_id"] for _, m in inf_msgs] == [f.frame_id for f in frames]
    assert [m["timestamp"] for _, m in inf_msgs] == timestamps
    for _, m in inf_msgs:
        validate_message(INFERENCE_TOPIC, m)
        assert m["model_version"] == "golden"
        assert [d["class_name"] for d in m["detections"]] == ["Car"]

    return {"cam": cam_msgs, "inf": inf_msgs, "stats": stats}


# --------------------------------------------------------------------------- offline (default)


def test_golden_path_offline_fake_kafka(tmp_path):
    from src.platform.ingestion.kafka_producer import SensorProducer
    from src.platform.ingestion.schemas import validate_message

    client = FakeKafkaClient()
    producer = SensorProducer(bootstrap_servers="fake:9092", client=client, validate=True)

    def fetch(topic: str, seq: str, _n: int) -> list[tuple[str, dict[str, Any]]]:
        return [(k, v) for k, v in client.messages(topic) if v["sequence_id"] == seq]

    _run_golden_path(tmp_path, producer, fetch, strict_order=True)

    # no drops, nothing dead-lettered, nothing outside the expected topics
    assert client.messages("apcl.pipeline.dlq") == []
    assert client.messages("apcl.sensor.lidar") == []
    assert set(client.topics) == {CAMERA_TOPIC, INFERENCE_TOPIC}
    assert len(client.messages(CAMERA_TOPIC)) == N_FRAMES
    assert len(client.messages(INFERENCE_TOPIC)) == N_FRAMES
    # every message on every topic validates against its schema
    for topic, msgs in client.topics.items():
        for _key, payload in msgs:
            validate_message(topic, payload)
    # one replay flush + our explicit flushes; the fake sees at least the replay's
    assert client.flush_calls >= 1


# --------------------------------------------------------------------------- real broker


def _broker_reachable(bootstrap: str, timeout: float = 1.0) -> bool:
    first = bootstrap.split(",")[0].strip().removeprefix("PLAINTEXT://")
    host, _, port = first.rpartition(":")
    try:
        with socket.create_connection((host or first, int(port or 9092)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


@pytest.mark.integration
def test_golden_path_real_kafka(tmp_path):
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    if not _broker_reachable(bootstrap):
        pytest.skip(f"Kafka broker not reachable at {bootstrap} (start it; this test never does)")
    confluent_kafka = pytest.importorskip("confluent_kafka")

    from src.platform.ingestion.kafka_login import kafka_login
    from src.platform.ingestion.kafka_producer import SensorProducer
    from src.platform.ingestion.schemas import validate_message

    if not os.getenv("APCL_KAFKA_ADMIN_PASSWORD"):
        pytest.skip("no Kafka login: load .env")
    consumer = None
    try:
        consumer = confluent_kafka.Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": f"apcl-golden-{uuid.uuid4().hex[:8]}",
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
            | kafka_login("admin", bootstrap)
        )
        # Start at the current end of each partition: the dev broker is shared with replays and
        # demos (tens of thousands of older messages), which the 30 s fetch deadline cannot skip.
        start = []
        # whole-cluster metadata: a per-topic request could auto-create a missing topic
        cluster = consumer.list_topics(timeout=10).topics
        for topic in (CAMERA_TOPIC, INFERENCE_TOPIC):
            meta = cluster.get(topic)
            if meta is None or meta.error is not None or not meta.partitions:
                pytest.fail(
                    f"topic {topic} missing on {bootstrap}: run scripts/init_kafka_topics.py"
                )
            for part in meta.partitions:
                tp = confluent_kafka.TopicPartition(topic, part)
                offsets = consumer.get_watermark_offsets(tp, timeout=10)
                if offsets is None:  # documented: None on timeout
                    pytest.fail(f"watermark query timed out for {topic}[{part}]")
                _low, high = offsets
                start.append(confluent_kafka.TopicPartition(topic, part, high))
        consumer.assign(start)
        seen: dict[str, list[tuple[str, dict[str, Any]]]] = {CAMERA_TOPIC: [], INFERENCE_TOPIC: []}

        def fetch(topic: str, seq: str, n: int) -> list[tuple[str, dict[str, Any]]]:
            import json

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if len([1 for _, v in seen[topic] if v["sequence_id"] == seq]) >= n:
                    break
                msg = consumer.poll(1.0)
                if msg is None or msg.error():
                    continue
                payload = json.loads(msg.value())
                seen.setdefault(msg.topic(), []).append((msg.key().decode(), payload))
            return [(k, v) for k, v in seen[topic] if v["sequence_id"] == seq]

        producer = SensorProducer(bootstrap_servers=bootstrap, role="admin")
        out = _run_golden_path(tmp_path, producer, fetch, strict_order=False)
        for topic in (CAMERA_TOPIC, INFERENCE_TOPIC):
            for _key, payload in out["cam"] if topic == CAMERA_TOPIC else out["inf"]:
                validate_message(topic, payload)
    finally:
        if consumer is not None:
            consumer.close()
