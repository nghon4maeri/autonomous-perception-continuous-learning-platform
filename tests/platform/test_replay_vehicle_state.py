"""The replay program sends the position of the vehicle with a KITTI drive: live fusion uses nothing without it."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from datasets.adapters.uri import uri_to_local_path
from src.platform.ingestion import replay_producer as rp
from src.platform.ingestion.schemas import validate_message
from tests.helpers import make_frame, write_kitti_tracking_seq

FRAMES = 4


class Producer:
    def __init__(self):
        self.sent = []

    def publish_camera(self, sequence_id, frame_id, payload):
        self.sent.append(("camera", payload))

    def publish_lidar(self, sequence_id, frame_id, payload):
        self.sent.append(("lidar", payload))

    def publish_vehicle_state(self, payload):
        validate_message("apcl.vehicle.state", payload)
        self.sent.append(("vehicle", payload))

    def publish_dlq(self, topic, payload, error, retry_count=0):
        self.sent.append(("dlq", payload))

    def flush(self, timeout=10.0):
        return 0


class Adapter:
    dataset_id, split = "fakeds", "train"

    def __init__(self, frames):
        self.frames = frames

    def list_sequences(self):
        return ["seqA"]

    list_sequences_capped = list_sequences

    def iter_frames(self, sequence_id):
        return iter(self.frames)


def motion(count=FRAMES):
    """1 m forward per picture."""
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = np.arange(count)
    return lambda sequence_id: [(pose, np.array([10.0, 0.0])) for pose in poses]


def replay(tmp_path, *, loops=1, without_picture=None, speed=math.inf, time_scale=0.1, **options):
    frames = [make_frame(tmp_path, index=i, timestamp=float(i), lidar=True) for i in range(FRAMES)]
    if without_picture is not None:
        uri_to_local_path(frames[without_picture].cameras["cam2"].image_uri).unlink()
    producer = Producer()
    replayer = rp.ReplayProducer(Adapter(frames), producer, rp.InMemoryObjectStore(), speed=speed, time_scale=time_scale, **options)
    return producer.sent, replayer.replay(["seqA"], loops=loops)


def test_the_state_goes_before_the_sensors_of_the_same_moment_in_seconds(tmp_path):
    sent, _ = replay(tmp_path, motion=motion())
    assert [kind for kind, _ in sent] == ["vehicle", "camera", "lidar"] * FRAMES
    times = [m["timestamp"] for _, m in sent]
    assert times == pytest.approx([0.0] * 3 + [0.1] * 3 + [0.2] * 3 + [0.3] * 3)
    states = [m for kind, m in sent if kind == "vehicle"]
    assert [s["pose"][0][3] for s in states] == [0, 1, 2, 3]
    assert states[0]["velocity"] == [10.0, 0.0] and states[0]["coordinate_frame"] == "odom"


def test_without_motion_nothing_changes(tmp_path):
    sent, _ = replay(tmp_path)
    assert {kind for kind, _ in sent} == {"camera", "lidar"}
    assert [m["timestamp"] for kind, m in sent if kind == "camera"] == [0.0, 1.0, 2.0, 3.0]


def test_the_second_pass_repeats_the_poses_at_later_times(tmp_path):
    sent, _ = replay(tmp_path, motion=motion(), loops=2)
    states = [m for kind, m in sent if kind == "vehicle"]
    assert [s["pose"][0][3] for s in states] == [0, 1, 2, 3] * 2
    assert [s["timestamp"] for s in states] == pytest.approx([i / 10 for i in range(2 * FRAMES)])


def test_a_short_gps_file_does_not_stop_the_sensors_but_is_reported_once(tmp_path, caplog):
    sent, _ = replay(tmp_path, motion=motion(2))
    assert caplog.text.count("no vehicle state from frame 2 on") == 1
    kinds = [kind for kind, _ in sent]
    assert kinds.count("vehicle") == 2 and kinds.count("camera") == FRAMES


def test_the_state_is_sent_also_when_the_picture_is_missing(tmp_path):
    sent, _ = replay(tmp_path, motion=motion(), without_picture=1)
    assert [kind for kind, _ in sent] == ["vehicle", "camera", "lidar", "vehicle", "dlq", *["vehicle", "camera", "lidar"] * 2]


@pytest.mark.parametrize("time_scale", [0.1, 1.0])
def test_the_playback_speed_does_not_change_the_times_in_the_messages(tmp_path, time_scale):
    waits = []
    sent, _ = replay(tmp_path, motion=motion(), speed=1.0, time_scale=time_scale, clock=lambda: sum(waits), sleep=waits.append)
    assert waits == pytest.approx([time_scale] * (FRAMES - 1))
    assert [m["timestamp"] for kind, m in sent if kind == "vehicle"] == pytest.approx([0.0, 0.1, 0.2, 0.3])


def _drive(root, oxts=True):
    write_kitti_tracking_seq(root, "0000", FRAMES)
    (root / "training" / "calib").mkdir(parents=True)
    (root / "training" / "calib" / "0000.txt").write_text("Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    if oxts:
        (root / "training" / "oxts").mkdir()
        line = "49.0 8.4 110 0 0 0 0 5" + " 0" * 22
        (root / "training" / "oxts" / "0000.txt").write_text("\n".join([line] * FRAMES))


def _adapter(root):
    from datasets.adapters.kitti.adapter import KITTITrackingAdapter

    return KITTITrackingAdapter(root, split="train", profile="local-dev")


def test_kitti_motion_reads_the_gps_file_of_the_drive(tmp_path):
    _drive(tmp_path)
    states = rp.kitti_motion(_adapter(tmp_path))("0000")
    assert len(states) == FRAMES
    assert states[0][0].shape == (4, 4) and states[0][1] == pytest.approx([5, 0])


def test_a_drive_without_a_gps_file_is_still_sent_with_a_warning(tmp_path, caplog):
    _drive(tmp_path, oxts=False)
    with caplog.at_level(logging.WARNING):
        assert rp.kitti_motion(_adapter(tmp_path))("0000") == []
    assert "live fusion will use nothing" in caplog.text


@pytest.mark.parametrize(("sink", "expected"), [("kafka", FRAMES), ("gateway", 0)])
def test_the_command_sends_the_state_to_kafka_only(tmp_path, monkeypatch, sink, expected):
    _drive(tmp_path)
    made = []
    original = rp._DryRunProducer
    monkeypatch.setattr(rp, "_DryRunProducer", lambda: made.append(original()) or made[-1])
    arguments = ["--dataset", "kitti_tracking", "--root", str(tmp_path), "--sequence", "0000", "--speed", "inf", "--dry-run"]
    assert rp.main([*arguments, "--sink", sink]) == 0
    assert made[0].counts.get("apcl.vehicle.state", 0) == expected
