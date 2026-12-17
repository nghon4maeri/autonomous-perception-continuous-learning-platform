"""Regression tests for review findings on the replay producer (task 1.1)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from tests.helpers import (
    FakeAdapter,
    make_frame,
    write_carla_run,
    write_kitti_tracking_seq,
)
from tests.platform.test_replay_producer import RecordingProducer, _replayer, _SpyStore


@pytest.fixture()
def rp():
    from src.platform.ingestion import replay_producer

    return replay_producer


def _no_sensor_issues(monkeypatch, rp):
    """Simulate validate_sensor_frame missing a problem that the Kafka schema catches."""
    monkeypatch.setattr(rp, "validate_sensor_frame", lambda *a, **k: [])


# ------------------------------------------------------------- 1: validate messages before upload


def test_message_schema_failure_dead_letters_before_any_upload(rp, tmp_path, monkeypatch):
    _no_sensor_issues(monkeypatch, rp)
    frames = [
        make_frame(tmp_path, index=0, timestamp=0.0),
        make_frame(tmp_path, index=1, timestamp=-1.0, lidar=True),  # negative ts: schema rejects
        make_frame(tmp_path, index=2, timestamp=2.0),
    ]
    spy = _SpyStore(rp)
    r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), store=spy)
    # replay must not crash and must keep going (ts order: use a fresh ordered list)
    frames[1].timestamp = 0.5
    frames[1].frame_id = ""  # schema: frame_id minLength 1
    stats = r.replay_sequence("seqA")
    assert [e[2] for e in prod.of("camera")] == ["000000", "000002"]
    assert len(prod.of("dlq")) == 1
    assert prod.of("dlq")[0][3].startswith("validation_failed")
    assert (stats.frames, stats.dropped) == (3, 1)
    assert len(spy.puts) == 2  # nothing uploaded for the rejected frame (neither camera nor lidar)


def test_lidar_message_failure_drops_whole_frame_before_upload(rp, tmp_path, monkeypatch):
    _no_sensor_issues(monkeypatch, rp)
    frame = make_frame(tmp_path, index=0, lidar=True)
    frame.lidar.point_cloud_format = ""  # lidar schema: minLength 1; camera message is fine
    spy = _SpyStore(rp)
    r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": [frame]}), store=spy)
    stats = r.replay_sequence("seqA")
    assert spy.puts == []
    assert prod.of("camera") == [] and prod.of("lidar") == []
    assert stats.dropped == 1 and len(prod.of("dlq")) == 1


# ------------------------------------------------------------- 2: path traversal


def test_hostile_frame_id_stays_inside_staging(rp, tmp_path):
    frames = [make_frame(tmp_path, index=0, lidar=True)]
    frames[0].frame_id = "../../evil"
    spy = _SpyStore(rp)
    r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), store=spy)
    r.replay_sequence("seqA")
    staging = r._staging.resolve()
    assert spy.puts
    for path, _d, _s in spy.puts:
        assert Path(os.path.normpath(path)).parent == staging
    assert not (tmp_path / "evil").exists()
    assert not list(staging.parent.glob("evil*"))


def test_stage_rejects_names_that_escape(rp):
    r = rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore())
    src = Path(__file__)
    for name in ["../evil.png", "a/b.png", "..", ""]:
        with pytest.raises(ValueError):
            r._stage(src, name)


def test_escape_attempt_is_dead_lettered_not_raised(rp, tmp_path, monkeypatch):
    frames = [make_frame(tmp_path, index=0)]
    r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
    monkeypatch.setattr(rp, "_safe", lambda s: "../" + s)
    stats = r.replay_sequence("seqA")
    assert stats.dropped == 1 and prod.of("camera") == []


# ------------------------------------------------------------- 3: staging links


def test_stage_never_writes_through_existing_link(rp, tmp_path):
    src = tmp_path / "src.png"
    src.write_bytes(b"real")
    r = rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore())
    r._stage(src, "warmup.png")  # creates staging dir
    victim = tmp_path / "victim.txt"
    dst = r._staging / "x.png"
    os.symlink(victim, dst)  # dangling link planted at the staging name
    out = r._stage(src, "x.png")
    assert not victim.exists()
    assert out.read_bytes() == b"real"


def test_stage_replaces_stale_link_to_other_content(rp, tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"AAA")
    b.write_bytes(b"BBB")
    r = rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore())
    assert r._stage(a, "n.png").read_bytes() == b"AAA"
    assert r._stage(b, "n.png").read_bytes() == b"BBB"
    assert a.read_bytes() == b"AAA"


def test_stage_copy_fallback_does_not_follow_dst(rp, tmp_path, monkeypatch):
    src = tmp_path / "src.png"
    src.write_bytes(b"real")
    r = rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore())
    r._stage(src, "warmup.png")
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep")
    os.symlink(victim, r._staging / "y.png")

    def no_symlink(*_a, **_k):
        raise OSError("symlinks unsupported")

    monkeypatch.setattr(os, "symlink", no_symlink)
    out = r._stage(src, "y.png")
    assert victim.read_bytes() == b"keep"
    assert out.read_bytes() == b"real" and not out.is_symlink()


# ------------------------------------------------------------- 4: non-finite timestamps


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_timestamp_is_dead_lettered_without_sleep(rp, tmp_path, bad):
    frames = [
        make_frame(tmp_path, index=0, timestamp=0.0),
        make_frame(tmp_path, index=1, timestamp=bad),
        make_frame(tmp_path, index=2, timestamp=1.0),
    ]
    r, prod, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=1.0)
    stats = r.replay_sequence("seqA")
    assert [e[2] for e in prod.of("camera")] == ["000000", "000002"]
    assert stats.dropped == 1
    assert clock.positive_sleeps() == pytest.approx([1.0])
    (dlq,) = prod.of("dlq")
    json.dumps(dlq[2], allow_nan=False)  # DLQ payload strictly JSON-serialisable


def test_non_finite_first_frame_does_not_poison_pacing(rp, tmp_path):
    frames = [
        make_frame(tmp_path, index=0, timestamp=math.nan),
        make_frame(tmp_path, index=1, timestamp=5.0),
        make_frame(tmp_path, index=2, timestamp=6.0),
    ]
    r, prod, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=1.0)
    stats = r.replay_sequence("seqA")
    assert stats.frames == 3 and stats.dropped == 1
    assert clock.positive_sleeps() == pytest.approx([1.0])


# ------------------------------------------------------------- 7: CLI time-scale resolution


@pytest.fixture()
def captured(rp, monkeypatch):
    seen = {}
    real = rp.ReplayProducer

    class Spy(real):
        def __init__(self, *a, **k):
            seen.update(k)
            super().__init__(*a, **k)

    monkeypatch.setattr(rp, "ReplayProducer", Spy)
    return seen


def test_kitti_tracking_default_time_scale_is_10hz(rp, tmp_path, captured):
    root = tmp_path / "kitti"
    write_kitti_tracking_seq(root, "0000", n_frames=2)
    rc = rp.main(["--dataset", "kitti_tracking", "--root", str(root), "--sequence", "0000",
                  "--speed", "inf", "--dry-run"])
    assert rc == 0
    assert captured["time_scale"] == pytest.approx(0.1)


def test_explicit_time_scale_wins(rp, tmp_path, captured):
    root = tmp_path / "kitti"
    write_kitti_tracking_seq(root, "0000", n_frames=2)
    rp.main(["--dataset", "kitti_tracking", "--root", str(root), "--sequence", "0000",
             "--speed", "inf", "--time-scale", "0.5", "--dry-run"])
    assert captured["time_scale"] == 0.5


def test_carla_time_scale_from_fixed_delta_seconds(rp, tmp_path, captured):
    root = tmp_path / "carla"
    seq = write_carla_run(root, "clear", "run_001", n_frames=2)
    meta = root / seq / "metadata.json"
    data = json.loads(meta.read_text())
    data["fixed_delta_seconds"] = 0.05
    meta.write_text(json.dumps(data))
    rc = rp.main(["--dataset", "carla", "--root", str(root), "--dry-run", "--speed", "2"])
    assert rc == 0
    assert captured["time_scale"] == pytest.approx(0.05)


def test_carla_without_fixed_delta_and_finite_speed_exits_2(rp, tmp_path, capsys):
    root = tmp_path / "carla"
    write_carla_run(root, "clear", "run_001", n_frames=2)
    with pytest.raises(SystemExit) as ei:
        rp.main(["--dataset", "carla", "--root", str(root), "--dry-run", "--speed", "1"])
    assert ei.value.code == 2
    assert "time-scale" in capsys.readouterr().err


def test_carla_conflicting_fixed_delta_exits_2(rp, tmp_path):
    root = tmp_path / "carla"
    for run, delta in [("run_001", 0.05), ("run_002", 0.1)]:
        seq = write_carla_run(root, "clear", run, n_frames=1)
        meta = root / seq / "metadata.json"
        d = json.loads(meta.read_text())
        d["fixed_delta_seconds"] = delta
        meta.write_text(json.dumps(d))
    with pytest.raises(SystemExit) as ei:
        rp.main(["--dataset", "carla", "--root", str(root), "--dry-run", "--speed", "1"])
    assert ei.value.code == 2


# ------------------------------------------------------------- 8: delivery accounting


class _FlushReturns(RecordingProducer):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def flush(self, timeout=10.0):
        super().flush(timeout)
        return self.n


def test_replay_stats_undelivered_defaults_to_zero(rp):
    assert rp.ReplayStats("a", 1, 1, 0, 0.0).undelivered == 0


def test_replay_stats_records_undelivered_from_flush(rp, tmp_path):
    r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": [make_frame(tmp_path, index=0)]}),
                           producer=_FlushReturns(3))
    assert r.replay_sequence("seqA").undelivered == 3


def test_cli_returns_1_when_anything_undelivered(rp, tmp_path, monkeypatch):
    root = tmp_path / "kitti"
    write_kitti_tracking_seq(root, "0000", n_frames=2)
    monkeypatch.setattr(rp._DryRunProducer, "flush", lambda self, timeout=10.0: 2)
    rc = rp.main(["--dataset", "kitti_tracking", "--root", str(root), "--sequence", "0000",
                  "--speed", "inf", "--dry-run"])
    assert rc == 1
