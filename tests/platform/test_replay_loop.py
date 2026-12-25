"""Task 3.2: replay_producer --loop (unique IDs across passes) and --sink gateway."""

from __future__ import annotations

import math
import urllib.error
from pathlib import Path

import pytest

from tests.helpers import FakeAdapter, FakeClock, make_frame
from tests.platform.test_replay_producer import RecordingProducer


@pytest.fixture()
def rp():
    from src.platform.ingestion import replay_producer

    return replay_producer


def _adapter(tmp_path, seqs=("seqA",), n=3):
    return FakeAdapter({
        s: [make_frame(tmp_path / s, sequence_id=s, index=i, timestamp=float(i)) for i in range(n)]
        for s in seqs
    })


def _replayer(rp, adapter, **kw):
    clock = FakeClock()
    producer = kw.pop("producer", None) or RecordingProducer(clock)
    store = rp.InMemoryObjectStore()
    kw.setdefault("speed", math.inf)
    r = rp.ReplayProducer(adapter, producer, store, clock=clock, sleep=clock.sleep, **kw)
    return r, producer, store, clock


# ------------------------------------------------------------------ frame-id helpers


def test_loop_frame_id_round_trip(rp):
    assert rp.loop_frame_id("000007", 0) == "000007"  # pass 0 = old behaviour
    assert rp.loop_frame_id("000007", 3) == "000007__L3"
    assert rp.parse_loop_frame_id("000007__L3") == ("000007", 3)
    assert rp.parse_loop_frame_id("000007") == ("000007", 0)


def test_negative_loop_index_rejected(rp):
    with pytest.raises(ValueError):
        rp.loop_frame_id("000001", -1)


# ------------------------------------------------------------------ --loop


def test_two_loops_have_unique_frame_ids_and_object_uris(rp, tmp_path):
    r, producer, _store, _ = _replayer(rp, _adapter(tmp_path, seqs=("seqA", "seqB")))
    stats = r.replay(loops=2)
    cams = producer.of("camera")
    assert len(cams) == 2 * 2 * 3
    keys = [(e[1], e[2]) for e in cams]
    assert len(set(keys)) == len(keys)
    uris = [e[3]["object_uri"] for e in cams]
    assert len(set(uris)) == len(uris)  # Bronze is never overwritten across passes
    assert [s.loop_index for s in stats] == [0, 0, 1, 1]
    assert {e[2] for e in cams if e[1] == "seqA"} >= {"000000", "000000__L1"}


def test_timestamps_monotonic_across_loop_boundary(rp, tmp_path):
    r, producer, _, _ = _replayer(rp, _adapter(tmp_path, n=3))
    r.replay(loops=3)
    ts = [e[3]["timestamp"] for e in producer.of("camera")]
    # period = span (2) + step (1) = 3
    assert ts == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def test_pacing_kept_inside_each_loop(rp, tmp_path):
    r, _, _, clock = _replayer(rp, _adapter(tmp_path, n=3), speed=1.0, time_scale=0.1)
    r.replay(loops=2)
    assert clock.sleeps == pytest.approx([0.1, 0.1, 0.1, 0.1])  # restarts per sequence/pass


def test_loops_must_be_non_negative(rp, tmp_path):
    r, *_ = _replayer(rp, _adapter(tmp_path))
    with pytest.raises(ValueError):
        r.replay(loops=-1)


def test_cli_dry_run_two_loops(rp, tmp_path, caplog):
    from tests.helpers import write_kitti_tracking_seq

    root = tmp_path / "kitti"
    write_kitti_tracking_seq(root, "0000", n_frames=2)
    caplog.set_level("INFO")
    rc = rp.main(["--dataset", "kitti_tracking", "--root", str(root), "--split", "train",
                  "--dry-run", "--speed", "inf", "--loop", "2"])
    assert rc == 0
    assert "'apcl.sensor.camera': 4" in caplog.text


# ------------------------------------------------------------------ --sink gateway


class RecordingGateway:
    def __init__(self, ok=True):
        self.calls: list[dict] = []
        self.ok = ok

    def post_frame(self, **kw) -> bool:
        self.calls.append(kw)
        return self.ok


def test_gateway_sink_posts_cameras_and_skips_kafka_and_store(rp, tmp_path):
    gw = RecordingGateway()
    r, producer, store, _ = _replayer(rp, _adapter(tmp_path, n=2), gateway=gw)
    stats = r.replay(loops=2)
    assert producer.of("camera") == []
    assert store._paths == {}
    assert [c["frame_id"] for c in gw.calls] == ["000000", "000001", "000000__L1", "000001__L1"]
    assert all(Path(c["image_path"]).is_file() for c in gw.calls)
    assert {c["camera_id"] for c in gw.calls} == {"cam2"}
    assert sum(s.messages for s in stats) == 4
    assert sum(s.gateway_errors for s in stats) == 0


def test_gateway_failures_counted_not_raised(rp, tmp_path):
    r, *_ = _replayer(rp, _adapter(tmp_path, n=2), gateway=RecordingGateway(ok=False))
    stats = r.replay()
    assert stats[0].gateway_errors == 2 and stats[0].messages == 0


class _Resp:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gateway_client_request_shape(rp, tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG fake")
    seen = {}

    def opener(req, timeout):
        seen.update(url=req.full_url, data=req.data, headers=dict(req.header_items()),
                    method=req.get_method(), timeout=timeout)
        return _Resp(200)

    client = rp.GatewayClient("http://gw:8080/", timeout=2.0, opener=opener, run_id="R1")
    assert client.post_frame(sequence_id="0017", frame_id="000001__L1", camera_id="cam2",
                             timestamp=4.0, image_path=img)
    assert seen["method"] == "POST"
    assert seen["url"].startswith("http://gw:8080/v1/detect?")
    assert "frame_id=000001__L1" in seen["url"] and "sequence_id=0017" in seen["url"]
    assert seen["data"] == b"\x89PNG fake"
    assert seen["headers"]["Content-type"] == "image/png"
    assert seen["headers"]["X-request-id"] == "R1/0017/000001__L1/cam2"
    assert seen["timeout"] == 2.0


def test_gateway_client_network_error_returns_false(rp, tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")

    def opener(req, timeout):
        raise urllib.error.URLError("refused")

    client = rp.GatewayClient("http://gw:8080", opener=opener)
    assert client.post_frame(sequence_id="s", frame_id="f", camera_id="c", timestamp=0.0,
                             image_path=img) is False


def test_gateway_client_rejects_non_http_url(rp):
    with pytest.raises(ValueError):
        rp.GatewayClient("file:///etc/passwd")


def test_cli_gateway_dry_run(rp, tmp_path, caplog):
    from tests.helpers import write_kitti_tracking_seq

    root = tmp_path / "kitti"
    write_kitti_tracking_seq(root, "0000", n_frames=2)
    caplog.set_level("INFO")
    rc = rp.main(["--dataset", "kitti_tracking", "--root", str(root), "--split", "train",
                  "--dry-run", "--speed", "inf", "--loop", "2", "--sink", "gateway"])
    assert rc == 0
    assert "loop=1" in caplog.text and "gateway_errors=0" in caplog.text


def test_cli_rejects_negative_loop(rp, tmp_path):
    with pytest.raises(SystemExit):
        rp.main(["--dataset", "kitti_tracking", "--root", str(tmp_path), "--loop", "-1"])


def test_replay_run_id_format_and_validation(rp):
    rid = rp.new_replay_run_id(now=0.0)
    assert rid.startswith("19700101T000000Z-") and len(rid) == 23
    assert rp.GatewayClient("http://gw").run_id != rp.GatewayClient("http://gw").run_id
    for bad in ("", "a/b", "x" * 41, "a b"):
        with pytest.raises(ValueError):
            rp.GatewayClient("http://gw", run_id=bad)


def test_request_id_dedup_across_runs_and_redelivery(rp, tmp_path):
    """Different replay runs of the same frame survive the log monitor's request_id dedup;
    a Kafka redelivery inside one run (same request_id) is still dropped, in-batch and on read."""
    pytest.importorskip("pyarrow")
    from src.platform.monitoring.log_monitor_service import read_logs
    from tests.platform.test_log_monitor import _log, _monitor, _rec

    a = rp.GatewayClient("http://gw", run_id="runA")
    b = rp.GatewayClient("http://gw", run_id="runB")
    rid_a = a.request_id("0017", "000001", "cam2")
    rid_b = b.request_id("0017", "000001", "cam2")
    assert rid_a != rid_b and rid_a == a.request_id("0017", "000001", "cam2")

    mon, store = _monitor(tmp_path)
    res = mon.process_batch([_rec(0, _log(rid_a)), _rec(1, _log(rid_a))])  # redelivery, run A
    assert res.rows == 1 and res.duplicates == 1
    mon.process_batch([_rec(1, _log(rid_a)), _rec(2, _log(rid_b))])  # redelivery + run B
    assert sorted(read_logs(store)["request_id"]) == sorted([rid_a, rid_b])


def test_gateway_client_sends_the_configured_token(rp, tmp_path, monkeypatch):
    monkeypatch.delenv("APCL_GATEWAY_TOKEN_FILE", raising=False)
    monkeypatch.setenv("APCL_GATEWAY_TOKEN", "a-test-token-0123456789")
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    seen = []

    def opener(req, timeout):
        seen.append(req.get_header("Authorization"))
        return _Resp(200)

    client = rp.GatewayClient("http://gw:8080", opener=opener)
    client.post_frame(sequence_id="s", frame_id="f", camera_id="c", timestamp=0.0, image_path=img)
    assert seen == ["Bearer a-test-token-0123456789"]
