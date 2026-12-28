"""ReplayProducer unit tests (Plan 13 task 1.1). Deterministic: fake clock/sleep, no broker,
no MinIO, no real sleeping. KITTI is never needed; fixtures are tiny synthetic files."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from tests.helpers import (
    FakeAdapter,
    FakeClock,
    make_frame,
    make_invalid_frame,
    write_bin,
    write_carla_run,
    write_kitti_tracking_seq,
)


@pytest.fixture()
def rp():
    from src.platform.ingestion import replay_producer

    return replay_producer


@pytest.fixture()
def schemas():
    from src.platform.ingestion import schemas as mod

    return mod


class RecordingProducer:
    """Duck-typed SensorProducer: records every call in order. `publish_cost` simulates slow
    downstream by advancing the fake clock on each sensor publish."""

    def __init__(self, clock: FakeClock | None = None, publish_cost: float = 0.0):
        self.events: list[tuple] = []
        self._clock = clock
        self._cost = publish_cost

    def _tick(self) -> None:
        if self._clock is not None and self._cost:
            self._clock.advance(self._cost)

    def publish_camera(self, sequence_id, frame_id, payload):
        self.events.append(("camera", sequence_id, frame_id, payload))
        self._tick()

    def publish_lidar(self, sequence_id, frame_id, payload):
        self.events.append(("lidar", sequence_id, frame_id, payload))
        self._tick()

    def publish_dlq(self, original_topic, original_payload, error, retry_count=0):
        self.events.append(("dlq", original_topic, original_payload, error, retry_count))

    def flush(self, timeout=10.0):
        self.events.append(("flush",))

    def of(self, kind: str) -> list[tuple]:
        return [e for e in self.events if e[0] == kind]


def _seq(tmp_path, seq="seqA", n=3, **kw):
    return [make_frame(tmp_path, sequence_id=seq, index=i, **kw) for i in range(n)]


def _replayer(rp, adapter, producer=None, store=None, clock=None, **kw):
    clock = clock or FakeClock()
    producer = producer or RecordingProducer(clock)
    store = store or rp.InMemoryObjectStore()
    kw.setdefault("speed", math.inf)
    r = rp.ReplayProducer(adapter, producer, store, clock=clock, sleep=clock.sleep, **kw)
    return r, producer, store, clock


# ------------------------------------------------------------------ constructor validation


class TestConstruction:
    @pytest.mark.parametrize("speed", [0, -1, -0.5])
    def test_non_positive_speed_rejected(self, rp, speed):
        with pytest.raises(ValueError):
            rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore(),
                              speed=speed)

    @pytest.mark.parametrize("time_scale", [0, -0.1])
    def test_non_positive_time_scale_rejected(self, rp, time_scale):
        with pytest.raises(ValueError):
            rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore(),
                              time_scale=time_scale)

    def test_inf_speed_and_defaults_accepted(self, rp):
        rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore(),
                          speed=math.inf)
        rp.ReplayProducer(FakeAdapter({}), RecordingProducer(), rp.InMemoryObjectStore())

    def test_replay_stats_dataclass(self, rp):
        s = rp.ReplayStats(sequence_id="a", frames=1, messages=2, dropped=0, max_lag_s=0.0)
        assert (s.sequence_id, s.frames, s.messages, s.dropped, s.max_lag_s) == ("a", 1, 2, 0, 0.0)


# ------------------------------------------------------------------ pacing


class TestPacing:
    @pytest.mark.parametrize(
        ("speed", "time_scale", "timestamps", "expected_sleeps"),
        [
            (1.0, 1.0, [0.0, 1.0, 2.0], [1.0, 1.0]),
            (2.0, 0.1, [100.0, 101.0, 103.0], [0.05, 0.10]),  # cumulative target, first ts offset
            (4.0, 1.0, [0.0, 2.0, 4.0, 6.0], [0.5, 0.5, 0.5]),
            (1.0, 0.1, [0, 1, 2, 3], [0.1, 0.1, 0.1]),  # KITTI: frame index, 10 Hz
            (0.5, 0.1, [0, 1], [0.2]),  # slow motion
            (1.0, 1.0, [5.0, 5.0, 6.0], [1.0]),  # equal timestamps: no wait
        ],
    )
    def test_sleep_durations_follow_timestamps(
        self, rp, tmp_path, speed, time_scale, timestamps, expected_sleeps
    ):
        frames = [make_frame(tmp_path, index=i, timestamp=t) for i, t in enumerate(timestamps)]
        r, _, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=speed,
                                   time_scale=time_scale)
        stats = r.replay_sequence("seqA")
        assert clock.positive_sleeps() == pytest.approx(expected_sleeps, abs=1e-6)
        assert stats.max_lag_s == pytest.approx(0.0, abs=1e-9)

    def test_defaults_are_realtime_one_second_per_unit(self, rp, tmp_path):
        frames = [make_frame(tmp_path, index=i, timestamp=t) for i, t in enumerate([0.0, 2.0])]
        r, _, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=1.0)
        r.replay_sequence("seqA")
        assert clock.positive_sleeps() == pytest.approx([2.0])

    def test_infinite_speed_never_sleeps(self, rp, tmp_path):
        frames = [make_frame(tmp_path, index=i, timestamp=i * 1000.0) for i in range(5)]
        r, _, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=math.inf)
        stats = r.replay_sequence("seqA")
        assert clock.sleeps == []
        assert stats.frames == 5
        assert stats.max_lag_s == pytest.approx(0.0, abs=1e-9)

    def test_first_frame_is_not_delayed(self, rp, tmp_path):
        frames = [make_frame(tmp_path, index=0, timestamp=1_700_000_000.0)]
        r, _, _, clock = _replayer(rp, FakeAdapter({"seqA": frames}), speed=1.0)
        r.replay_sequence("seqA")
        assert clock.positive_sleeps() == []

    def test_late_frames_are_not_slept_and_lag_is_recorded(self, rp, tmp_path):
        clock = FakeClock()
        producer = RecordingProducer(clock, publish_cost=1.5)  # each publish takes 1.5 s
        frames = [make_frame(tmp_path, index=i, timestamp=float(i)) for i in range(3)]
        r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), producer=producer, clock=clock,
                               speed=1.0, time_scale=1.0)
        stats = r.replay_sequence("seqA")
        # frame0 @0 (done 1.5) | frame1 due 1.0 -> late 0.5 (done 3.0) | frame2 due 2.0 -> late 1.0
        assert clock.positive_sleeps() == []
        assert stats.max_lag_s == pytest.approx(1.0)

    def test_partial_wait_when_slightly_early(self, rp, tmp_path):
        clock = FakeClock()
        producer = RecordingProducer(clock, publish_cost=0.4)
        frames = [make_frame(tmp_path, index=i, timestamp=float(i)) for i in range(3)]
        r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), producer=producer, clock=clock,
                               speed=1.0, time_scale=1.0)
        r.replay_sequence("seqA")
        # frame1 due 1.0, now 0.4 -> sleep 0.6 (now 1.0, +0.4); frame2 due 2.0, now 1.4 -> 0.6
        assert clock.positive_sleeps() == pytest.approx([0.6, 0.6])


# ------------------------------------------------------------------ temporal order


class TestTemporalOrder:
    def test_decreasing_timestamp_raises(self, rp, tmp_path):
        frames = [make_frame(tmp_path, index=i, timestamp=t) for i, t in enumerate([0, 2, 1])]
        r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        with pytest.raises(ValueError, match=r"(?i)timestamp|order"):
            r.replay_sequence("seqA")

    def test_equal_timestamps_allowed(self, rp, tmp_path):
        frames = [make_frame(tmp_path, index=i, timestamp=t) for i, t in enumerate([0, 1, 1, 2])]
        r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        assert r.replay_sequence("seqA").frames == 4

    def test_frames_published_in_adapter_order(self, rp, tmp_path):
        frames = _seq(tmp_path, n=5)
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        r.replay_sequence("seqA")
        assert [e[2] for e in prod.of("camera")] == [f.frame_id for f in frames]


# ------------------------------------------------------------------ validation / DLQ


class TestInvalidFrames:
    def test_invalid_frame_goes_to_dlq_and_is_not_published(self, rp, tmp_path):
        frames = [
            make_frame(tmp_path, index=0),
            make_invalid_frame(index=1),
            make_frame(tmp_path, index=2),
        ]
        spy = _SpyStore(rp)
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), store=spy)
        stats = r.replay_sequence("seqA")

        assert [e[2] for e in prod.of("camera")] == ["000000", "000002"]
        (dlq,) = prod.of("dlq")
        _, topic, payload, error, _retry = dlq
        assert topic == "apcl.sensor.camera"
        assert isinstance(error, str)
        assert error.startswith("validation_failed")
        assert isinstance(payload, dict)
        assert payload["sequence_id"] == "seqA"
        assert payload["frame_id"] == "000001"
        json.dumps(payload)  # DLQ payload must be JSON-serialisable
        assert (stats.frames, stats.messages, stats.dropped) == (3, 2, 1)
        assert len(spy.puts) == 2  # nothing uploaded for the dropped frame

    def test_all_valid_means_no_dlq(self, rp, tmp_path):
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path)}))
        stats = r.replay_sequence("seqA")
        assert prod.of("dlq") == []
        assert stats.dropped == 0


# ------------------------------------------------------------------ messages


class _SpyStore:
    def __init__(self, rp):
        self._inner = rp.InMemoryObjectStore()
        self.puts: list[tuple[Path, str, str]] = []

    def put_file(self, local_path, *, dataset_id, source):
        self.puts.append((Path(local_path), dataset_id, source))
        return self._inner.put_file(local_path, dataset_id=dataset_id, source=source)

    def local_path(self, uri):
        return self._inner.local_path(uri)


class TestMessages:
    def test_one_camera_message_per_camera(self, rp, schemas, tmp_path):
        frames = _seq(tmp_path, n=2, cameras=("cam2", "cam3"))
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        stats = r.replay_sequence("seqA")
        cams = prod.of("camera")
        assert len(cams) == 4
        assert sorted({e[3]["camera_id"] for e in cams}) == ["cam2", "cam3"]
        assert [e[3]["camera_id"] for e in cams[:2]] == ["cam2", "cam3"]
        assert len({e[3]["object_uri"] for e in cams}) == 4
        assert (stats.frames, stats.messages) == (2, 4)
        for e in cams:
            schemas.validate_message("apcl.sensor.camera", e[3])

    def test_lidar_message_when_bin_exists(self, rp, schemas, tmp_path):
        frames = _seq(tmp_path, n=2, lidar=True)
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        stats = r.replay_sequence("seqA")
        lidars = prod.of("lidar")
        assert len(lidars) == 2
        assert (stats.frames, stats.messages) == (2, 4)  # 2 camera + 2 lidar
        for e in lidars:
            schemas.validate_message("apcl.sensor.lidar", e[3])
            assert e[3]["object_uri"].endswith(".bin")
            assert e[3]["coordinate_frame"] == "lidar"

    def test_carla_lidar_is_published_only_after_its_conversion(self, rp, tmp_path):
        from datasets.adapters.carla.adapter import CARLAAdapter
        from datasets.adapters.carla.lidar import convert_run

        sequence = write_carla_run(tmp_path, "town01", "run_001", n_frames=1)
        write_bin(tmp_path / sequence / "lidar" / "00000000.bin")
        for converted in (False, True):
            if converted:
                convert_run(tmp_path / sequence)
            r, prod, _, _ = _replayer(rp, CARLAAdapter(tmp_path, split="train"))
            r.replay_sequence(sequence)
            assert [e[3]["coordinate_frame"] for e in prod.of("lidar")] == (["lidar"] if converted else [])
            assert len(prod.of("camera")) == 1

    def test_no_lidar_message_when_bin_missing_and_frame_not_dropped(self, rp, tmp_path):
        frames = _seq(tmp_path, n=2, lidar=True, lidar_file_exists=False)
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        stats = r.replay_sequence("seqA")
        assert prod.of("lidar") == []
        assert len(prod.of("camera")) == 2
        assert stats.dropped == 0

    def test_no_lidar_message_without_lidar(self, rp, tmp_path):
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path)}))
        r.replay_sequence("seqA")
        assert prod.of("lidar") == []

    def test_object_uri_is_s3_and_resolves_to_original_file(self, rp, schemas, tmp_path):
        frames = _seq(tmp_path, n=2, lidar=True)
        r, prod, store, _ = _replayer(rp, FakeAdapter({"seqA": frames}))
        r.replay_sequence("seqA")
        for e in prod.of("camera") + prod.of("lidar"):
            uri = e[3]["object_uri"]
            assert uri.startswith("s3://apcl-raw/fakeds/replay/")
            local = store.local_path(uri)
            assert local.exists()
            assert uri.endswith("/" + local.name)
        cam0 = prod.of("camera")[0]
        src = Path(frames[0].cameras["cam2"].image_uri.removeprefix("file://"))
        assert store.local_path(cam0[3]["object_uri"]).read_bytes() == src.read_bytes()

    def test_source_is_forwarded_to_the_store(self, rp, tmp_path):
        spy = _SpyStore(rp)
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path, n=1)}), store=spy,
                                  source="smoke")
        r.replay_sequence("seqA")
        assert spy.puts and all(p[1:] == ("fakeds", "smoke") for p in spy.puts)
        assert prod.of("camera")[0][3]["object_uri"].startswith("s3://apcl-raw/fakeds/smoke/")

    def test_message_timestamp_is_the_original_frame_timestamp(self, rp, tmp_path):
        stamps = [1734424800.125, 1734424800.225, 1734424800.325]
        frames = [make_frame(tmp_path, index=i, timestamp=t, lidar=True)
                  for i, t in enumerate(stamps)]
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": frames}), speed=math.inf)
        r.replay_sequence("seqA")
        assert [e[3]["timestamp"] for e in prod.of("camera")] == stamps
        assert [e[3]["timestamp"] for e in prod.of("lidar")] == stamps  # not wall-clock time

    def test_publish_keys_match_sequence_and_frame(self, rp, tmp_path):
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path, n=2)}))
        r.replay_sequence("seqA")
        for e in prod.of("camera"):
            assert e[1] == e[3]["sequence_id"] == "seqA"
            assert e[2] == e[3]["frame_id"]

    def test_works_with_real_sensor_producer_and_fake_client(self, rp, tmp_path):
        from src.platform.ingestion.kafka_producer import SensorProducer
        from tests.helpers import FakeKafkaClient

        client = FakeKafkaClient()
        producer = SensorProducer(bootstrap_servers="x:1", client=client, validate=True)
        r, _, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path, n=3, lidar=True)}),
                               producer=producer)
        stats = r.replay_sequence("seqA")
        assert len(client.messages("apcl.sensor.camera")) == 3
        assert len(client.messages("apcl.sensor.lidar")) == 3
        assert client.messages("apcl.sensor.camera")[0][0] == "seqA/000000"
        assert client.flush_calls == 1
        assert stats.messages == 6


# ------------------------------------------------------------------ sequence handling


class TestSequences:
    def test_flush_once_per_sequence_after_its_messages(self, rp, tmp_path):
        r, prod, _, _ = _replayer(rp, FakeAdapter({"seqA": _seq(tmp_path, "seqA", 3)}))
        r.replay_sequence("seqA")
        assert len(prod.of("flush")) == 1
        assert prod.events[-1] == ("flush",)

    def test_replay_goes_sequence_by_sequence(self, rp, tmp_path):
        adapter = FakeAdapter({"seqA": _seq(tmp_path, "seqA", 3), "seqB": _seq(tmp_path, "seqB", 2)})
        r, prod, _, _ = _replayer(rp, adapter)
        stats = r.replay()
        assert [s.sequence_id for s in stats] == ["seqA", "seqB"]
        assert [(s.frames, s.messages) for s in stats] == [(3, 3), (2, 2)]
        kinds = [(e[0], e[1]) if e[0] == "camera" else (e[0],) for e in prod.events]
        assert kinds == [("camera", "seqA")] * 3 + [("flush",)] + [("camera", "seqB")] * 2 + [
            ("flush",)
        ]
        assert adapter.iterated == ["seqA", "seqB"]

    def test_replay_defaults_to_capped_sequence_list(self, rp, tmp_path):
        adapter = FakeAdapter(
            {"seqA": _seq(tmp_path, "seqA", 1), "seqB": _seq(tmp_path, "seqB", 1),
             "seqC": _seq(tmp_path, "seqC", 1)},
            capped=["seqA", "seqB"],
        )
        r, _, _, _ = _replayer(rp, adapter)
        assert [s.sequence_id for s in r.replay()] == ["seqA", "seqB"]

    def test_explicit_sequence_outside_the_split_is_rejected_before_replay(self, rp, tmp_path):
        adapter = FakeAdapter({"seqA": _seq(tmp_path, "seqA", 1)})
        r, prod, _, _ = _replayer(rp, adapter)
        with pytest.raises(ValueError, match="seqVal are not in split"):
            r.replay(["seqA", "seqVal"])
        with pytest.raises(rp.SequenceSplitError):
            r.replay_sequence("seqVal")  # the direct call is guarded too
        assert prod.events == [] and adapter.iterated == []  # nothing was published

    def test_cli_rejects_tracking_val_sequence_in_train_split(self, rp, tmp_path, caplog):
        (tmp_path / "training" / "image_02" / "0017").mkdir(parents=True)
        rc = rp.main(["--dataset", "kitti_tracking", "--root", str(tmp_path), "--split", "train",
                      "--sequence", "0017", "--dry-run"])
        assert rc == 2 and "0017 are not in split 'train'" in caplog.text

    def test_cli_does_not_report_a_mid_replay_error_as_a_rejected_sequence(
        self, rp, tmp_path, monkeypatch
    ):
        def boom(self, *a, **kw):
            raise ValueError("augment failed")

        monkeypatch.setattr(rp.ReplayProducer, "replay", boom)
        with pytest.raises(ValueError, match="augment failed"):
            rp.main(["--dataset", "kitti_tracking", "--root", str(tmp_path), "--split", "train",
                     "--dry-run"])

    def test_replay_explicit_sequence_ids(self, rp, tmp_path):
        adapter = FakeAdapter({"seqA": _seq(tmp_path, "seqA", 1), "seqB": _seq(tmp_path, "seqB", 1)})
        r, prod, _, _ = _replayer(rp, adapter)
        stats = r.replay(["seqB"])
        assert [s.sequence_id for s in stats] == ["seqB"]
        assert {e[1] for e in prod.of("camera")} == {"seqB"}

    def test_pacing_restarts_per_sequence(self, rp, tmp_path):
        stamps = [1000.0, 1001.0]
        adapter = FakeAdapter({
            "seqA": [make_frame(tmp_path, "seqA", i, timestamp=t) for i, t in enumerate(stamps)],
            "seqB": [make_frame(tmp_path, "seqB", i, timestamp=t) for i, t in enumerate(stamps)],
        })
        r, _, _, clock = _replayer(rp, adapter, speed=1.0)
        r.replay()
        assert clock.positive_sleeps() == pytest.approx([1.0, 1.0])  # no catch-up burst for B

    def test_decreasing_timestamp_in_second_sequence_does_not_hide_first(self, rp, tmp_path):
        bad = [make_frame(tmp_path, "seqB", i, timestamp=t) for i, t in enumerate([3.0, 1.0])]
        adapter = FakeAdapter({"seqA": _seq(tmp_path, "seqA", 2), "seqB": bad})
        r, prod, _, _ = _replayer(rp, adapter)
        with pytest.raises(ValueError):
            r.replay()
        assert len([e for e in prod.of("camera") if e[1] == "seqA"]) == 2  # A fully replayed


# ------------------------------------------------------------------ object stores


class TestObjectStores:
    def test_in_memory_store_uri_layout(self, rp, tmp_path):
        import hashlib

        f = tmp_path / "frame_000001.png"
        f.write_bytes(b"png-bytes")
        store = rp.InMemoryObjectStore()
        uri = store.put_file(f, dataset_id="kitti", source="replay")
        sha8 = hashlib.sha256(b"png-bytes").hexdigest()[:8]
        assert uri == f"s3://apcl-raw/kitti/replay/{sha8}/frame_000001.png"
        assert store.local_path(uri) == f

    def test_in_memory_store_is_content_addressed_and_idempotent(self, rp, tmp_path):
        a, b = tmp_path / "a.png", tmp_path / "b.png"
        a.write_bytes(b"one")
        b.write_bytes(b"two")
        store = rp.InMemoryObjectStore()
        assert store.put_file(a, dataset_id="d", source="s") == store.put_file(
            a, dataset_id="d", source="s"
        )
        assert store.put_file(a, dataset_id="d", source="s") != store.put_file(
            b, dataset_id="d", source="s"
        )

    def test_in_memory_store_unknown_uri_raises(self, rp):
        with pytest.raises((KeyError, FileNotFoundError, ValueError)):
            rp.InMemoryObjectStore().local_path("s3://apcl-raw/none/none/00000000/x.png")

    def test_bronze_store_wraps_bronze_writer(self, rp, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        from botocore.exceptions import ClientError

        from src.platform.storage.bronze_writer import BronzeWriter

        client = MagicMock()
        client.head_object.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"
        )
        client.exceptions.ClientError = ClientError
        monkeypatch.setattr("src.platform.storage.bronze_writer.get_client", lambda role: client)

        f = tmp_path / "000000.png"
        f.write_bytes(b"\x89PNG-fake")
        store = rp.BronzeObjectStore(BronzeWriter(dataset_id="kitti_tracking", source="replay"))
        uri = store.put_file(f, dataset_id="kitti_tracking", source="replay")

        assert uri.startswith("s3://apcl-raw/kitti_tracking/replay/")
        assert uri.endswith("/000000.png")
        kwargs = client.put_object.call_args[1]
        assert kwargs["Bucket"] == "apcl-raw"
        assert kwargs["Body"].getvalue() == b"\x89PNG-fake"
        assert uri == f"s3://apcl-raw/{kwargs['Key']}"

    def test_bronze_store_is_idempotent_on_existing_object(self, rp, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        from src.platform.storage.bronze_writer import BronzeWriter

        client = MagicMock()
        client.head_object.return_value = {"ContentLength": 3}
        monkeypatch.setattr("src.platform.storage.bronze_writer.get_client", lambda role: client)
        f = tmp_path / "x.bin"
        f.write_bytes(b"abc")
        store = rp.BronzeObjectStore(BronzeWriter(dataset_id="d", source="replay"))
        uri1 = store.put_file(f, dataset_id="d", source="replay")
        uri2 = store.put_file(f, dataset_id="d", source="replay")
        assert uri1 == uri2
        client.put_object.assert_not_called()


# ------------------------------------------------------------------ CLI


class TestCli:
    def test_dry_run_carla_fixture_returns_zero_without_broker(self, rp, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "confluent_kafka", None)  # any import would fail
        root = tmp_path / "carla"
        write_carla_run(root, "clear_noon", "run_001", n_frames=4)
        rc = rp.main(["--dataset", "carla", "--root", str(root), "--dry-run", "--speed", "inf"])
        assert rc == 0

    def test_dry_run_selects_sequences(self, rp, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "confluent_kafka", None)
        root = tmp_path / "carla"
        write_carla_run(root, "clear_noon", "run_001", n_frames=2)
        write_carla_run(root, "rain", "run_002", n_frames=2)
        rc = rp.main([
            "--dataset", "carla", "--root", str(root), "--dry-run", "--speed", "inf",
            "--sequence", "rain/run_002",
        ])
        assert rc == 0

    def test_dry_run_kitti_tracking_with_time_scale(self, rp, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "confluent_kafka", None)
        root = tmp_path / "kitti"
        write_kitti_tracking_seq(root, "0000", n_frames=3)
        rc = rp.main([
            "--dataset", "kitti_tracking", "--root", str(root), "--split", "train",
            "--sequence", "0000", "--speed", "inf", "--time-scale", "0.1", "--dry-run",
        ])
        assert rc == 0

    def test_unknown_dataset_is_rejected_by_argparse(self, rp, tmp_path):
        with pytest.raises(SystemExit) as ei:
            rp.main(["--dataset", "oxford_robotcar", "--root", str(tmp_path), "--dry-run"])
        assert ei.value.code == 2

    def test_missing_required_args_exit_2(self, rp):
        with pytest.raises(SystemExit) as ei:
            rp.main([])
        assert ei.value.code == 2
