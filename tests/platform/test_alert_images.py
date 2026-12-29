"""The picture of an alert, from stored logs and pictures. No network."""

import io
import struct
import threading
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.platform.monitoring.log_monitor_service import LocalObjectStore, _to_parquet, object_key
from src.platform.observability import alert_images as mod
from src.platform.observability.alert_images import AlertImages, key_of

NOW = 1_798_545_600.0  # 2026-12-29 12:00 UTC
REF = "p3-ref"


def png(value=100, size=(375, 1242)):
    return cv2.imencode(".png", np.full((*size, 3), value, np.uint8))[1].tobytes()


def noise():
    return np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)


class Raw:
    def __init__(self, **objects):
        self.objects, self.asked = objects, []

    def get_object(self, Bucket, Key):
        assert Bucket == "apcl-raw"
        self.asked.append(Key)
        data = self.objects[Key]
        if isinstance(data, Exception):
            raise data
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}


def row(rid, key, *, ts=NOW - 60, status="ok", brightness=100.0, latency=20.0, flags=(), frame="000001"):
    return {
        "request_id": rid, "timestamp": ts, "dt": "2026-12-29", "model": "m", "model_version": "v", "latency_ms": latency,
        "status": status, "object_uri": key and f"s3://apcl-raw/{key}", "width": 1242, "height": 375, "brightness": brightness,
        "blur_score": 300.0, "sequence_id": "0019", "frame_id": frame, "loop_index": 0, "vlm_model": None, "vlm_scene_tags": None,
        "vlm_hazard": None, "vlm_ood": None, "kafka_partition": 0, "kafka_offset": 0, "anomalies": list(flags),
    }


def logs(tmp_path, rows, dt="2026-12-29", first=0):
    store = LocalObjectStore(tmp_path)
    for i, r in enumerate(rows):
        r["kafka_offset"] = first + i
    store.put(object_key("inference-logs", dt, 0, first, first + len(rows)), _to_parquet(rows))
    return store


def images(store, raw, **kw):
    return AlertImages(store, raw, clock=lambda: NOW, **kw)


def seen(jpeg):
    assert jpeg[:2] == b"\xff\xd8" and len(jpeg) <= 256 * 1024
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1] <= 960
    return picture


def test_drift_shows_the_same_frame_of_the_reference_next_to_the_current_one(tmp_path):
    logs(tmp_path, [row(f"{REF}/0019/000001/cam2", "ref-same", ts=1.0), row(f"{REF}/0019/000002/cam2", "ref-other", ts=1.0, frame="000002")],
         dt="2026-12-20")
    store = logs(tmp_path, [row("stream-a", "old", ts=NOW - 120), row("stream-b", "new", brightness=40.0, frame="000001__L3"), row("stream-c", None, ts=NOW)])
    raw = Raw(**{"ref-same": png(200), "ref-other": png(1), "old": png(1), "new": png(40)})
    picture = seen(images(store, raw, reference_run_id=REF, reference_dt="2026-12-20").for_alert("APCLInputDrift"))
    assert raw.asked == ["new", "ref-same"]
    assert abs(int(picture[-5, 200].mean()) - 200) < 5 and abs(int(picture[-5, 800].mean()) - 40) < 5


@pytest.mark.parametrize("reference", [{}, {"reference_run_id": REF, "reference_dt": "2026-12-20"}])
def test_drift_without_a_reference_picture_shows_the_current_one(tmp_path, reference):
    store = logs(tmp_path, [row("stream-b", "new")])
    picture = seen(images(store, Raw(new=png(40)), **reference).for_alert("APCLInputDrift"))
    assert abs(int(picture[-5, 200].mean()) - 40) < 5 and picture.shape == (290, 960, 3)


@pytest.mark.parametrize(("alert", "expected"), [
    ("GatewayErrorRateHigh", "failed"), ("GatewayP99LatencyHigh", "slow"), ("latency_spike", "spike"), ("LatencySpikes", "spike"),
])
def test_other_alerts_show_the_newest_request_of_their_kind(tmp_path, alert, expected):
    store = logs(tmp_path, [
        row("a", "spike", ts=NOW - 90, latency=90.0, flags=["latency_spike"]), row("b", "failed", ts=NOW - 80, status="error"),
        row("c", "slow", ts=NOW - 70, latency=400.0), row("d", "fine", ts=NOW - 10),
    ])
    raw = Raw(spike=png(), failed=png(), slow=png(), fine=png())
    assert seen(images(store, raw).for_alert(alert)) is not None and raw.asked == [expected]


def test_a_broken_picture_is_passed_over(tmp_path):
    store = logs(tmp_path, [row("a", "good", ts=NOW - 90, status="error"), row("b", "broken", status="error")])
    raw = Raw(good=png(), broken=b"nothing")
    assert images(store, raw).for_alert("GatewayErrorRateHigh") and raw.asked == ["broken", "good"]


def test_no_picture_means_none(tmp_path):
    empty = images(LocalObjectStore(tmp_path / "none"), Raw())
    assert empty.for_alert("APCLInputDrift") is None and empty.for_alert("GatewayLogDropping") is None
    store = logs(tmp_path, [row("a", None), row("b", "old", ts=NOW - 3600), row("c", "gone")])
    raw = Raw(gone=ConnectionError("S3 away"))
    assert images(store, raw).for_alert("APCLInputDrift") is None and raw.asked == ["gone"]


def test_a_store_that_hangs_does_not_hold_up_the_alert():
    release = threading.Event()

    asked = []

    class Hangs:
        get = None

        def list(self, prefix):
            asked.append(prefix)
            release.wait(5)
            return []

    made = images(Hangs(), Raw(), deadline_s=0.05)
    assert made.for_alert("APCLInputDrift") is None and made.for_alert("APCLInputDrift") is None
    release.set()
    made._worker.shutdown(wait=True)
    assert len(asked) == 1  # the second alert did not queue up behind the first


@pytest.mark.parametrize("uri", [
    "s3://apcl-silver/x", "s3://apcl-raw", "s3://apcl-raw/", "s3://apcl-raw-2/x", "file:///etc/passwd", "https://apcl-raw/x", " s3://apcl-raw/x",
    "s3://apcl-raw/../apcl-silver/x", "s3://apcl-raw/a/./b", "s3://apcl-raw/a//b", "s3://apcl-raw/a\nb", "s3://apcl-raw/a\n", None, 3,
])
def test_only_pictures_of_the_raw_bucket(uri):
    with pytest.raises(ValueError):
        key_of(uri)
    raw = Raw()
    assert images(None, raw).for_sample(uri) is None and raw.asked == []


def test_large_files_and_pictures_are_refused():
    header = struct.pack(">IIBBBBB", 60000, 60000, 8, 2, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + header + struct.pack(">I", zlib.crc32(b"IHDR" + header))
    raw = Raw(bomb=bomb, large=bytes(mod.MAX_IMAGE_BYTES + 1), empty=b"")
    for key in raw.objects:
        assert images(None, raw).for_sample(f"s3://apcl-raw/{key}") is None
    with pytest.raises(ValueError, match="pixels"):
        mod.decode(bomb)


def test_every_picture_gets_small_enough():
    picture = noise()  # the hardest to compress
    for data in (cv2.imencode(".jpg", picture)[1].tobytes(), cv2.imencode(".png", picture)[1].tobytes()):
        assert mod._pixels(data) == 1920 * 1080
        seen(images(None, Raw(x=data)).for_sample("s3://apcl-raw/x", ["latency_spike 12%", "chữ"]))
    seen(mod.to_jpeg(mod.side_by_side(picture, picture[:, :300], ["Reference"], ["Current"])))


def test_only_the_newest_objects_of_each_partition_are_read(tmp_path):
    store = LocalObjectStore(tmp_path)
    for p in (0, 1):
        for i in range(20):
            store.put(object_key("inference-logs", "2026-12-29", p, i * 10, i * 10 + 9), b"")
    keys = mod._Newest(store).list("inference-logs/")
    assert len(keys) == 2 * mod.NEWEST_OBJECTS and keys[-1].endswith("p001-000000000190-000000000199.parquet")


def test_the_pictures_are_read_without_the_right_to_write(monkeypatch):
    from src.platform.storage import minio_client

    asked = []
    monkeypatch.setattr(minio_client, "get_client", lambda role, **kw: asked.append((role, kw["timeout_s"])) or role)
    made = AlertImages.from_env()
    assert made.raw == "reader" and made.logs.client == "silver" and {t for _, t in asked} == {3.0}
    compose = Path(mod.__file__).parents[3] / "configs/docker/seaweedfs-compose.yml"
    reader = compose.read_text().split('"name": "apcl-reader"')[1].split("}")[2]
    assert '"Read:apcl-raw"' in reader and "Write" not in reader and "Admin" not in reader


@pytest.mark.parametrize("marker", [b"\xff\x00", b"\xff\x01", b"\xff\x02", b"\xff\xd0", b"\xff\xd7"])
def test_a_marker_without_a_length_cannot_hide_the_size(marker):
    small = b"\xff\xc0\x00\x11\x08\x00\x01\x00\x01" + bytes(12)
    with pytest.raises(ValueError):
        mod._pixels(b"\xff\xd8" + marker + b"\x00\x02" + small)


def test_a_slow_reference_does_not_cost_the_current_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "REFERENCE_WAIT_S", 0.05)
    logs(tmp_path, [row(f"{REF}/0019/000001/cam2", "ref", ts=1.0)], dt="2026-12-20")
    store, release, get = logs(tmp_path, [row("stream-a", "new")]), threading.Event(), LocalObjectStore.get

    def slow(self, key):
        if "2026-12-20" in key:
            release.wait(5)
        return get(self, key)

    monkeypatch.setattr(LocalObjectStore, "get", slow)
    raw = Raw(new=png(40), ref=png(200))
    made = images(store, raw, reference_run_id=REF, reference_dt="2026-12-20")
    assert made.for_alert("APCLInputDrift") and raw.asked == ["new"]
    release.set()
    made._references.result(timeout=5)
    assert made.for_alert("APCLInputDrift") and raw.asked == ["new", "new", "ref"]


def test_a_reference_that_comes_later_is_found(tmp_path):
    store = logs(tmp_path, [row("stream-a", "new")])
    raw = Raw(new=png(40), ref=png(200))
    made = images(store, raw, reference_run_id=REF, reference_dt="2026-12-20")
    assert made.for_alert("APCLInputDrift") and raw.asked == ["new"]
    logs(tmp_path, [row(f"{REF}/0019/000001/cam2", "ref", ts=1.0)], dt="2026-12-20")
    assert made.for_alert("APCLInputDrift") and raw.asked == ["new", "new", "ref"]
