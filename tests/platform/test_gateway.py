"""Task 3.3: serving gateway (FastAPI) — non-blocking logs, bounded queue, metrics."""

from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("prometheus_client")
cv2 = pytest.importorskip("cv2")

from fastapi.testclient import TestClient  # noqa: E402
from prometheus_client import CollectorRegistry  # noqa: E402

from src.common.image import image_stats  # noqa: E402
from src.common.types import Detection  # noqa: E402
from src.platform.ingestion.kafka_producer import SensorProducer  # noqa: E402
from src.platform.ingestion.schemas import validate_message  # noqa: E402
from src.platform.observability.metrics import InferenceMetrics  # noqa: E402
from src.platform.serving.gateway import LogQueue, create_app  # noqa: E402
from tests.helpers import FakeKafkaClient  # noqa: E402

LOGS, RESULTS = "apcl.inference.logs", "apcl.inference.results"


def _png(w=64, h=48, value=100) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), value, dtype=np.uint8))
    assert ok
    return buf.tobytes()


class FakePredictor:
    def __init__(self, fail=False):
        self.shapes = []
        self.fail = fail

    def __call__(self, img):
        if self.fail:
            raise RuntimeError("model exploded")
        self.shapes.append(img.shape)
        return [Detection(class_id=0, class_name="Car", confidence=0.9, bbox=(1.0, 2.0, 30.0, 40.0))]


class BrokenKafka(FakeKafkaClient):
    def produce(self, *a, **kw):
        raise BufferError("broker unreachable")


def _setup(predictor=None, client=None, maxsize=100, **kw):
    metrics = InferenceMetrics(CollectorRegistry())
    client = client or FakeKafkaClient()
    queue = LogQueue(SensorProducer(client=client), maxsize=maxsize, metrics=metrics)
    app = create_app(predictor or FakePredictor(), log_queue=queue, metrics=metrics,
                     model="yolo11n", model_version="1", **kw)
    return TestClient(app), queue, metrics, client


def _value(metrics, name, **labels):
    v = metrics.registry.get_sample_value(name, labels)
    return 0.0 if v is None else v


# ------------------------------------------------------------------ HTTP


def test_detect_returns_detections_and_ids():
    tc, _q, _m, _c = _setup()
    r = tc.post("/v1/detect?sequence_id=0017&frame_id=000001&camera_id=cam2&timestamp=1.5",
                content=_png(), headers={"Content-Type": "image/png", "X-Request-Id": "0017/000001/cam2"})
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == "0017/000001/cam2"
    assert body["model"] == "yolo11n" and body["model_version"] == "1"
    assert body["detections"][0]["bbox_2d"] == [1.0, 2.0, 30.0, 40.0]
    assert body["latency_ms"] >= 0


def test_request_id_generated_when_absent():
    tc, *_ = _setup()
    a = tc.post("/v1/detect", content=_png()).json()["request_id"]
    b = tc.post("/v1/detect", content=_png()).json()["request_id"]
    assert a and b and a != b


@pytest.mark.parametrize("query", ["sequence_id=" + "x" * 129, "frame_id=a%0Ab", "timestamp=nan", "timestamp=-1"])
def test_what_a_client_sends_into_kafka_has_a_limit(query):
    tc, queue, metrics, client = _setup()
    r = tc.post(f"/v1/detect?{query}", content=_png())
    assert r.status_code == 400 and r.json()["error"].startswith("bad ")
    queue.drain()
    assert client.total() == 0


def test_a_request_with_an_odd_id_is_still_logged():
    tc, queue, _, client = _setup()
    r = tc.post("/v1/detect", content=_png(), headers={"X-Request-Id": "x" * 129})
    assert r.status_code == 200 and len(r.json()["request_id"]) == 32
    queue.drain()
    assert client.total() == 2


def test_websocket_with_a_bad_drive_name_is_refused():
    from starlette.websockets import WebSocketDisconnect

    tc, *_ = _setup()
    with pytest.raises(WebSocketDisconnect), tc.websocket_connect("/v1/ws?sequence_id=" + "x" * 129):
        pass


def test_the_image_refuses_huge_pictures():
    import re
    import subprocess
    import sys
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "configs/docker/gateway.Dockerfile").read_text()
    limit = re.search(r"^ENV (OPENCV_IO_MAX_IMAGE_PIXELS)=(\d+)$", text, re.M)
    code = ("import cv2, numpy as np\nfrom src.platform.serving.gateway import _decode\n"
            "png = lambda n: cv2.imencode('.png', np.zeros((n, 3840), np.uint8))[1].tobytes()\n"
            "assert _decode(png(2160)) is not None and _decode(png(2161)) is None")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PATH": "", limit[1]: limit[2], "PYTHONPATH": "."},
                   cwd=Path(__file__).resolve().parents[2])


def test_predictor_sees_decoded_bgr_image():
    pred = FakePredictor()
    tc, *_ = _setup(pred)
    tc.post("/v1/detect", content=_png(80, 20))
    assert pred.shapes == [(20, 80, 3)]


def test_results_and_log_published_after_drain_and_valid():
    tc, q, _m, client = _setup()
    tc.post("/v1/detect?sequence_id=0017&frame_id=000001&timestamp=1.5", content=_png(value=50),
            headers={"X-Request-Id": "rid-1"})
    assert client.total() == 0  # nothing produced on the request path
    assert q.drain() == 2
    (rkey, res), = client.messages(RESULTS)
    (lkey, log), = client.messages(LOGS)
    validate_message(RESULTS, res)
    validate_message(LOGS, log)
    assert rkey == "0017" and lkey == "rid-1"
    assert log["result_ref"] == {"sequence_id": "0017", "frame_id": "000001"}
    assert log["status"] == "ok" and log["object_uri"] is None
    assert log["image_stats"]["width"] == 64 and log["image_stats"]["brightness"] == pytest.approx(50)
    assert res["timestamp"] == 1.5


def test_log_timestamp_is_receive_time_not_frame_time(monkeypatch):
    """Replay sends KITTI pseudo-timestamps (frame index * 0.1 s); the log must still land in
    today's dt partition, while the result keeps the frame's sensor time."""
    import src.platform.serving.gateway as gw

    monkeypatch.setattr(gw.time, "time", lambda: 1_766_150_000.0)
    tc, q, _m, client = _setup()
    tc.post("/v1/detect?sequence_id=0017&frame_id=000001&timestamp=1.5", content=_png())
    q.drain()
    (_k, res), = client.messages(RESULTS)
    (_k2, log), = client.messages(LOGS)
    assert res["timestamp"] == 1.5
    assert log["timestamp"] == 1_766_150_000.0


def test_kafka_down_does_not_fail_requests():
    tc, q, m, _c = _setup(client=BrokenKafka())
    for _ in range(3):
        assert tc.post("/v1/detect", content=_png()).status_code == 200
    q.drain()
    assert _value(m, "apcl_gateway_log_dropped_total", reason="kafka_error") == 6


def test_queue_is_bounded_and_drops_newest():
    tc, q, m, client = _setup(maxsize=2)
    for i in range(3):
        tc.post(f"/v1/detect?frame_id=f{i}", content=_png(), headers={"X-Request-Id": f"r{i}"})
    # each request enqueues results + log: 2 slots fill on request 0, the rest are dropped
    assert _value(m, "apcl_gateway_log_queue_depth") == 2
    assert _value(m, "apcl_gateway_log_dropped_total", reason="queue_full") == 4
    q.drain()
    assert [k for k, _ in client.messages(LOGS)] == ["r0"]  # oldest kept


def test_undecodable_image_is_400_and_logged_as_error():
    tc, q, m, client = _setup()
    r = tc.post("/v1/detect", content=b"not an image", headers={"X-Request-Id": "bad"})
    assert r.status_code == 400
    q.drain()
    assert client.messages(RESULTS) == []
    (_k, log), = client.messages(LOGS)
    assert log["status"] == "error" and log["image_stats"] is None
    assert _value(m, "apcl_inference_total", model="yolo11n", status="error") == 1


def test_predictor_failure_is_500_and_logged():
    tc, q, m, client = _setup(FakePredictor(fail=True))
    assert tc.post("/v1/detect", content=_png()).status_code == 500
    q.drain()
    (_k, log), = client.messages(LOGS)
    assert log["status"] == "error" and log["image_stats"]["width"] == 64
    assert _value(m, "apcl_inference_total", model="yolo11n", status="error") == 1


def test_empty_body_is_400():
    tc, *_ = _setup()
    assert tc.post("/v1/detect", content=b"").status_code == 400


def test_metrics_endpoint_and_success_counter():
    tc, _q, m, _c = _setup()
    tc.post("/v1/detect", content=_png())
    assert _value(m, "apcl_inference_total", model="yolo11n", status="success") == 1
    assert _value(m, "apcl_inference_latency_seconds_count", model="yolo11n") == 1
    text = tc.get("/metrics").text
    assert "apcl_inference_total" in text and "apcl_gateway_log_dropped_total" in text


def test_healthz():
    tc, *_ = _setup()
    assert tc.get("/healthz").json() == {"status": "ok"}


def test_sampling_uploads_image_and_sets_object_uri():
    stored = []

    def store(data: bytes, request_id: str) -> str:
        stored.append(request_id)
        return f"s3://apcl-raw/inference-logs/{request_id}.png"

    tc, q, _m, client = _setup(image_store=store, sample_rate=1.0)
    tc.post("/v1/detect", content=_png(), headers={"X-Request-Id": "s1"})
    q.drain()
    assert stored == ["s1"]
    assert client.messages(LOGS)[0][1]["object_uri"] == "s3://apcl-raw/inference-logs/s1.png"


def test_sampling_off_by_default_even_with_store():
    tc, q, _m, client = _setup(image_store=lambda data, rid: "s3://x/y")
    tc.post("/v1/detect", content=_png())
    q.drain()
    assert client.messages(LOGS)[0][1]["object_uri"] is None


def test_only_a_few_pictures_wait_for_the_store():
    tc, q, _m, client = _setup(image_store=lambda data, rid: "s3://apcl-raw/x", sample_rate=1.0)
    for _ in range(2):  # the places are free again after the uploads
        for _ in range(6):
            tc.post("/v1/detect", content=_png())
        q.drain()
    kept = [m["object_uri"] is not None for _, m in client.messages(LOGS)]
    assert kept == ([True] * 4 + [False] * 2) * 2


def test_store_failure_does_not_fail_request():
    def store(data, rid):
        raise OSError("minio down")

    tc, q, _m, client = _setup(image_store=store, sample_rate=1.0)
    assert tc.post("/v1/detect", content=_png()).status_code == 200
    q.drain()
    assert client.messages(LOGS)[0][1]["object_uri"] is None


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_sample_rate_validated(rate):
    with pytest.raises(ValueError):
        _setup(sample_rate=rate)


# ------------------------------------------------------------------ WebSocket


def test_websocket_detect():
    tc, q, _m, client = _setup()
    with tc.websocket_connect("/v1/ws?sequence_id=ws") as ws:
        ws.send_bytes(_png())
        body = ws.receive_json()
        assert body["detections"][0]["class_name"] == "Car"
        ws.send_bytes(b"garbage")
        assert ws.receive_json()["error"]
    q.drain()
    assert len(client.messages(LOGS)) == 2


# ------------------------------------------------------------------ worker thread


def test_background_worker_publishes_and_stops():
    tc, q, _m, client = _setup()
    q.start()
    try:
        tc.post("/v1/detect", content=_png())
        deadline = time.monotonic() + 5
        while client.total() < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        q.stop(timeout=2)
    assert client.total() == 2


def test_log_queue_rejects_bad_maxsize():
    with pytest.raises(ValueError):
        LogQueue(SensorProducer(client=FakeKafkaClient()), maxsize=0,
                 metrics=InferenceMetrics(CollectorRegistry()))


# ------------------------------------------------------------------ image_stats


def test_image_stats_flat_and_textured():
    flat = image_stats(np.full((10, 20, 3), 200, dtype=np.uint8))
    assert flat == {"width": 20, "height": 10, "brightness": pytest.approx(200), "blur_score": 0.0}
    noisy = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    assert image_stats(noisy)["blur_score"] > 100


# ------------------------------------------------------------------ async delivery failures


class _Msg:
    def topic(self):
        return LOGS


def test_blur_score_is_the_variance_of_the_laplacian():
    """The drift monitor compares it with values stored before, so it must not change."""
    img = np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    img[:60] = np.where(img[:60] > 127, 255, 0)  # the largest steps there are
    expected = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert image_stats(img)["blur_score"] == pytest.approx(expected, rel=1e-12)


def test_async_delivery_errors_counted_as_dropped():
    """librdkafka reports a down broker via the delivery callback, not an exception."""
    tc, q, m, _c = _setup()
    tc.post("/v1/detect", content=_png())
    q.drain()
    producer = q.producer
    producer._on_delivery("broker down", _Msg())
    producer._on_delivery("broker down", _Msg())
    producer.flush()  # resets the per-flush counter; the dropped metric must not depend on it
    q.drain()
    assert _value(m, "apcl_gateway_log_dropped_total", reason="kafka_delivery") == 2
    producer._on_delivery("broker down", _Msg())
    q.drain()
    assert _value(m, "apcl_gateway_log_dropped_total", reason="kafka_delivery") == 3


def test_producer_poll_delegates():
    client = FakeKafkaClient()
    SensorProducer(client=client).poll(0)
    assert client.poll_calls == 1


def _run_at_once(app, count):
    """The status codes and bodies of ``count`` requests that are sent at the same time."""
    import anyio
    import httpx

    answers = []

    async def send(client):
        r = await client.post("/v1/detect", content=_png())
        answers.append((r.status_code, r.json(), r.headers))

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client, anyio.create_task_group() as group:
            for _ in range(count):
                group.start_soon(send, client)

    anyio.run(main)
    return answers


def test_one_image_at_a_time_and_the_wait_counts_as_latency():
    running, most = [], []

    def slow(_img):
        running.append(1)
        most.append(len(running))
        time.sleep(0.05)
        running.pop()
        return []

    answers = _run_at_once(_setup(slow)[0].app, 4)
    assert [code for code, _, _ in answers] == [200] * 4
    assert max(most) == 1
    assert max(body["latency_ms"] for _, body, _ in answers) >= 150  # three others were first


def test_answers_busy_when_too_many_requests_wait(monkeypatch):
    monkeypatch.setattr("src.platform.serving.gateway.MAX_WAITING", 2)

    def slow(_img):
        time.sleep(0.05)
        return []

    app = _setup(slow)[0].app
    answers = _run_at_once(app, 5)
    assert sorted(code for code, _, _ in answers) == [200, 200, 503, 503, 503]
    assert all(h["Retry-After"] == "1" and b["error"] == "busy" for code, b, h in answers if code == 503)
    assert [code for code, _, _ in _run_at_once(app, 2)] == [200, 200]  # the places are free again


def test_images_too_big_together_are_refused_and_their_memory_is_given_back(monkeypatch):
    monkeypatch.setattr("src.platform.serving.gateway.MAX_HELD_BYTES", int(2.5 * len(_png())))

    def slow(_img):
        time.sleep(0.05)
        return []

    tc, _q, metrics, _c = _setup(slow)
    assert sorted(code for code, _, _ in _run_at_once(tc.app, 4)) == [200, 200, 503, 503]
    assert _value(metrics, "apcl_gateway_refused_total", reason="busy") == 2
    assert [code for code, _, _ in _run_at_once(tc.app, 2)] == [200, 200]


def test_an_upload_that_never_ends_gives_its_place_back(monkeypatch):
    import anyio
    import httpx

    monkeypatch.setattr("src.platform.serving.gateway.MAX_WAITING", 1)
    monkeypatch.setattr("src.platform.serving.gateway.UPLOAD_S", 0.05)
    app = _setup()[0].app

    async def endless():
        yield b"x"
        await anyio.sleep(5)

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            first = await client.post("/v1/detect", content=endless())
            return first.status_code, (await client.post("/v1/detect", content=_png())).status_code

    assert anyio.run(main) == (408, 200)


def test_websocket_gets_busy_as_an_answer_and_stays_open(monkeypatch):
    tc, *_ = _setup()
    with tc.websocket_connect("/v1/ws") as ws:
        monkeypatch.setattr("src.platform.serving.gateway.MAX_WAITING", 0)
        ws.send_bytes(_png())
        assert ws.receive_json() == {"request_id": None, "error": "busy"}
        monkeypatch.undo()
        ws.send_bytes(_png())
        assert "detections" in ws.receive_json()
