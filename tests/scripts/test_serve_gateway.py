"""Task 3.3: scripts/serve_gateway.py wiring (local ONNX predictor -> gateway app)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
cv2 = pytest.importorskip("cv2")

from fastapi.testclient import TestClient  # noqa: E402

from tests.helpers import FakeKafkaClient, FakeOnnxSession  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve_gateway.py"


def _load():
    spec = importlib.util.spec_from_file_location("serve_gateway_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png(w=1242, h=375):
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))
    return buf.tobytes()


def test_predictor_runs_publisher_inference_without_publishing():
    mod = _load()
    predict, publisher = mod.build_predictor(Path("fake.onnx"), imgsz=640)
    publisher._sess = FakeOnnxSession(lambda _i: [(320.0, 320.0, 100.0, 50.0, 0, 0.9)])
    publisher._input_name = "images"
    dets = predict(np.zeros((375, 1242, 3), dtype=np.uint8))
    assert len(dets) == 1 and dets[0].class_name == "Car"
    x1, y1, x2, y2 = dets[0].bbox
    assert 0 <= x1 < x2 <= 1242 and 0 <= y1 < y2 <= 375


def test_build_app_end_to_end_with_fake_session():
    mod = _load()
    client = FakeKafkaClient()
    app, publisher = mod.build_app(
        onnx=Path("fake.onnx"), model="yolo11n", model_version="9eac3889", imgsz=640,
        kafka_client=client, queue_size=100, start_worker=False,
    )
    publisher._sess = FakeOnnxSession(lambda _i: [(320.0, 320.0, 100.0, 50.0, 1, 0.8)])
    publisher._input_name = "images"
    r = TestClient(app).post("/v1/detect?sequence_id=0017&frame_id=000000", content=_png())
    assert r.status_code == 200
    assert r.json()["detections"][0]["class_name"] == "Pedestrian"


@pytest.mark.parametrize(("threads", "expected"), [(None, None), (2, 2)])
def test_threads_reach_the_model_session(threads, expected, monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    seen = {}

    def session(path, options, providers):
        seen["options"] = options
        raise RuntimeError("stop here")

    monkeypatch.setattr(ort, "InferenceSession", session)
    _, publisher = _load().build_app(
        onnx=Path("fake.onnx"), model="yolo11n", model_version="v", kafka_client=FakeKafkaClient(),
        start_worker=False, threads=threads,
    )
    with pytest.raises(RuntimeError, match="stop here"):
        publisher._ensure_session()
    assert getattr(seen["options"], "intra_op_num_threads", None) == expected


@pytest.mark.parametrize("value", ["0", "many"])
def test_cli_refuses_a_wrong_number_of_threads(value, monkeypatch):
    monkeypatch.setenv("APCL_GATEWAY_THREADS", value)
    with pytest.raises(SystemExit):
        _load().main(["--onnx", "m.onnx"])


def test_cli_requires_existing_onnx(tmp_path, capsys):
    assert _load().main(["--onnx", str(tmp_path / "missing.onnx")]) == 2
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--host", "0.0.0.0"], ["--forwarded-allow-ips", "10.0.0.1"]])
def test_cli_refuses_to_be_reachable_without_a_token(extra, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("APCL_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("APCL_GATEWAY_TOKEN_FILE", raising=False)
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    assert _load().main(["--onnx", str(onnx), *extra]) == 2
    assert "APCL_GATEWAY_TOKEN" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("host", "token", "proxies"),
    [("127.0.0.1", None, None), ("localhost", None, None),
     ("0.0.0.0", "a-test-token-0123456789", "10.0.0.1")],
)
def test_cli_starts_and_trusts_forwarded_headers_only_when_told(
    host, token, proxies, tmp_path, monkeypatch
):
    import uvicorn

    mod = _load()
    monkeypatch.delenv("APCL_GATEWAY_TOKEN_FILE", raising=False)
    monkeypatch.setenv("APCL_GATEWAY_TOKEN", token or "")
    built, ran = {}, {}

    class Publisher:
        _sess = type("S", (), {"get_providers": lambda self: []})()

        def _ensure_session(self):
            pass

    monkeypatch.setattr(mod, "build_app", lambda **kw: (built.update(kw) or "app", Publisher()))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: ran.update(kw))
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    argv = ["--onnx", str(onnx), "--host", host]
    if proxies:
        argv += ["--forwarded-allow-ips", proxies]
    assert mod.main(argv) == 0
    assert built["token"] == token and built["rate_limiter"].rate == 100
    assert ran["proxy_headers"] is bool(proxies) and ran["forwarded_allow_ips"] == proxies


def test_without_a_kafka_login_images_are_still_answered(monkeypatch, caplog):
    monkeypatch.delenv("APCL_KAFKA_GATEWAY_PASSWORD", raising=False)
    app, publisher = _load().build_app(onnx=Path("fake.onnx"), model="yolo11n", model_version="v", start_worker=False)
    publisher._sess = FakeOnnxSession(lambda _i: [(320.0, 320.0, 100.0, 50.0, 1, 0.8)])
    publisher._input_name = "images"
    with TestClient(app) as web:
        assert web.post("/v1/detect", content=_png()).status_code == 200
    assert "APCL_KAFKA_GATEWAY_PASSWORD is not set" in caplog.text


def test_gateway_answers_with_the_model_on_kserve_and_says_when_it_is_away(monkeypatch):
    mod = _load()
    app, session = mod.build_app(isvc_url="http://127.0.0.1:9/v2/models/yolo11n/infer", parallel=4, model="yolo11n", model_version="v",
                                 kafka_client=FakeKafkaClient(), start_worker=False)
    web = TestClient(app)
    r = web.post("/v1/detect", content=_png())
    assert (r.status_code, r.json()["error"]) == (503, "model not reachable")
    fake = FakeOnnxSession(lambda _i: [(320.0, 320.0, 100.0, 50.0, 1, 0.8)])
    monkeypatch.setattr(session, "run", fake.run)
    assert web.post("/v1/detect", content=_png()).json()["detections"][0]["class_name"] == "Pedestrian"


def test_one_place_for_the_model_must_be_named():
    with pytest.raises(ValueError, match="either"):
        _load().build_app(model="m", model_version="v")
    with pytest.raises(SystemExit):
        _load().main(["--onnx", "m.onnx", "--isvc-url", "http://a/v2/models/m/infer"])


def test_kept_pictures_get_names_of_their_own():
    stored = {}

    class S3:
        def put_object(self, Bucket, Key, Body):
            stored[f"s3://{Bucket}/{Key}"] = Body

    store = _load().raw_image_store(S3())
    uris = [store(b"\xff\xd8\xff", "../../client/name") for _ in range(2)]
    assert set(uris) == set(stored) and len(stored) == 2
    assert all(u.startswith("s3://apcl-raw/gateway/live/") and "client" not in u for u in uris)


def test_what_clients_send_cannot_fill_the_store():
    mod, now, stored = _load(), [0.0], []

    class S3:
        away = False

        def put_object(self, **kw):
            if self.away:
                raise ConnectionError("S3 away")
            stored.append(kw)

    s3 = S3()
    store = mod.raw_image_store(s3, clock=lambda: now[0])
    picture = b"\xff\xd8\xff"
    for bad in (b"junk", picture + bytes(mod.MAX_KEPT_BYTES)):
        with pytest.raises(ValueError):
            store(bad, "r")
    for _ in range(mod.MAX_KEPT_PER_MINUTE):
        store(picture, "r")
    with pytest.raises(RuntimeError):
        store(picture, "r")
    now[0], s3.away = 61.0, True
    with pytest.raises(ConnectionError):
        store(picture, "r")
    s3.away = False
    with pytest.raises(RuntimeError):  # the logs do not wait for a store that is away
        store(picture, "r")
    now[0] = 130.0
    assert store(picture, "r") and len(stored) == mod.MAX_KEPT_PER_MINUTE + 1


def test_kept_pictures_have_a_limit_per_day(monkeypatch):
    from datetime import UTC, datetime, timedelta

    class S3:
        def put_object(self, **kw):
            pass

    mod, now = _load(), [datetime(2026, 12, 29, tzinfo=UTC)]
    monkeypatch.setattr(mod, "MAX_KEPT_PER_DAY", 10)
    store = mod.raw_image_store(S3(), now_utc=lambda: now[0])
    picture = b"\xff\xd8\xff" + bytes(5)
    assert "/2026-12-29/" in store(picture, "r")
    with pytest.raises(RuntimeError):
        store(picture, "r")
    now[0] += timedelta(days=1)
    assert "/2026-12-30/" in store(picture, "r")
