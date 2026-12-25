"""Serving gateway: bearer token and per-client rate limit (src/platform/serving/auth.py)."""

from __future__ import annotations

import asyncio
import urllib.request

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("prometheus_client")
pytest.importorskip("cv2")

from starlette.websockets import WebSocketDisconnect  # noqa: E402

from src.platform.serving import auth  # noqa: E402
from src.platform.serving.auth import RateLimiter  # noqa: E402
from tests.platform.test_gateway import _png, _setup  # noqa: E402

TOKEN = "t0ken-for-tests-only-0123456789"
GOOD = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def _no_token_from_the_shell(monkeypatch):
    monkeypatch.delenv(auth.TOKEN_ENV, raising=False)
    monkeypatch.delenv(auth.TOKEN_FILE_ENV, raising=False)


@pytest.mark.parametrize("header", [None, "Bearer wrong-token-0123456789", TOKEN, "Bearer "])
def test_detect_needs_the_token(header):
    tc, queue, _m, client = _setup(token=TOKEN)
    r = tc.post("/v1/detect", content=_png(), headers={"Authorization": header} if header else {})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert queue.drain() == 0 and TOKEN not in r.text


def test_right_token_passes_and_probes_stay_open(caplog):
    tc, *_ = _setup(token=TOKEN, rate_limiter=RateLimiter(1, 1, clock=lambda: 0.0))
    assert tc.post("/v1/detect", content=_png(), headers=GOOD).status_code == 200
    for _ in range(3):  # no token, no rate limit
        assert tc.get("/healthz").status_code == 200
        assert tc.get("/metrics").status_code == 200
    assert TOKEN not in caplog.text


def test_websocket_needs_the_token():
    tc, *_ = _setup(token=TOKEN)
    with pytest.raises(WebSocketDisconnect) as exc, tc.websocket_connect("/v1/ws"):
        pass
    assert exc.value.code == 1008
    with tc.websocket_connect("/v1/ws", headers=GOOD) as ws:
        ws.send_bytes(_png())
        assert ws.receive_json()["detections"]


def test_without_a_token_web_pages_are_refused_but_local_programs_are_not():
    tc, queue, *_ = _setup()
    page = {"Origin": "https://example.com"}
    assert tc.post("/v1/detect", content=_png(), headers=page).status_code == 403
    with pytest.raises(WebSocketDisconnect), tc.websocket_connect("/v1/ws", headers=page):
        pass
    assert queue.drain() == 0
    assert tc.post("/v1/detect", content=_png()).status_code == 200
    tc, *_ = _setup(token=TOKEN)  # with a token the token decides
    assert tc.post("/v1/detect", content=_png(), headers={**page, **GOOD}).status_code == 200


def test_429_with_retry_after_and_limit_before_token():
    now = [0.0]
    tc, *_ = _setup(token=TOKEN, rate_limiter=RateLimiter(0.5, 2, clock=lambda: now[0]))
    assert tc.post("/v1/detect", content=_png()).status_code == 401  # guesses use the budget
    assert tc.post("/v1/detect", content=_png(), headers=GOOD).status_code == 200
    r = tc.post("/v1/detect", content=_png(), headers=GOOD)
    assert r.status_code == 429 and r.headers["retry-after"] == "2"
    # a header the client chose does not give it a new bucket
    spoofed = {**GOOD, "X-Forwarded-For": "203.0.113.9"}
    assert tc.post("/v1/detect", content=_png(), headers=spoofed).status_code == 429
    now[0] = 2.0
    assert tc.post("/v1/detect", content=_png(), headers=GOOD).status_code == 200


def test_rejected_body_is_read_first_but_not_without_end():
    async def run(chunks):
        events = []

        async def receive():
            events.append("receive")
            return {"type": "http.request", "body": b"x" * (1024 * 1024),
                    "more_body": events.count("receive") < chunks}

        async def send(message):
            events.append(message["type"])

        scope = {"type": "http", "path": "/v1/detect", "headers": [], "client": ("1.2.3.4", 1)}
        await auth.Guard(None, token=TOKEN, limiter=None)(scope, receive, send)
        return events

    assert asyncio.run(run(3))[:4] == ["receive"] * 3 + ["http.response.start"]
    assert asyncio.run(run(10_000)).count("receive") == 21


def test_every_websocket_message_counts():
    tc, *_ = _setup(rate_limiter=RateLimiter(1, 2, clock=lambda: 0.0))
    with tc.websocket_connect("/v1/ws") as ws:  # the handshake takes one of the two
        ws.send_bytes(_png())
        assert "detections" in ws.receive_json()
        ws.send_bytes(_png())
        assert ws.receive_json() == {"request_id": None, "error": "rate limited", "retry_after": 1}


def test_limiter_separates_clients_and_bounds_memory():
    limiter = RateLimiter(1, 1, max_clients=2, clock=lambda: 0.0)
    assert [limiter.acquire(c) for c in ("a", "b", "a")] == [0, 0, 1]
    assert limiter.acquire("c") == 0
    assert list(limiter._buckets) == ["a", "c"]  # "b" was quiet longest


@pytest.mark.parametrize("args", [(0, 1), (float("nan"), 1), (1, 0)])
def test_limiter_rejects_nonsense(args):
    with pytest.raises(ValueError):
        RateLimiter(*args)


def test_load_token_from_environment_or_file(tmp_path):
    assert auth.load_token({auth.TOKEN_ENV: "", auth.TOKEN_FILE_ENV: ""}) is None
    assert auth.load_token({auth.TOKEN_ENV: TOKEN}) == TOKEN
    path = tmp_path / "token"
    path.write_text(TOKEN + "\n")
    assert auth.load_token({auth.TOKEN_FILE_ENV: str(path)}) == TOKEN


def test_unusable_token_is_an_error_that_does_not_show_it(tmp_path):
    empty = tmp_path / "empty"
    empty.write_text("\n")
    for env in (
        {auth.TOKEN_ENV: "short"},
        {auth.TOKEN_ENV: "has a space in it 0123456789"},
        {auth.TOKEN_FILE_ENV: str(empty)},
        {auth.TOKEN_ENV: TOKEN, auth.TOKEN_FILE_ENV: str(empty)},
    ):
        with pytest.raises(ValueError) as exc:
            auth.load_token(env)
        assert "short" not in str(exc.value) and TOKEN not in str(exc.value)
    with pytest.raises(OSError):
        auth.load_token({auth.TOKEN_FILE_ENV: str(tmp_path / "missing")})


def test_client_requests_carry_the_token_but_not_across_redirects(monkeypatch):
    req = urllib.request.Request("http://gw/v1/detect", data=b"x")
    assert auth.authorize(req).get_header("Authorization") is None
    monkeypatch.setenv(auth.TOKEN_ENV, TOKEN)
    req = auth.authorize(urllib.request.Request("http://gw/v1/detect", data=b"x"))
    assert req.unredirected_hdrs == {"Authorization": f"Bearer {TOKEN}"}
