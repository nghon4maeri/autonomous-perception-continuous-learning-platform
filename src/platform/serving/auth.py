"""Bearer token and per-client rate limit of the serving gateway (stdlib only).

The token comes from ``APCL_GATEWAY_TOKEN`` or from the file named by
``APCL_GATEWAY_TOKEN_FILE`` (a mounted Secret). Server and clients read it the same way. It is
never logged and never part of an error message.

The rate limit is kept in the memory of ONE process: N replicas allow N times the limit and a
restart forgets it. A limit for the whole service belongs in the ingress or the mesh.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import time
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

TOKEN_ENV = "APCL_GATEWAY_TOKEN"
TOKEN_FILE_ENV = "APCL_GATEWAY_TOKEN_FILE"
MIN_TOKEN_CHARS = 16
OPEN_PATHS = frozenset({"/healthz", "/metrics"})  # kubelet probes and Prometheus
DRAIN_BYTES = 20 * 1024 * 1024  # of a rejected request body: read and thrown away, not kept


def load_token(env: Mapping[str, str] | None = None) -> str | None:
    """The configured token, or None. A named but unusable token raises (never "no token")."""
    env = os.environ if env is None else env
    value, path = env.get(TOKEN_ENV, ""), env.get(TOKEN_FILE_ENV, "")
    if value and path:
        raise ValueError(f"set {TOKEN_ENV} or {TOKEN_FILE_ENV}, not both")
    if path:
        value = Path(path).read_text(encoding="utf-8").strip()
    elif not value:
        return None
    visible = value.isascii() and value.isprintable() and " " not in value
    if len(value) < MIN_TOKEN_CHARS or not visible:
        raise ValueError(
            f"the gateway token needs at least {MIN_TOKEN_CHARS} visible ASCII characters"
        )
    return value


def authorize(request: urllib.request.Request) -> urllib.request.Request:
    """Add the token, if one is configured, to a client request. Not re-sent on a redirect."""
    token = load_token()
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


class RateLimiter:
    """Token bucket per client: ``rate`` requests/s, bursts up to ``burst``.

    At most ``max_clients`` buckets are kept; the client that was quiet longest is forgotten
    (and starts again with a full bucket). Not thread safe: call it from the event loop only.
    """

    def __init__(
        self, rate: float, burst: int, max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (math.isfinite(rate) and rate > 0) or burst < 1 or max_clients < 1:
            raise ValueError("rate limit: rate must be > 0, burst and max_clients >= 1")
        self.rate, self.burst, self.max_clients, self._clock = rate, burst, max_clients, clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()  # tokens, time

    def acquire(self, client: str) -> int:
        """0 = allowed; otherwise the whole seconds to wait (``Retry-After``)."""
        now = self._clock()
        tokens, then = self._buckets.pop(client, (self.burst, now))
        tokens = min(self.burst, tokens + (now - then) * self.rate)
        wait = 0 if tokens >= 1 else max(1, math.ceil((1 - tokens) / self.rate))
        self._buckets[client] = (tokens if wait else tokens - 1, now)
        if len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)
        return wait


def client_key(scope: Mapping[str, Any]) -> str:
    """The peer address. uvicorn replaces it by ``X-Forwarded-For`` only for trusted proxies."""
    client = scope.get("client")
    return client[0] if client else "unknown"


class Guard:
    """ASGI middleware: rate limit, then token, for everything outside ``OPEN_PATHS``.

    The limit comes first so that it also bounds token guessing. The body of a rejected request
    is discarded chunk by chunk before the answer: a client that is still sending would otherwise
    see a broken connection instead of the 401 or 429.

    Without a token, requests with an ``Origin`` header are refused: any web page open on the
    machine could otherwise use a loopback gateway (WebSockets are not covered by CORS).
    """

    def __init__(self, app: Any, *, token: str | None, limiter: RateLimiter | None) -> None:
        self.app, self.limiter = app, limiter
        self._expected = f"Bearer {token}".encode() if token else None

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] not in ("http", "websocket") or scope["path"] in OPEN_PATHS:
            return await self.app(scope, receive, send)
        wait = self.limiter.acquire(client_key(scope)) if self.limiter else 0
        if wait:
            return await self._reject(
                scope, receive, send, 429, "rate limited", "retry-after", str(wait)
            )
        headers = dict(scope["headers"])
        if self._expected is None and b"origin" in headers:
            return await self._reject(scope, receive, send, 403, "browser requests need a token")
        if self._expected is not None:
            given = headers.get(b"authorization", b"")
            if not hmac.compare_digest(given, self._expected):
                return await self._reject(
                    scope, receive, send, 401, "missing or wrong token",
                    "www-authenticate", "Bearer",
                )
        return await self.app(scope, receive, send)

    @staticmethod
    async def _reject(
        scope: dict, receive: Callable, send: Callable, status: int, error: str,
        header: str | None = None, value: str = "",
    ) -> None:
        if scope["type"] == "websocket":  # closing before accept = the handshake gets HTTP 403
            code = 1013 if status == 429 else 1008  # try again later / policy violation
            return await send({"type": "websocket.close", "code": code})
        read, more = 0, True
        while more and read <= DRAIN_BYTES:
            message = await receive()
            read += len(message.get("body", b""))
            more = message.get("more_body", False)  # False on disconnect too
        body = json.dumps({"error": error}).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        if header:
            headers.append((header.encode(), value.encode()))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
