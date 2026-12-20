"""Local Alertmanager webhook receiver for the Phase 3 exit demo.

When no Slack webhook is configured (``APCL_SLACK_WEBHOOK_URL_FILE`` unset), Alertmanager routes
to this receiver instead (configs/observability/alertmanager.local.yml). Every POST body is
appended to ``--out`` as one JSON line ``{"received_at": <unix s>, "path": ..., "payload": ...}``
— the evidence that the alert was routed, and the timestamp used to measure time-to-alert.
The real Slack delivery is pending the owner's webhook.

Loopback only (Alertmanager runs with network_mode host), no authentication. Hardening: Host
header must be a loopback name (DNS rebinding), JSON content type required (a cross-origin browser POST with it needs a CORS preflight, which this
server never grants), Content-Length required (Alertmanager always sends it), 1 MiB per request,
a total size cap on the output file (mode 0600), and a socket timeout against stalled clients.
Stdlib only.

    python scripts/alert_webhook_receiver.py --out <dir>/apcl-alerts.jsonl [--port 9095]
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_BODY = 1 << 20  # Alertmanager groups are a few KiB; refuse anything larger
MAX_FILE_BYTES = 64 << 20  # total evidence file size; a demo writes a few KiB
REQUEST_TIMEOUT_S = 10.0
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def make_server(
    host: str,
    port: int,
    out: Path,
    clock: Callable[[], float] = time.time,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> ThreadingHTTPServer:
    out = Path(out)
    allowed_hosts = ALLOWED_HOSTS | {host.strip("[]").lower()}  # the bound address itself
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S  # applied to the connection socket by StreamRequestHandler

        def _reply(self, code: int, text: str) -> None:
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if not self._host_allowed():
                self._reply(421, "Host must be a loopback name\n")
            elif self.path == "/healthz":
                self._reply(200, "ok\n")
            else:
                self._reply(404, "not found\n")

        def _host_allowed(self) -> bool:
            # DNS rebinding: a page on attacker.example that resolves to 127.0.0.1 is same-origin,
            # so the JSON-content-type preflight does not stop it, but its Host header still names
            # the attacker. Alertmanager sends Host 127.0.0.1:<port>.
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
            return name.strip("[]").lower() in allowed_hosts

        def do_POST(self) -> None:  # noqa: N802
            received = clock()
            if not self._host_allowed():
                self._reply(421, "Host must be a loopback name\n")
                return
            ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._reply(415, "Content-Type must be application/json\n")
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or self.headers.get("Transfer-Encoding"):
                self._reply(411, "Content-Length required\n")
                return
            try:
                length = int(raw_length)
            except ValueError:
                self._reply(400, "bad Content-Length\n")
                return
            if length < 0 or length > MAX_BODY:
                self._reply(413, "body too large\n")
                return
            try:
                payload = json.loads(self.rfile.read(length))
                record = {"received_at": received, "path": self.path, "payload": payload}
                line = json.dumps(record, sort_keys=True) + "\n"
            except (ValueError, RecursionError):  # ValueError covers JSONDecodeError, bad UTF-8
                self._reply(400, "body is not JSON\n")  # and >4300-digit integers
                return
            try:
                stored = _append(line)
            except OSError:
                logger.exception("cannot write %s", out)
                self._reply(500, "cannot store payload\n")
                return
            if not stored:
                self._reply(507, "evidence file size limit reached\n")
                return
            status = payload.get("status") if isinstance(payload, dict) else None
            logger.info("alert %s on %s stored", status, self.path)
            self._reply(200, "stored\n")

        def log_message(self, fmt: str, *args) -> None:  # route access logs to logging
            logger.debug(fmt, *args)

    def _append(line: str) -> bool:
        """Append under the lock (no socket I/O inside it); False when the size cap is reached."""
        with lock:
            size = out.stat().st_size if out.exists() else 0
            if size + len(line) > max_file_bytes:
                return False
            fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(line)
            return True

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.chmod(0o600)  # os.open's mode only applies on creation

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        daemon_threads = True

    return Server((host, port), Handler)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Store Alertmanager webhook payloads as JSON lines")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9095)
    p.add_argument("--out", required=True, help="JSONL file to append payloads to (mode 0600)")
    p.add_argument("--max-file-bytes", type=int, default=MAX_FILE_BYTES)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback:
        p.error("--host must be a loopback address (the receiver has no authentication)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    srv = make_server(args.host, args.port, Path(args.out), max_file_bytes=args.max_file_bytes)
    logger.info("listening on http://%s:%d, writing %s", args.host, args.port, args.out)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
