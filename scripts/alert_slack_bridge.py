"""Alertmanager -> Slack with a picture of what the camera saw.

Alertmanager posts to a webhook URL that cannot carry pictures. This service takes its alerts instead
(configs/observability/alertmanager.slack-images.yml), looks for a fitting picture in the inference logs
(src/platform/observability/alert_images.py) and sends both with a Slack app (notifier.SlackImageNotifier).
Only firing alerts get a picture. Without one, for whatever reason, the alert goes out as text over the webhook.
If scripts/tag_drive.py has tagged the pictures of that time, one line says what the scene looked like.

It answers after the delivery, which takes about a minute at worst: 200 if Slack has the alert, otherwise 502,
upon which Alertmanager tries again. So no alert is lost while Slack or this service is away. Alertmanager waits
only with the same group of alerts.

Loopback only, with the hardening of scripts/alert_webhook_receiver.py: Host must be a loopback name (DNS
rebinding), JSON content type and Content-Length required, 1 MiB per request, a socket timeout. With
--auth-token-file (owned by you, mode 0600, at least 32 characters) every POST needs "Authorization: Bearer".
Without it every program on this machine can send alerts to the channel.

    set -a; . ./.env; set +a     # Slack webhook, bot token and channel, S3 identities silver and reader
    python scripts/alert_slack_bridge.py --reference-run-id <run> --reference-dt <YYYY-MM-DD>
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import logging
import re
import socket
import sys
import threading
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.platform.observability.alert_images import AlertImages  # noqa: E402
from src.platform.observability.notifier import SlackImageNotifier  # noqa: E402
from src.platform.observability.scene_context import SceneContext  # noqa: E402
from src.platform.training.webhook_trigger import load_auth_token  # noqa: E402

logger = logging.getLogger(__name__)

PATH = "/alertmanager"
MAX_BODY = 1 << 20
REQUEST_TIMEOUT_S = 10.0
MAX_AT_ONCE = 8  # groups of alerts; Alertmanager tries again after a 503
MAX_SUMMARIES = 10
MAX_TEXT = 300
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SEVERITIES = ("info", "warning", "critical")

Picture = Callable[[str], bytes | None]
Scene = Callable[[str, Any, Any], str | None]  # (alertname, startsAt, endsAt)


def no_scene(*_: Any) -> None:
    return None


def _clean(value: Any) -> str:
    """Text for Slack: no markup of its own, so that a label can neither call people nor hide a link."""
    text = " ".join(str(value).split())[:MAX_TEXT].replace("`", "'")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _texts(value: Any) -> dict[str, str]:
    return {str(k): v for k, v in value.items() if isinstance(v, str)} if isinstance(value, dict) else {}


def message(payload: Any) -> dict[str, Any]:
    """Arguments of ``SlackImageNotifier.send`` for one group of alerts, and ``alertname``. ``ValueError`` if it is none."""
    if not isinstance(payload, dict) or payload.get("status") not in ("firing", "resolved"):
        raise ValueError("status must be firing or resolved")
    status = payload["status"]
    if not isinstance(payload.get("alerts"), list):
        raise ValueError("alerts must be a list")
    alerts = [a for a in payload["alerts"] if isinstance(a, dict) and a.get("status", status) == status]
    if not alerts:
        raise ValueError("no alerts")
    labels = _texts(alerts[0].get("labels")) | _texts(payload.get("commonLabels"))
    name, severity = labels.get("alertname", "alert"), labels.get("severity", "warning")
    if severity not in SEVERITIES:
        severity = "warning"
    details: dict[str, str] = {}
    if service := labels.get("service"):
        details["service"] = _clean(service)
    columns = sorted({_texts(a.get("labels")).get("column", "") for a in alerts} - {""})
    if columns:
        details["column"] = _clean(", ".join(columns))
    if isinstance(alerts[0].get("startsAt"), str):
        details["since"] = _clean(alerts[0]["startsAt"])
    summaries = dict.fromkeys(_clean(_texts(a.get("annotations")).get("summary", "")) for a in alerts)
    for i, summary in enumerate([s for s in summaries if s][:MAX_SUMMARIES], 1):
        details["summary" if i == 1 else f"summary {i}"] = summary
    call = "<!here> " if status == "firing" and severity == "critical" else ""
    return {
        "alertname": name, "title": f"{call}[{status.upper()}] {_clean(name)}",
        "severity": severity if status == "firing" else "info", "details": details,
    }


def deliver(payload: Any, notifier: Any, picture: Picture, scene: Scene = no_scene) -> bool:
    """Send one group of alerts. ``ValueError`` if the payload is not one."""
    args = message(payload)
    name, image = args.pop("alertname"), None
    if payload["status"] == "firing":
        try:
            image = picture(name)
        except Exception as exc:  # the text must go out
            logger.warning("no picture for %.80r: %s", name, type(exc).__name__)
    try:
        group = [a for a in payload["alerts"] if isinstance(a, dict) and a.get("status", payload["status"]) == payload["status"]]
        since, until = (sorted(str(a[k]) for a in group if a.get(k)) or [None] for k in ("startsAt", "endsAt"))
        if about := scene(name, since[0], until[-1]):
            args["details"]["scene"] = _clean(about)
    except Exception as exc:  # the text must go out
        logger.warning("no scene tags for %.80r: %s", name, type(exc).__name__)
    sent = notifier.send(**args, image=image)
    logger.info("%s %.80r: sent=%s picture=%s", payload["status"], name, sent, image is not None)
    return sent


def make_server(
    host: str, port: int, notifier: Any, picture: Picture, *, scene: Scene = no_scene, auth_token: str | None = None
) -> ThreadingHTTPServer:
    allowed_hosts = ALLOWED_HOSTS | {host.strip("[]").lower()}
    expected = f"Bearer {auth_token}".encode() if auth_token is not None else None

    places = threading.Semaphore(MAX_AT_ONCE)

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def _reply(self, code: int, text: str) -> None:
            body = f"{text}\n".encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:  # it waited no longer; Alertmanager then sends the alert again
                logger.warning("the sender of the alert left before the answer %d", code)

        def _host_allowed(self) -> bool:
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
            return name.strip("[]").lower() in allowed_hosts

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if not self._host_allowed():
                self._reply(421, "Host must be a loopback name")
            elif self.path == "/healthz":
                self._reply(200, "ok")
            else:
                self._reply(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_allowed():
                return self._reply(421, "Host must be a loopback name")
            got = self.headers.get("Authorization", "").encode("utf-8", "replace")
            if expected is not None and not hmac.compare_digest(got, expected):
                return self._reply(401, "unauthorized")
            if self.path != PATH:
                return self._reply(404, "not found")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                return self._reply(415, "Content-Type must be application/json")
            length = self.headers.get("Content-Length")
            if length is None or self.headers.get("Transfer-Encoding"):
                return self._reply(411, "Content-Length required")
            if not re.fullmatch(r"[0-9]{1,18}", length):
                return self._reply(400, "bad Content-Length")
            if int(length) > MAX_BODY:
                return self._reply(413, "body too large")
            try:
                payload = json.loads(self.rfile.read(int(length)))
                message(payload)
            except (ValueError, RecursionError):  # also not JSON, and not UTF-8
                return self._reply(400, "not a message of Alertmanager")
            if not places.acquire(blocking=False):
                return self._reply(503, "busy")
            try:
                sent = deliver(payload, notifier, picture, scene)
            except Exception as exc:  # 400 would end the tries of Alertmanager
                logger.error("cannot send the alert: %s", type(exc).__name__)
                sent = False
            finally:
                places.release()
            self._reply(200 if sent else 502, "sent" if sent else "Slack did not take the alert")

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug(fmt, *args)

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        daemon_threads = True

    return Server((host, port), Handler)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9096)
    p.add_argument("--auth-token-file", type=Path, help="file with the token that Alertmanager must send")
    p.add_argument("--reference-run-id", help="replay run that the drift monitor compares with, for the picture next to the current one")
    p.add_argument("--reference-dt", help="UTC day of the logs of that run (YYYY-MM-DD)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback:
        p.error("--host must be a loopback address")
    if bool(args.reference_run_id) != bool(args.reference_dt):
        p.error("give both --reference-run-id and --reference-dt, or neither")
    if args.reference_dt and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.reference_dt):
        p.error("--reference-dt must be YYYY-MM-DD")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = None
    if args.auth_token_file is not None:
        try:
            token = load_auth_token(args.auth_token_file)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    notifier = SlackImageNotifier.from_env()
    if not notifier.fallback.enabled:
        p.error("set APCL_SLACK_WEBHOOK_URL or APCL_SLACK_WEBHOOK_URL_FILE: alerts without a picture go there")

    def no_picture(_: str) -> None:
        return None

    picture: Picture = no_picture
    if notifier.images_enabled:
        try:
            images = AlertImages.from_env(reference_run_id=args.reference_run_id, reference_dt=args.reference_dt)
            images.prepare()
            picture = images.for_alert
        except RuntimeError as exc:  # an S3 secret is missing; the message names the variable, not the value
            logger.warning("alerts go out without pictures: %s", exc)
    scene: Scene = no_scene
    try:
        scene = SceneContext.from_env()
    except Exception as exc:  # the alerts matter more; the message could hold an address
        logger.warning("alerts go out without scene tags: %s", type(exc).__name__)
    srv = make_server(args.host, args.port, notifier, picture, scene=scene, auth_token=token)
    logger.info("listening on http://%s:%d%s, pictures=%s, token=%s", args.host, args.port, PATH,
                picture is not no_picture, token is not None)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
