"""Slack incoming-webhook notifier (decision D6), shared by drift, anomaly and training jobs.

The webhook URL is a credential: it comes only from ``$APCL_SLACK_WEBHOOK_URL`` or from the file
named by ``$APCL_SLACK_WEBHOOK_URL_FILE`` (a mounted K8s Secret), is never committed and is never
written to logs. Without a URL the notifier is disabled: ``send`` logs a warning and returns
False, so a missing webhook never breaks the calling job.

``SlackImageNotifier`` adds a picture. A webhook cannot carry one, so it uploads the picture with a Slack
app: ``$APCL_SLACK_BOT_TOKEN`` (or a file named by ``$APCL_SLACK_BOT_TOKEN_FILE``) and
``$APCL_SLACK_CHANNEL_ID``. Whenever that does not work, the alert goes out as text over the webhook.

Prometheus alerts do not use this module: Alertmanager posts to Slack itself
(``configs/observability/alertmanager.yml``, ``slack_api_url_file``), or, for alerts with a picture, to
``scripts/alert_slack_bridge.py``, which does use it.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_URL = "APCL_SLACK_WEBHOOK_URL"
ENV_URL_FILE = "APCL_SLACK_WEBHOOK_URL_FILE"
_ICONS = {"info": ":information_source:", "warning": ":warning:", "critical": ":red_circle:"}
_RETRY_STATUS = {429, 500, 502, 503, 504}

ENV_BOT_TOKEN = "APCL_SLACK_BOT_TOKEN"  # noqa: S105 - a name, not a value
ENV_BOT_TOKEN_FILE = "APCL_SLACK_BOT_TOKEN_FILE"  # noqa: S105 - a name, not a value
ENV_CHANNEL = "APCL_SLACK_CHANNEL_ID"
_API = "https://slack.com/api/"
_TOKEN = re.compile(r"xoxb-[A-Za-z0-9-]{1,500}")
_CHANNEL = re.compile(r"[CG][A-Z0-9]{2,30}")
_ERROR_CODE = re.compile(r"[a-z0-9_]{1,60}")
_MAX_ANSWER = 1 << 20
_MAX_RETRY_AFTER_S = 10.0


def _plain(value: Any) -> str:
    """Text that Slack shows as it is. It may come from a log: as markup it could call the whole channel or hide a link."""
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("`", "'")


def format_message(
    title: str, *, severity: str = "info", details: Mapping[str, Any] | None = None,
    link: str | None = None,
) -> str:
    """Slack mrkdwn text: icon + bold title, one ``key: value`` line per detail, optional link."""
    if severity not in _ICONS:
        raise ValueError(f"severity must be one of {sorted(_ICONS)}, got {severity!r}")
    lines = [f"{_ICONS[severity]} *{_plain(title)}*"]
    lines += [f"• {_plain(k)}: `{_plain(v)}`" for k, v in (details or {}).items()]
    if link:
        lines.append(f"<{link}|details>")
    return "\n".join(lines)


class SlackNotifier:
    def __init__(
        self, url: str | None, *, timeout: float = 5.0, max_attempts: int = 3,
        backoff_s: float = 1.0, opener: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if url is not None:
            parts = urllib.parse.urlsplit(url)
            clean = url.isascii() and url.isprintable() and " " not in url
            if not clean or parts.scheme != "https" or parts.netloc.lower() not in ("hooks.slack.com", "hooks.slack.com:443"):
                raise ValueError("Slack webhook URL must be https://hooks.slack.com/...")
        self._url = url
        self.timeout = timeout
        self.max_attempts = max(1, max_attempts)
        self.backoff_s = backoff_s
        self._open = opener
        self._sleep = sleep

    def __repr__(self) -> str:  # never expose the URL
        return f"SlackNotifier(enabled={self.enabled})"

    @property
    def enabled(self) -> bool:
        return self._url is not None

    @classmethod
    def from_env(cls, **kw: Any) -> SlackNotifier:
        url = os.getenv(ENV_URL, "").strip() or None
        if url is None and os.getenv(ENV_URL_FILE):
            try:
                url = Path(os.environ[ENV_URL_FILE]).read_text().strip() or None
            except OSError as exc:
                logger.warning("cannot read %s: %s", ENV_URL_FILE, exc.strerror)
        return cls(url, **kw)

    def send(
        self, title: str, *, severity: str = "info", details: Mapping[str, Any] | None = None,
        link: str | None = None,
    ) -> bool:
        """Post one message; True if Slack accepted it. Never raises on delivery problems."""
        text = format_message(title, severity=severity, details=details, link=link)
        if self._url is None:
            logger.warning("Slack notifier disabled (no %s / %s): %s", ENV_URL, ENV_URL_FILE, title)
            return False
        data = json.dumps({"text": text}).encode()
        for attempt in range(1, self.max_attempts + 1):
            req = urllib.request.Request(self._url, data=data, method="POST",
                                         headers={"Content-Type": "application/json"})
            retry = False
            try:
                with self._open(req, timeout=self.timeout) as resp:
                    if 200 <= int(resp.status) < 300:
                        return True
                    retry = int(resp.status) in _RETRY_STATUS
                    logger.warning("Slack returned HTTP %s (attempt %d)", resp.status, attempt)
            except urllib.error.HTTPError as exc:
                retry = exc.code in _RETRY_STATUS
                logger.warning("Slack returned HTTP %s (attempt %d)", exc.code, attempt)
            except (urllib.error.URLError, OSError) as exc:
                retry = True
                reason = getattr(exc, "reason", None) or type(exc).__name__
                logger.warning("Slack request failed (attempt %d): %s", attempt, reason)
            except http.client.HTTPException as exc:
                retry = True
                logger.warning("Slack request failed (attempt %d): %s", attempt, type(exc).__name__)
            if not retry or attempt == self.max_attempts:
                return False
            self._sleep(self.backoff_s * 2 ** (attempt - 1))
        return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Slack does not redirect these calls. Following one could take the token or the picture elsewhere."""

    def redirect_request(self, *_: Any, **__: Any) -> None:
        return None  # urllib then raises the 3xx as an HTTPError


_open_without_redirects = urllib.request.build_opener(_NoRedirect).open


class _UploadError(Exception):
    """Says why without a URL or the token: its text goes to the logs."""


def _is_slack_upload_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.isascii() or any(c.isspace() for c in url):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    # The whole of netloc: a login, another port or an escaped character does not fit.
    host = re.fullmatch(r"([a-z0-9-]+(?:\.[a-z0-9-]+)+)(?::443)?", parts.netloc.lower())
    known = host is not None and (host[1] == "slack-files.com" or host[1].endswith((".slack.com", ".slack-files.com")))
    return parts.scheme == "https" and known


class SlackImageNotifier:
    """``send`` like ``SlackNotifier``, optionally with a picture (JPEG).

    Without a picture, a token or a channel, and when the upload fails or takes longer than ``deadline_s``, the
    alert goes to ``fallback`` as text. If Slack took the picture but its answer got lost, the alert therefore
    comes twice, never not at all.
    """

    def __init__(
        self, fallback: SlackNotifier, token: str | None, channel: str | None, *, timeout: float = 5.0,
        max_attempts: int = 3, backoff_s: float = 1.0, deadline_s: float = 20.0,
        opener: Callable[..., Any] = _open_without_redirects, sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if token is not None and not _TOKEN.fullmatch(token):
            raise ValueError("the Slack bot token must start with xoxb-")  # without the value
        if channel is not None and not _CHANNEL.fullmatch(channel):
            raise ValueError("the Slack channel must be an ID such as C0123456789, not a name")
        self.fallback = fallback
        self._token = token
        self._channel = channel
        self.timeout, self.max_attempts, self.backoff_s = timeout, max(1, max_attempts), backoff_s
        self.deadline_s = deadline_s
        self._open, self._sleep, self._clock = opener, sleep, clock

    def __repr__(self) -> str:  # never expose the token
        return f"SlackImageNotifier(images={self.images_enabled}, fallback={self.fallback!r})"

    @property
    def images_enabled(self) -> bool:
        return self._token is not None and self._channel is not None

    @property
    def enabled(self) -> bool:
        return self.images_enabled or self.fallback.enabled

    @classmethod
    def from_env(cls, fallback: SlackNotifier | None = None, **kw: Any) -> SlackImageNotifier:
        """A setting that is missing or wrong only turns the pictures off."""
        fallback = fallback or SlackNotifier.from_env()
        token = os.getenv(ENV_BOT_TOKEN, "").strip() or None
        if token is None and os.getenv(ENV_BOT_TOKEN_FILE):
            try:
                token = Path(os.environ[ENV_BOT_TOKEN_FILE]).read_text().strip() or None
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("cannot read %s: %s", ENV_BOT_TOKEN_FILE, type(exc).__name__)
        channel = os.getenv(ENV_CHANNEL, "").strip() or None
        if (token is None) != (channel is None):
            logger.warning("alerts go out without pictures: set both %s (or %s) and %s",
                           ENV_BOT_TOKEN, ENV_BOT_TOKEN_FILE, ENV_CHANNEL)
        try:
            return cls(fallback, token, channel, **kw)
        except ValueError as exc:
            logger.warning("alerts go out without pictures: %s", exc)
            return cls(fallback, None, None, **kw)

    def send(
        self, title: str, *, severity: str = "info", details: Mapping[str, Any] | None = None,
        link: str | None = None, image: bytes | None = None, filename: str = "alert.jpg",
    ) -> bool:
        """True if Slack accepted the alert, with or without the picture. Never raises on delivery problems."""
        text = format_message(title, severity=severity, details=details, link=link)
        if image and self.images_enabled:
            try:
                self._upload(image, filename, title, text)
                return True
            except _UploadError as exc:
                logger.warning("the picture did not reach Slack, sending text only: %s", exc)
            except Exception as exc:  # the text must go out; the message could hold a URL
                logger.warning("the picture did not reach Slack, sending text only: %s", type(exc).__name__)
        return self.fallback.send(title, severity=severity, details=details, link=link)

    def _upload(self, image: bytes, filename: str, title: str, text: str) -> None:
        end = self._clock() + self.deadline_s
        auth = {"Authorization": f"Bearer {self._token}"}
        form = {"filename": filename, "length": len(image), "alt_txt": title[:1000]}
        place = self._api("files.getUploadURLExternal", urllib.parse.urlencode(form).encode(),
                          auth | {"Content-Type": "application/x-www-form-urlencoded"}, end)
        url, file_id = place.get("upload_url"), place.get("file_id")
        if not _is_slack_upload_url(url) or not isinstance(file_id, str):
            raise _UploadError("files.getUploadURLExternal gave no address at Slack")
        # The address itself is the permission: the token is not sent there.
        self._post("the upload", url, image, {"Content-Type": "application/octet-stream"}, end)
        done = {"files": [{"id": file_id, "title": filename}], "channel_id": self._channel, "initial_comment": text}
        self._api("files.completeUploadExternal", json.dumps(done).encode(),
                  auth | {"Content-Type": "application/json; charset=utf-8"}, end)

    def _api(self, method: str, data: bytes, headers: dict[str, str], end: float) -> dict[str, Any]:
        raw = self._post(method, _API + method, data, headers, end)
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise _UploadError(f"{method}: the answer is not JSON")
        if answer.get("ok") is not True:  # Slack reports most errors with HTTP 200
            code = answer.get("error")
            known = isinstance(code, str) and _ERROR_CODE.fullmatch(code)
            raise _UploadError(f"{method}: {code if known else 'refused'}")
        return answer

    def _post(self, what: str, url: str, data: bytes, headers: dict[str, str], end: float) -> bytes:
        for attempt in range(1, self.max_attempts + 1):
            left = end - self._clock()
            if left <= 0:
                raise _UploadError(f"{what}: out of time")
            wait = self.backoff_s * 2 ** (attempt - 1)
            req = urllib.request.Request(url, data=data, method="POST", headers=headers)
            try:
                with self._open(req, timeout=min(self.timeout, left)) as resp:
                    status = int(resp.status)
                    if status == 200:
                        return resp.read(_MAX_ANSWER)
            except urllib.error.HTTPError as exc:
                status = exc.code
                after = (exc.headers or {}).get("Retry-After", "")
                if after.isdecimal():
                    wait = max(wait, min(float(after), _MAX_RETRY_AFTER_S))
                exc.close()
            except (http.client.HTTPException, OSError) as exc:  # URLError and timeouts are OSErrors
                status = None
                problem = type(exc).__name__
            if status is not None:
                problem = f"HTTP {status}"
            if (status is not None and status not in _RETRY_STATUS) or attempt == self.max_attempts:
                raise _UploadError(f"{what}: {problem}")
            logger.warning("Slack, %s: %s (attempt %d)", what, problem, attempt)
            self._sleep(min(wait, max(0.0, end - self._clock())))
        raise AssertionError("unreachable")
