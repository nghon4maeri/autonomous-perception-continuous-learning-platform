"""Slack incoming-webhook notifier (decision D6), shared by drift, anomaly and training jobs.

The webhook URL is a credential: it comes only from ``$APCL_SLACK_WEBHOOK_URL`` or from the file
named by ``$APCL_SLACK_WEBHOOK_URL_FILE`` (a mounted K8s Secret), is never committed and is never
written to logs. Without a URL the notifier is disabled: ``send`` logs a warning and returns
False, so a missing webhook never breaks the calling job.

Prometheus alerts do not use this module: Alertmanager posts to Slack itself
(``configs/observability/alertmanager.yml``, ``slack_api_url_file``).
"""

from __future__ import annotations

import json
import logging
import os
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


def format_message(
    title: str, *, severity: str = "info", details: Mapping[str, Any] | None = None,
    link: str | None = None,
) -> str:
    """Slack mrkdwn text: icon + bold title, one ``key: value`` line per detail, optional link."""
    if severity not in _ICONS:
        raise ValueError(f"severity must be one of {sorted(_ICONS)}, got {severity!r}")
    lines = [f"{_ICONS[severity]} *{title}*"]
    lines += [f"• {k}: `{v}`" for k, v in (details or {}).items()]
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
            if parts.scheme != "https" or parts.hostname != "hooks.slack.com":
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
        url = os.getenv(ENV_URL) or None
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
            if not retry or attempt == self.max_attempts:
                return False
            self._sleep(self.backoff_s * 2 ** (attempt - 1))
        return False
