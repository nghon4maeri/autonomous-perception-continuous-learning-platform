"""Alert on the RATE of a per-request anomaly flag over a time window (not on single requests).

Per-request flags (``latency_spike`` ...) are only written to Silver and logged; Slack gets
one message when, within the last ``window_s`` seconds of request time, at least
``min_requests`` requests were seen and the flagged share is >= ``max_rate``. After an alert
the rule is silent for ``cooldown_s``; when the rate drops back below the threshold a single
"resolved" message is sent.

Defaults and why:

- ``window_s=300``: the "sustained 5 min" convention of the latency alerts.
- ``max_rate=0.05``: the flag's k is calibrated so a clean run flags <= 1%; 5% is five times
  that ceiling.
- ``min_requests=200``: at a 1% base rate, P(>= 10 flagged of 200) is about 5e-5 (binomial
  tail), so small windows cannot fire on noise. At the measured ~28 req/s a 5-minute window
  holds ~8 400 requests; 200 only matters at low traffic.
- ``cooldown_s=900``: at most one repeat every 15 minutes while the condition persists.

Time is the request ``timestamp`` (gateway receive time), so the rule replays deterministically
on stored logs and in tests.

With ``pictures`` an alert also shows the newest flagged picture whose address was given to ``observe``. Finding and
uploading it takes seconds, so that alert goes out in a thread and never holds up the ingestion.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Notifier(Protocol):
    def send(self, title: str, *, severity: str = ..., details: Any = ..., link: Any = ...) -> bool: ...


@dataclass(frozen=True)
class RateAlertConfig:
    flag: str = "latency_spike"
    window_s: float = 300.0
    max_rate: float = 0.05
    min_requests: int = 200
    cooldown_s: float = 900.0

    def __post_init__(self) -> None:
        if not self.window_s > 0 or not self.cooldown_s >= 0:
            raise ValueError("window_s must be > 0 and cooldown_s >= 0")
        if not 0 < self.max_rate <= 1:
            raise ValueError("max_rate must be in (0, 1]")
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")


class RateAlerter:
    def __init__(
        self,
        notifier: Notifier | None,
        config: RateAlertConfig | None = None,
        *,
        pictures: Callable[[str, Sequence[str]], bytes | None] | None = None,
    ) -> None:
        """``pictures``: (address, lines to write on it) -> JPEG or None. ``notifier.send`` must then take ``image``."""
        self.notifier = notifier
        self.pictures = pictures
        self._sample: tuple[float, str] | None = None  # newest flagged request with a picture
        # One thread keeps the order; it is waited for when the program ends.
        self._sender = ThreadPoolExecutor(1, thread_name_prefix="rate-alert") if pictures else None
        self.config = config or RateAlertConfig()
        self._events: deque[tuple[float, bool]] = deque()
        self._flagged = 0
        self._last_ts: float | None = None
        self._firing = False
        self._last_alert_ts: float | None = None
        self.alerts_sent = 0
        self.resolved_sent = 0

    def observe(
        self, ts: float, flags: list[str] | tuple[str, ...], sample_uri: str | None = None
    ) -> None:
        flagged = self.config.flag in flags
        if flagged and sample_uri and (self._sample is None or ts >= self._sample[0]):
            self._sample = (ts, sample_uri)
        self._events.append((ts, flagged))
        self._flagged += flagged
        self._last_ts = ts if self._last_ts is None else max(self._last_ts, ts)

    def _evict(self) -> None:
        assert self._last_ts is not None
        cutoff = self._last_ts - self.config.window_s
        while self._events and self._events[0][0] <= cutoff:
            _ts, flagged = self._events.popleft()
            self._flagged -= flagged

    def window(self) -> tuple[int, int]:
        """(requests, flagged) in the current window."""
        if self._last_ts is not None:
            self._evict()
        return len(self._events), self._flagged

    def check(self) -> str | None:
        """Evaluate after a batch; returns "alert", "resolved" or None (what was sent)."""
        if self._last_ts is None:
            return None
        n, flagged = self.window()
        c = self.config
        rate = flagged / n if n else 0.0
        breach = n >= c.min_requests and rate >= c.max_rate
        details = {"flag": c.flag, "rate": f"{rate:.2%}", "flagged": flagged, "requests": n,
                   "window_s": int(c.window_s), "threshold": f"{c.max_rate:.0%}"}
        if breach:
            in_cooldown = (self._last_alert_ts is not None
                           and self._last_ts - self._last_alert_ts < c.cooldown_s)
            if self._firing and in_cooldown:
                return None
            self._firing = True
            self._last_alert_ts = self._last_ts
            self.alerts_sent += 1
            logger.warning("rate alert: %s", details)
            self._send(f"{c.flag} rate {rate:.1%} over {int(c.window_s)} s", "warning", details)
            return "alert"
        if self._firing and rate < c.max_rate:
            self._firing = False
            self.resolved_sent += 1
            logger.info("rate alert resolved: %s", details)
            self._send(f"{c.flag} rate back to {rate:.1%}", "info", details)
            return "resolved"
        return None

    def _send(self, title: str, severity: str, details: dict[str, Any]) -> None:
        if self.notifier is None:
            return
        if self._sender is None:
            self._deliver(title, severity, details)
            return
        uri = None
        if severity != "info" and self._sample is not None and self._last_ts is not None:
            ts, sampled = self._sample
            uri = sampled if ts > self._last_ts - self.config.window_s else None
        self._sender.submit(self._deliver, title, severity, details, uri)

    def _deliver(self, title: str, severity: str, details: dict[str, Any], sample_uri: str | None = None) -> None:
        assert self.notifier is not None
        extra: dict[str, Any] = {}
        if sample_uri is not None and self.pictures is not None:
            try:
                extra["image"] = self.pictures(sample_uri, [title, f"{details['flagged']} of {details['requests']} requests"])
            except Exception:
                logger.warning("no picture for the rate alert", exc_info=True)
        try:
            self.notifier.send(title, severity=severity, details=details, **extra)
        except Exception:  # an alert channel failure must never stop log ingestion
            logger.exception("notifier failed")
