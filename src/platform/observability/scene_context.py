"""One line for an alert about the scene of its pictures, from the tags that scripts/tag_drive.py has stored.

The tags are made after the drive, so the first message of an alert seldom has the line; the one that says it is over, or a repeated
one, can have it. An alert never depends on it: no tags, a store that is away or slow, and it goes out without the line.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from src.platform.observability.alert_images import (
    DRIFT_ALERTS,
    ERROR_ALERTS,
    MAX_AGE_S,
    READ_TIMEOUT_S,
    SLOW_ALERTS,
    SPIKE_ALERTS,
)

if TYPE_CHECKING:
    from src.platform.monitoring.log_monitor_service import ObjectStore

logger = logging.getLogger(__name__)

ALERTS = DRIFT_ALERTS | ERROR_ALERTS | SLOW_ALERTS | SPIKE_ALERTS  # those about pictures
DEADLINE_S = 3.0
LONGEST_S = 86400.0  # of an alert that lasts for days only the first day counts


class SceneContext:
    def __init__(self, store: ObjectStore, *, deadline_s: float = DEADLINE_S, clock: Callable[[], float] = time.time) -> None:
        self.store, self.deadline_s, self.clock = store, deadline_s, clock
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="scene-context")
        self._last: Future[str | None] | None = None

    @classmethod
    def from_env(cls) -> SceneContext:
        from src.platform.monitoring.log_monitor_service import S3ObjectStore
        from src.platform.storage.minio_client import get_client

        return cls(S3ObjectStore(client=get_client("silver", timeout_s=READ_TIMEOUT_S)))

    def __call__(self, alertname: str, since: Any, until: Any = None) -> str | None:
        """``since``, ``until``: startsAt and endsAt of the alert. None if there is nothing to say."""
        if alertname not in ALERTS:
            return None
        if self._last is not None and not self._last.done():
            return None  # the store still hangs
        self._last = self._worker.submit(self._line, since, until)
        try:
            return self._last.result(timeout=self.deadline_s)
        except FutureTimeout:
            logger.warning("no scene tags for the alert: not ready after %.0f s", self.deadline_s)
        except Exception as exc:  # the alert must go out
            logger.warning("no scene tags for the alert: %s", type(exc).__name__)
        return None

    def _line(self, since: Any, until: Any) -> str | None:
        """Of the pictures that can have set off the alert: from ``MAX_AGE_S`` before it started until it was over."""
        import pandas as pd

        from src.platform.labeling import drive_tags

        now = self.clock()
        start = _time(since)
        if start is None or start > now:
            return None
        end = _time(until)  # 0001-01-01 or a guess in the future while the alert fires
        end = min(now, start + LONGEST_S) if end is None or end < start else min(now, end, start + LONGEST_S)
        start -= MAX_AGE_S
        day, last = (datetime.fromtimestamp(t, UTC).date() for t in (start, end))
        found = []
        while day <= last:
            if (tags := drive_tags.load(self.store, day.isoformat())) is not None:
                found.append(tags[tags["timestamp"].between(start, end)])
            day += timedelta(days=1)
        rows = pd.concat(found) if found else None
        return None if rows is None or rows.empty else drive_tags.line(rows)


def _time(text: Any) -> float | None:
    """Alertmanager writes RFC 3339, with up to nine digits of a second."""
    try:
        at = datetime.fromisoformat(text)
        return at.timestamp() if at.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None
