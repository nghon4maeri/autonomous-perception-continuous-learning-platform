"""The scene line of an alert: optional, late and never in the way."""

import threading
import time
from datetime import UTC, datetime

import pandas as pd
import pytest

from src.platform.labeling import drive_tags
from src.platform.monitoring.log_monitor_service import LocalObjectStore
from src.platform.observability.scene_context import SceneContext, _time

START = datetime(2026, 12, 30, 0, 5, tzinfo=UTC).timestamp()
SINCE, OVER = "2026-12-30T00:05:00.123456789Z", "2026-12-30T00:10:00Z"


def tags(at, time="night", n=4):
    return pd.DataFrame([{"object_uri": f"s3://apcl-raw/{at}/{i}.png", "sequence_id": "0", "frame_id": str(i), "timestamp": at + i, "weather": "unknown",
                          "timeofday": time, "scene": "highway", "model": "m", "revision": "r", "prompt_hash": "p"} for i in range(n)])


@pytest.fixture
def store(tmp_path):
    s = LocalObjectStore(tmp_path)
    drive_tags.save(s, "2026-12-29", tags(START - 600))  # ten minutes before, on the day before
    drive_tags.save(s, "2026-12-30", pd.concat([tags(START + 60), tags(START + 7200, "daytime")]))
    return s


def test_the_line_is_about_the_time_of_the_alert(store):
    scene = SceneContext(store, clock=lambda: START + 9000)
    text = scene("APCLInputDrift", SINCE, OVER)
    assert "night 100%" in text and "weather: unknown 100%" in text and "from 8 pictures" in text
    assert "from 12 pictures" in scene("APCLInputDrift", SINCE, "0001-01-01T00:00:00Z")  # not over yet


def test_nothing_to_say(store, tmp_path):
    scene = SceneContext(store, clock=lambda: START + 9000)
    assert scene("KafkaDown", SINCE, OVER) is None and scene("APCLInputDrift", None) is None and scene("APCLInputDrift", "soon") is None
    assert scene("APCLInputDrift", "2027-12-30T00:00:00Z") is None and scene("APCLInputDrift", "2026-11-30T00:00:00Z", "2026-11-30T01:00:00Z") is None
    assert SceneContext(LocalObjectStore(tmp_path / "empty"), clock=lambda: START + 9000)("APCLInputDrift", SINCE) is None


def test_a_store_that_is_away_or_hangs_does_not_hold_the_alert():
    gate = threading.Event()

    class Store:
        calls = 0

        def list(self, prefix):
            Store.calls += 1
            gate.wait(5)
            raise ConnectionError("secret")

    scene = SceneContext(Store(), deadline_s=0.05, clock=lambda: START + 60)
    began = time.monotonic()
    assert scene("APCLInputDrift", SINCE) is None and scene("APCLInputDrift", SINCE) is None
    assert time.monotonic() - began < 2 and Store.calls == 1  # the second alert does not wait behind the first
    gate.set()


def test_an_error_is_logged_without_its_message(caplog):
    class Store:
        def list(self, prefix):
            raise ConnectionError("secret")

    assert SceneContext(Store(), clock=lambda: START + 60)("APCLInputDrift", SINCE) is None
    assert "ConnectionError" in caplog.text and "secret" not in caplog.text


def test_times_without_a_zone_do_not_count():
    assert _time("2026-12-30T00:05:00") is None and _time(5) is None and _time("2026-12-30T00:05:00Z") == START
