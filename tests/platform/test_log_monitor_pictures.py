"""The log monitor as a program: whether its alerts get pictures."""

import signal

import confluent_kafka
import pytest

from src.platform.monitoring import log_monitor_service as mod
from src.platform.observability import alert_images, notifier


@pytest.mark.parametrize("problem", [None, RuntimeError("APCL_S3_READER_SECRET_KEY must be set")])
def test_rate_alerts_get_pictures_when_a_slack_app_is_set_up(monkeypatch, tmp_path, problem):
    class Images:
        def for_sample(self, uri, lines):
            return b"jpeg"

    def from_env():
        if problem:
            raise problem
        return Images()

    class Consumer:
        def __init__(self, settings):
            pass

        def subscribe(self, topics):
            pass

        def close(self):
            pass

    monitors = []
    monkeypatch.setattr(alert_images.AlertImages, "from_env", from_env)
    monkeypatch.setattr(confluent_kafka, "Consumer", Consumer)
    monkeypatch.setattr(mod, "run_consumer", lambda consumer, monitor, **kw: monitors.append(monitor))
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    monkeypatch.setenv("APCL_KAFKA_MONITOR_PASSWORD", "x")
    monkeypatch.setenv(notifier.ENV_BOT_TOKEN, "xoxb-" + "1-test")
    monkeypatch.setenv(notifier.ENV_CHANNEL, "C0123456789")
    args = ["--store", f"local:{tmp_path}", "--bootstrap", "localhost:1"]
    assert mod.main(args) == 0
    monkeypatch.delenv(notifier.ENV_CHANNEL)
    assert mod.main(args) == 0
    with_app, without = (m.alerter.pictures for m in monitors)
    assert without is None and (with_app is None if problem else with_app("s3://apcl-raw/x", []) == b"jpeg")
