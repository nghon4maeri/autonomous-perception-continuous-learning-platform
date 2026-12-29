"""Task 3.6: Slack notifier (D6) and Alertmanager/Prometheus configs — no secret in the repo."""

from __future__ import annotations

import json
import logging
import subprocess
import urllib.error
from pathlib import Path

import pytest
import yaml

from src.platform.observability.notifier import SlackNotifier, format_message

REPO = Path(__file__).resolve().parents[2]
URL = "https://hooks.slack.com/services/T000/B000/XXXXSECRET"


class _Resp:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Opener:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, req, timeout):
        self.requests.append(req)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return _Resp(out)


def _http_error(code):
    return urllib.error.HTTPError(URL, code, "err", {}, None)


def test_send_posts_json_to_webhook():
    op = Opener([200])
    n = SlackNotifier(URL, opener=op, sleep=lambda s: None)
    assert n.send("Drift detected", severity="warning", details={"drift_share": 0.5},
                  link="http://mlflow/run/1")
    (req,) = op.requests
    assert req.full_url == URL and req.get_method() == "POST"
    assert req.get_header("Content-type") == "application/json"
    body = json.loads(req.data)
    assert "Drift detected" in body["text"] and "drift_share" in body["text"]
    assert "http://mlflow/run/1" in body["text"]


def test_retries_on_5xx_and_429_then_succeeds():
    op = Opener([_http_error(503), _http_error(429), 200])
    sleeps = []
    assert SlackNotifier(URL, opener=op, sleep=sleeps.append).send("x")
    assert len(op.requests) == 3 and len(sleeps) == 2


def test_gives_up_after_max_attempts_without_raising():
    op = Opener([_http_error(500)] * 3)
    assert SlackNotifier(URL, opener=op, sleep=lambda s: None, max_attempts=3).send("x") is False
    assert len(op.requests) == 3


def test_no_retry_on_4xx():
    op = Opener([_http_error(404)])
    assert SlackNotifier(URL, opener=op, sleep=lambda s: None).send("x") is False
    assert len(op.requests) == 1


def test_network_error_returns_false():
    op = Opener([urllib.error.URLError("dns")] * 3)
    assert SlackNotifier(URL, opener=op, sleep=lambda s: None).send("x") is False


def test_webhook_url_never_logged(caplog):
    caplog.set_level(logging.DEBUG)
    op = Opener([_http_error(500)] * 3)
    SlackNotifier(URL, opener=op, sleep=lambda s: None).send("x")
    assert "XXXXSECRET" not in caplog.text and "hooks.slack.com/services" not in caplog.text
    assert "XXXXSECRET" not in repr(SlackNotifier(URL))


def test_disabled_without_url(monkeypatch, caplog):
    monkeypatch.delenv("APCL_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("APCL_SLACK_WEBHOOK_URL_FILE", raising=False)
    n = SlackNotifier.from_env()
    assert not n.enabled
    assert n.send("x") is False


def test_from_env_url_and_file(monkeypatch, tmp_path):
    monkeypatch.setenv("APCL_SLACK_WEBHOOK_URL", URL)
    assert SlackNotifier.from_env().enabled
    monkeypatch.delenv("APCL_SLACK_WEBHOOK_URL")
    f = tmp_path / "url"
    f.write_text(URL + "\n")
    monkeypatch.setenv("APCL_SLACK_WEBHOOK_URL_FILE", str(f))
    assert SlackNotifier.from_env().enabled


@pytest.mark.parametrize("bad", ["http://hooks.slack.com/services/x", "https://evil.example/x",
                                 "file:///etc/passwd"])
def test_rejects_non_slack_https_url(bad):
    with pytest.raises(ValueError):
        SlackNotifier(bad)


def test_text_from_a_log_is_no_markup():
    text = format_message("a <!channel> & b", details={"reason": "frame `<https://evil|logs>`"}, link="https://ok")
    assert "<!channel>" not in text and "<https://evil" not in text and text.count("`") == 2
    assert "&lt;!channel&gt; &amp; b" in text and "<https://ok|details>" in text


def test_format_message_severity_and_unknown_rejected():
    text = format_message("Pipeline failed", severity="critical", details={"run": "abc"})
    assert text.startswith(":red_circle:") and "Pipeline failed" in text and "run" in text
    with pytest.raises(ValueError):
        format_message("x", severity="loud")


# ------------------------------------------------------------------ configs


def _yaml(rel):
    return yaml.safe_load((REPO / rel).read_text())


def test_alertmanager_reads_url_from_file_and_routes_by_severity():
    cfg = _yaml("configs/observability/alertmanager.yml")
    assert cfg["global"]["slack_api_url_file"].startswith("/etc/alertmanager-slack/")
    assert "slack_api_url" not in cfg["global"]
    names = {r["name"] for r in cfg["receivers"]}
    assert cfg["route"]["receiver"] in names
    matchers = [m for r in cfg["route"]["routes"] for m in r["matchers"]]
    assert 'severity="critical"' in matchers
    for r in cfg["receivers"]:
        for s in r.get("slack_configs", []):
            assert "api_url" not in s  # only the global file reference


def test_prometheus_rules_reference_gateway_metrics():
    rules = _yaml("configs/observability/alerts/apcl-gateway.rules.yml")
    exprs = " ".join(r["expr"] for g in rules["groups"] for r in g["rules"])
    for metric in ("apcl_gateway_log_dropped_total", "apcl_inference_latency_seconds_bucket",
                   "apcl_inference_total"):
        assert metric in exprs
    for g in rules["groups"]:
        for r in g["rules"]:
            assert r["labels"]["severity"] in {"warning", "critical"}


def test_no_slack_webhook_committed():
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                             check=True).stdout.split()
    offenders = []
    for rel in tracked:
        p = REPO / rel
        if p.suffix in {".py", ".yml", ".yaml", ".json", ".md", ".env", ".example", ".toml"}:
            text = p.read_text(errors="ignore")
            if "hooks.slack.com/services/T" in text and rel != "tests/platform/test_notifier.py":
                offenders.append(rel)
    assert offenders == []
