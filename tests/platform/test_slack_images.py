"""Alerts with a picture: the upload to Slack and its fallback. No network."""

import http.client
import io
import json
import logging
import urllib.error
import urllib.parse
import urllib.request

import pytest

from src.platform.observability import notifier as mod
from src.platform.observability.notifier import SlackImageNotifier, SlackNotifier

TOKEN = "xoxb-" + "1-test"  # not a real one
HOOK = "https://hooks.slack.com/" + "services/T000/B000/XXXX"
UPLOAD = "https://files.slack.com/upload/v1/ABC123"
PLACE = {"ok": True, "upload_url": UPLOAD, "file_id": "F1"}


class Slack:
    """Answers in order: a dict is JSON with 200, bytes a plain 200, a number an HTTP error."""

    def __init__(self, *answers):
        self.answers, self.requests, self.slept = list(answers), [], []

    def __call__(self, req, timeout):
        self.requests.append(req)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            raise urllib.error.HTTPError(req.full_url, answer, "err", {"Retry-After": "3"}, io.BytesIO())
        body = io.BytesIO(answer if isinstance(answer, bytes) else json.dumps(answer).encode())
        body.status = 200
        return body


def make(slack, hook=None, **kw):
    hook = hook or Slack(b"ok")
    text = SlackNotifier(HOOK, opener=hook, sleep=lambda s: None)
    return SlackImageNotifier(text, TOKEN, "C0123456789", opener=slack, sleep=slack.slept.append, **kw), hook


def test_upload_takes_three_steps_and_only_slack_sees_the_token():
    slack = Slack(PLACE, b"OK - 4", {"ok": True, "files": []})
    n, hook = make(slack)
    assert n.send("Drift", severity="warning", details={"column": "brightness"}, image=b"jpeg")
    ask, upload, done = slack.requests
    assert ask.full_url == "https://slack.com/api/files.getUploadURLExternal"
    form = urllib.parse.parse_qs(ask.data.decode())
    assert form["length"] == ["4"] and form["filename"] == ["alert.jpg"]
    assert upload.full_url == UPLOAD and upload.data == b"jpeg" and upload.get_header("Authorization") is None
    assert done.full_url == "https://slack.com/api/files.completeUploadExternal"
    body = json.loads(done.data)
    assert body["channel_id"] == "C0123456789" and body["files"][0]["id"] == "F1"
    assert "*Drift*" in body["initial_comment"] and "brightness" in body["initial_comment"]
    assert ask.get_header("Authorization") == done.get_header("Authorization") == f"Bearer {TOKEN}"
    assert hook.requests == []


@pytest.mark.parametrize("answers", [
    [{"ok": False, "error": "invalid_auth"}],
    [PLACE, b"OK", {"ok": False, "error": "not_in_channel"}],
    [PLACE, 403],
    [b"<html>"],
    [[1]],
    [{"ok": True}],
    [500, 503, 429],
    [ValueError(f"bad {UPLOAD} {TOKEN}")],
])
def test_text_goes_out_when_the_upload_fails(answers, caplog):
    n, hook = make(Slack(*answers))
    with caplog.at_level(logging.DEBUG):
        assert n.send("Drift", image=b"jpeg") is True
    assert "Drift" in json.loads(hook.requests[0].data)["text"] and len(hook.requests) == 1
    assert TOKEN not in caplog.text and UPLOAD not in caplog.text and HOOK not in caplog.text


@pytest.mark.parametrize("problem", [429, 500, 502, 503, 504, urllib.error.URLError("down"), TimeoutError(), http.client.BadStatusLine("")])
def test_short_problems_are_tried_again(problem):
    slack = Slack(PLACE, problem, problem, b"OK", {"ok": True})
    n, hook = make(slack)
    assert n.send("Drift", image=b"jpeg") and hook.requests == []
    assert slack.slept == ([3, 3] if isinstance(problem, int) else [1, 2])  # Retry-After, otherwise doubling


def test_upload_ends_at_the_deadline():
    now = [0.0]
    slack = Slack(500, 500, 500)
    n, hook = make(slack, deadline_s=2.5, clock=lambda: now[0], max_attempts=9)
    n._sleep = lambda s: now.__setitem__(0, now[0] + s)
    assert n.send("Drift", image=b"jpeg") and len(slack.requests) == 1 and len(hook.requests) == 1


@pytest.mark.parametrize("url", [
    "http://files.slack.com/x", "https://slack.com.evil.example/x", "https://evilslack.com/x", "https://127.0.0.1/x",
    "https://files.slack.com@evil.example/x", "https://user@files.slack.com/x", "https://files.slack.com:9000/x",
    "https://files.slack.com:x/", "https://evil.example/files.slack.com", "https://files.slack.com/\n", "file:///etc/passwd", None,
    "https://evil%2ecom%2f.slack.com/x", "https://evil.com\\.slack.com/x", "https://.slack.com/x", "https://evil.com%23.slack.com/x",
])
def test_picture_only_goes_to_slack(url):
    slack = Slack(PLACE | {"upload_url": url})
    n, hook = make(slack)
    assert n.send("Drift", image=b"jpeg") and len(slack.requests) == 1 and len(hook.requests) == 1


def test_known_upload_hosts():
    assert mod._is_slack_upload_url(UPLOAD) and mod._is_slack_upload_url("https://slack-files.com/x")


def test_redirects_are_refused():
    request = urllib.request.Request(UPLOAD, data=b"x")
    assert mod._NoRedirect().redirect_request(request, None, 302, "", {}, "https://evil.example/") is None


def test_without_picture_or_settings_it_is_the_webhook():
    n, hook = make(Slack())
    assert n.send("Text only") and len(hook.requests) == 1
    off = SlackImageNotifier(SlackNotifier(None), None, None)
    assert not off.enabled and off.send("x", image=b"jpeg") is False


def test_settings_from_the_environment(monkeypatch, tmp_path, caplog):
    for name in (mod.ENV_URL, mod.ENV_URL_FILE, mod.ENV_BOT_TOKEN, mod.ENV_BOT_TOKEN_FILE, mod.ENV_CHANNEL):
        monkeypatch.delenv(name, raising=False)
    assert not SlackImageNotifier.from_env().images_enabled and not caplog.records
    file = tmp_path / "token"
    file.write_text(TOKEN + "\n")
    monkeypatch.setenv(mod.ENV_BOT_TOKEN_FILE, str(file))
    assert not SlackImageNotifier.from_env().images_enabled and mod.ENV_CHANNEL in caplog.text
    monkeypatch.setenv(mod.ENV_CHANNEL, "C0123456789")
    n = SlackImageNotifier.from_env()
    assert n.images_enabled and TOKEN not in repr(n)
    file.write_text("xoxp-" + "secretsecret")
    assert not SlackImageNotifier.from_env().images_enabled and "secretsecret" not in caplog.text
    file.write_text(TOKEN)
    monkeypatch.setenv(mod.ENV_CHANNEL, "#apcl-alerts")
    assert not SlackImageNotifier.from_env().images_enabled


@pytest.mark.parametrize("url", [HOOK + " x", HOOK + "\n", HOOK + "é", "https://hooks.slack.com:x/services/secret", "https://a@hooks.slack.com/x"])
def test_bad_webhook_address_is_refused_without_showing_it(url):
    with pytest.raises(ValueError) as problem:
        SlackNotifier(url)
    assert "services/" not in str(problem.value)


def test_a_broken_answer_of_the_webhook_is_tried_again():
    hook = Slack(http.client.BadStatusLine(""), b"ok")
    assert SlackNotifier(HOOK, opener=hook, sleep=lambda s: None).send("x") and len(hook.requests) == 2


def test_space_around_the_webhook_address_does_no_harm(monkeypatch):
    monkeypatch.setenv(mod.ENV_URL, HOOK + "\r\n")
    assert SlackNotifier.from_env().enabled
