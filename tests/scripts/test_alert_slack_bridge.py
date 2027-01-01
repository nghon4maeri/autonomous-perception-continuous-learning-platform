"""The bridge from Alertmanager to Slack (scripts/alert_slack_bridge.py)."""

import http.client
import json
import threading
from pathlib import Path

import pytest
import yaml

from scripts import alert_slack_bridge as mod

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "t" * 40


def payload(status="firing", name="APCLInputDrift", severity="warning", **over):
    alert = {"status": status, "labels": {"alertname": name, "severity": severity, "service": "drift-monitor", "column": "brightness"},
             "annotations": {"summary": "Input drift"}, "startsAt": "2026-12-29T12:00:00Z"}
    return {"status": status, "alerts": [alert | over], "commonLabels": {"alertname": name, "severity": severity}}


class Slack:
    def __init__(self, works=True):
        self.works, self.sent = works, []

    def send(self, title, *, severity="info", details=None, link=None, image=None):
        self.sent.append({"title": title, "severity": severity, "details": details, "image": image})
        return self.works


@pytest.fixture
def serve():
    running = []

    def start(notifier, picture=lambda name: b"jpeg", **kw):
        srv = mod.make_server("127.0.0.1", 0, notifier, picture, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        running.append(srv)

        def call(body=None, method="POST", path="/alertmanager", **headers):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
            names = {"Content-Type": "application/json", "Content-Length": str(len(data or b""))}
            names |= {k.replace("_", "-"): v for k, v in headers.items()}
            conn.putrequest(method, path, skip_host="Host" in names)
            for k, v in names.items():
                if v is not None:
                    conn.putheader(k, v)
            conn.endheaders(data)
            status = conn.getresponse().status
            conn.close()
            return status

        return call

    yield start
    for srv in running:
        srv.shutdown()
        srv.server_close()


def test_firing_has_a_picture_and_resolved_has_none(serve):
    slack, asked = Slack(), []
    call = serve(slack, lambda name: asked.append(name) or b"jpeg")
    assert call(payload()) == 200 and call(payload("resolved")) == 200
    fired, resolved = slack.sent
    assert fired["image"] == b"jpeg" and "[FIRING] APCLInputDrift" in fired["title"] and fired["details"]["column"] == "brightness"
    assert resolved["image"] is None and resolved["severity"] == "info" and "[RESOLVED]" in resolved["title"]
    assert asked == ["APCLInputDrift"]


def test_text_goes_out_when_there_is_no_picture(serve):
    def away(_):
        raise ConnectionError("S3 away")

    slack = Slack()
    assert serve(slack, away)(payload()) == 200 and serve(slack, lambda _: None)(payload()) == 200
    assert [s["image"] for s in slack.sent] == [None, None]


def test_the_scene_is_a_line_more_and_never_in_the_way(serve):
    slack, asked = Slack(), []
    over = payload("resolved", endsAt="2026-12-29T12:30:00Z")
    call = serve(slack, scene=lambda *a: asked.append(a) or "timeofday: night 90% <!channel>")
    assert call(payload()) == 200 and call(over) == 200
    assert asked == [("APCLInputDrift", "2026-12-29T12:00:00Z", None), ("APCLInputDrift", "2026-12-29T12:00:00Z", "2026-12-29T12:30:00Z")]
    assert all("night 90%" in s["details"]["scene"] and "<" not in s["details"]["scene"] for s in slack.sent)

    group = payload(startsAt="2026-12-29T13:00:00Z")
    group["alerts"].append(payload(startsAt="2026-12-29T11:00:00Z")["alerts"][0])
    assert call(group) == 200 and asked[-1][1] == "2026-12-29T11:00:00Z"  # from the first one of the group

    def away(*_):
        raise ConnectionError("S3 away")

    quiet = Slack()
    assert serve(quiet, scene=away)(payload()) == 200 and serve(quiet, scene=lambda *_: None)(payload()) == 200 and serve(quiet)(payload()) == 200
    assert all("scene" not in s["details"] and s["image"] == b"jpeg" for s in quiet.sent) and len(quiet.sent) == 3


def test_alertmanager_tries_again_when_slack_is_away(serve):
    assert serve(Slack(works=False))(payload()) == 502


def test_requests_that_are_not_from_alertmanager(serve):
    slack = Slack()
    call = serve(slack)
    assert call(payload(), Host="evil.example") == 421 and call(method="GET", path="/healthz", Host="evil.example") == 421
    assert call(payload(), Content_Type="text/plain") == 415
    assert call(payload(), Content_Length=None) == 411 and call(payload(), Transfer_Encoding="chunked") == 411
    assert call(b"{}", Content_Length=str((1 << 20) + 1)) == 413
    assert call(b"{}", Content_Length="-1") == 400 and call(b"{no") == 400 and call(b"\xff") == 400
    assert call([]) == 400 and call({"status": "firing", "alerts": []}) == 400 and call({"status": "firing", "alerts": [1]}) == 400
    assert call(payload(), path="/other") == 404 and call(method="GET", path="/other") == 404
    assert call(method="GET", path="/healthz") == 200 and slack.sent == []


def test_token(serve):
    call = serve(Slack(), auth_token=TOKEN)
    assert call(payload()) == 401 and call(payload(), Authorization="Bearer x") == 401
    assert call(payload(), Authorization=f"Bearer {TOKEN}") == 200 and call(method="GET", path="/healthz") == 200


def test_labels_cannot_bring_markup_and_only_critical_calls_people():
    bad = payload(name="<!channel>", annotations={"summary": "`<https://evil.example|click>` " + "x" * 9999})
    args = mod.message(bad)
    assert "<" not in args["title"] and "<" not in args["details"]["summary"] and "`" not in args["details"]["summary"]
    assert len(args["details"]["summary"]) < 400
    assert mod.message(payload(severity="critical"))["title"].startswith("<!here> [FIRING]")
    assert "<!here>" not in mod.message(payload("resolved", severity="critical"))["title"]
    assert mod.message(payload(severity="odd"))["severity"] == "warning"


def test_only_alerts_of_the_status_of_the_group_count():
    group = payload()
    group["alerts"].append(payload("resolved", annotations={"summary": "over"})["alerts"][0])
    assert "over" not in str(mod.message(group)["details"])


@pytest.mark.parametrize(("args", "why"), [
    (["--host", "0.0.0.0"], "loopback"), (["--reference-dt", "2026-12-20"], "give both"),
    (["--reference-dt", "today", "--reference-run-id", "r"], "YYYY-MM-DD"), (["--auth-token-file", "/nonexistent"], "nonexistent"),
    ([], "APCL_SLACK_WEBHOOK_URL"),
])
def test_start_is_refused(args, why, monkeypatch, capsys):
    for name in ("APCL_SLACK_WEBHOOK_URL", "APCL_SLACK_WEBHOOK_URL_FILE", "APCL_SLACK_BOT_TOKEN", "APCL_SLACK_BOT_TOKEN_FILE"):
        monkeypatch.delenv(name, raising=False)
    if args:
        monkeypatch.setenv("APCL_SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/x")
    monkeypatch.setattr(mod, "make_server", lambda *a, **k: pytest.fail("it started"))
    with pytest.raises(SystemExit):
        mod.main(args)
    assert why in capsys.readouterr().err


def test_alertmanager_sends_to_the_bridge_and_still_to_the_receiver():
    cfg = yaml.safe_load((ROOT / "configs/observability/alertmanager.slack-images.yml").read_text())
    hooks = {r["name"]: r["webhook_configs"][0] for r in cfg["receivers"]}
    assert hooks["local-webhook"]["url"] == "http://127.0.0.1:9095/alertmanager"
    assert hooks["slack-images"]["url"] == f"http://127.0.0.1:{mod.build_parser().parse_args([]).port}{mod.PATH}"
    first, *rest = cfg["route"]["routes"]
    assert first["receiver"] == "local-webhook" and first["continue"] is True and "matchers" not in first
    assert {(r["receiver"], *r["matchers"]) for r in rest} == {("slack-images", 'severity="critical"'), ("slack-images", 'severity="warning"')}
    override = yaml.safe_load((ROOT / "configs/docker/observability-compose.slack-images.yml").read_text())
    assert override["services"]["alertmanager"]["volumes"] == ["../observability/alertmanager.slack-images.yml:/etc/alertmanager/alertmanager.yml:ro"]


def test_a_failure_while_sending_is_tried_again_and_too_many_at_once_wait(serve, monkeypatch):
    class Broken:
        def send(self, *_, **__):
            raise UnicodeEncodeError("ascii", "x", 0, 1, "no")

    assert serve(Broken())(payload()) == 502
    monkeypatch.setattr(mod, "MAX_AT_ONCE", 0)
    assert serve(Slack())(payload()) == 503


def test_a_sender_that_leaves_early_is_only_a_line_in_the_log(caplog):
    srv = mod.make_server("127.0.0.1", 0, Slack(), lambda name: None)
    try:
        handler = object.__new__(srv.RequestHandlerClass)
        handler.request_version, handler.requestline, handler.client_address = "HTTP/1.1", "POST /alertmanager HTTP/1.1", ("127.0.0.1", 1)

        class Gone:
            def write(self, data):
                raise BrokenPipeError

        handler.wfile = Gone()
        handler._reply(200, "sent")
    finally:
        srv.server_close()
    assert "left before the answer 200" in caplog.text
