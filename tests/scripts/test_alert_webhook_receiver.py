"""Local Alertmanager webhook receiver (Phase 3 exit demo): evidence of routing when no Slack
webhook is configured."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.error
import urllib.request

import pytest

from scripts import alert_webhook_receiver as rx


@pytest.fixture
def server(tmp_path):
    out = tmp_path / "alerts.jsonl"
    srv = rx.make_server("127.0.0.1", 0, out, clock=lambda: 1797786000.5, max_file_bytes=4096)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", out
    srv.shutdown()
    srv.server_close()
    t.join(timeout=5)


def _post(url, body: bytes, ctype="application/json"):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
    return urllib.request.urlopen(req, timeout=5)


ALERT = {
    "version": "4",
    "status": "firing",
    "receiver": "local-webhook",
    "groupLabels": {"alertname": "APCLInputDrift"},
    "alerts": [
        {
            "status": "firing",
            "labels": {"alertname": "APCLInputDrift", "column": "brightness"},
            "startsAt": "2026-12-21T01:00:00Z",
        }
    ],
}


def test_post_appends_payload_with_receive_time(server):
    url, out = server
    assert _post(url + "/alert", json.dumps(ALERT).encode()).status == 200
    assert _post(url + "/alert", json.dumps({**ALERT, "status": "resolved"}).encode()).status == 200
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [x["payload"]["status"] for x in lines] == ["firing", "resolved"]
    assert lines[0]["received_at"] == 1797786000.5
    assert lines[0]["path"] == "/alert"


def test_rejects_invalid_json_and_oversized_bodies(server):
    url, out = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(url + "/alert", b"not json")
    assert exc.value.code == 400
    conn = http.client.HTTPConnection(url.removeprefix("http://"), timeout=5)
    conn.putrequest("POST", "/alert")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(rx.MAX_BODY + 1))
    conn.endheaders()
    assert conn.getresponse().status == 413  # from the header alone: a body still being sent would break the pipe
    conn.close()
    assert not out.exists() or out.read_text() == ""


def test_healthz(server):
    url, _ = server
    assert urllib.request.urlopen(url + "/healthz", timeout=5).status == 200


def test_cli_refuses_non_loopback_bind(tmp_path):
    with pytest.raises(SystemExit):
        rx.main(["--host", "0.0.0.0", "--out", str(tmp_path / "a.jsonl")])


def test_output_file_is_private(server):
    import stat

    url, out = server
    _post(url + "/alert", json.dumps(ALERT).encode())
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_rejects_non_json_content_type(server):
    url, out = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(url + "/alert", json.dumps(ALERT).encode(), ctype="text/plain")
    assert exc.value.code == 415
    assert not out.exists()


def test_requires_content_length(server):
    import http.client

    url, _ = server
    host, port = url.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.putrequest("POST", "/alert")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    conn.send(b"2\r\n{}\r\n0\r\n\r\n")
    assert conn.getresponse().status == 411


def test_deeply_nested_json_is_a_client_error(server):
    url, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(url + "/alert", b"[" * 100000 + b"]" * 100000)
    assert exc.value.code in (400, 413)


def test_stops_writing_when_the_file_limit_is_reached(server):
    url, out = server
    body = json.dumps({**ALERT, "pad": "x" * 3000}).encode()
    assert _post(url + "/alert", body).status == 200
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(url + "/alert", body)
    assert exc.value.code == 507
    assert len(out.read_text().splitlines()) == 1


def test_default_port_and_timeout():
    assert rx.build_parser().parse_args(["--out", "x.jsonl"]).port == 9095
    assert rx.REQUEST_TIMEOUT_S <= 30


def _raw_post(url, body, host_header):
    import http.client

    host, port = url.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.request("POST", "/alert", body, {"Content-Type": "application/json", "Host": host_header})
    return conn.getresponse().status


def test_rejects_foreign_host_header(server):
    """DNS rebinding: a page on attacker.example resolving to 127.0.0.1 is same-origin, so the
    content-type preflight does not protect it; the Host header still names the attacker."""
    url, out = server
    port = url.rsplit(":", 1)[1]
    assert _raw_post(url, json.dumps(ALERT), f"attacker.example:{port}") == 421
    assert not out.exists()
    assert _raw_post(url, json.dumps(ALERT), f"localhost:{port}") == 200


def test_tightens_mode_of_an_existing_output_file(tmp_path):
    out = tmp_path / "alerts.jsonl"
    out.write_text("")
    out.chmod(0o644)
    srv = rx.make_server("127.0.0.1", 0, out)
    srv.server_close()
    import stat

    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_huge_integer_is_a_client_error(server):
    url, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(url + "/alert", b'{"n": ' + b"9" * 5000 + b"}")
    assert exc.value.code == 400


def test_serves_ipv6_loopback(tmp_path):
    import socket

    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("::1 not configured on this host")
    srv = rx.make_server("::1", 0, tmp_path / "a.jsonl")
    assert srv.address_family == socket.AF_INET6
    srv.server_close()


def test_get_also_checks_host(server):
    import http.client

    url, _ = server
    host, port = url.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.request("GET", "/healthz", headers={"Host": f"attacker.example:{port}"})
    assert conn.getresponse().status == 421


def test_bound_loopback_address_is_an_allowed_host(tmp_path):
    srv = rx.make_server("127.0.0.2", 0, tmp_path / "a.jsonl")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.2:{srv.server_address[1]}"
        assert _raw_post(url, json.dumps(ALERT), url.removeprefix("http://")) == 200
    finally:
        srv.shutdown()
        srv.server_close()
