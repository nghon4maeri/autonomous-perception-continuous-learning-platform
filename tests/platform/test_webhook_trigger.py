"""Unit tests for the S3 Alertmanager -> KFP retrain webhook trigger (task 3.12, C6).

Covers:
- Alert validation (only firing APCLInputDrift from drift-monitor; untrusted label sanitization)
- Idempotency (fingerprint + startsAt), 24h cooldown, daily cap (1/day), SQLite persistence
- Active training run -> skipped_active_run (never queued, logged to MLflow)
- Default dry_run=True (logs decision to MLflow, never calls KFP create_run)
- Live submit (pinned pipeline_id/version_id & fixed params; KFP failure does not burn quota)
- Provenance lookup of drift_report_run_id from MLflow (fallback 'unresolved')
- HTTP hardening (Host allowlist 421, Content-Type 415, Content-Length 411, size cap 413, 404 path)
- CLI startup validation (loopback host, MLflow URI/experiment/source, pinned pipeline IDs)
"""

from __future__ import annotations

import contextlib
import http.client
import json
import logging
import os
import sqlite3
import stat
import threading
import urllib.error
from pathlib import Path
from typing import Any

import mlflow
import pytest

from src.platform.training import webhook_trigger as wt


class _FakeKfpClient:
    def __init__(
        self,
        *,
        active: bool = False,
        fail_active: bool = False,
        fail_create: bool | str = False,
        uncertain_create: bool = False,
        fail_find: bool = False,
    ) -> None:
        self.active = active
        self.fail_active = fail_active
        self.fail_create = fail_create  # definite refusal: KFP created nothing
        self.uncertain_create = uncertain_create  # KFP creates the run, then the reply times out
        self.fail_find = fail_find
        self.created: list[dict[str, Any]] = []

    def find_run_by_name(self, run_name: str) -> str | None:
        if self.fail_find:
            raise OSError("port-forward down")
        return next((c["run_id"] for c in self.created if c["run_name"] == run_name), None)

    def has_active_run(self) -> bool:
        if self.fail_active:
            raise OSError("port-forward down")
        return self.active

    def create_run(
        self,
        *,
        pipeline_id: str,
        pipeline_version_id: str,
        run_name: str,
        parameters: dict[str, Any],
    ) -> str:
        if self.fail_create:
            msg = self.fail_create if isinstance(self.fail_create, str) else "kfp api 400"
            raise wt.KfpNotSubmittedError(msg)
        run_id = f"kfp-run-{len(self.created) + 1}"
        self.created.append(
            {
                "pipeline_id": pipeline_id,
                "pipeline_version_id": pipeline_version_id,
                "run_name": run_name,
                "parameters": dict(parameters),
                "run_id": run_id,
            }
        )
        if self.uncertain_create:
            raise TimeoutError("read timed out")
        return run_id


def _alert_payload(
    *,
    status: str = "firing",
    alertname: str = "APCLInputDrift",
    service: str = "drift-monitor",
    column: str = "brightness",
    fingerprint: str = "a1b2c3d4e5f60001",
    starts_at: str = "2026-12-21T10:00:00Z",
    extra_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    labels = {
        "alertname": alertname,
        "service": service,
        "column": column,
        "severity": "warning",
    }
    if extra_labels:
        labels.update(extra_labels)
    return {
        "status": status,
        "alerts": [
            {
                "status": status,
                "fingerprint": fingerprint,
                "startsAt": starts_at,
                "labels": labels,
            }
        ],
    }


def _make_engine(
    tmp_path: Path,
    *,
    dry_run: bool = True,
    kfp: _FakeKfpClient | None = None,
    cooldown_s: float = 86_400.0,
    max_runs_per_day: int = 1,
    now_box: list[float] | None = None,
    drift_lookup=None,
) -> tuple[wt.RetrainTriggerEngine, _FakeKfpClient, Path]:
    db_path = tmp_path / "trigger_state.db"
    kfp_client = kfp or _FakeKfpClient()
    clock = (lambda: now_box[0]) if now_box is not None else (lambda: 1_797_847_300.0)
    engine = wt.RetrainTriggerEngine(
        state_store=wt.TriggerStateStore(db_path),
        kfp_client=kfp_client,
        pipeline_id="pipe-apcl-s3",
        pipeline_version_id="ver-pinned-001",
        fixed_parameters={"dataset": "kitti", "epochs": 50},
        dataset="kitti",
        split="train",
        experiment="apcl/track-c/smoke-retrain-trigger",
        source="fixture",
        dry_run=dry_run,
        cooldown_s=cooldown_s,
        max_runs_per_day=max_runs_per_day,
        clock=clock,
        drift_run_lookup=drift_lookup or (lambda _ts: "unresolved"),
    )
    return engine, kfp_client, db_path


def test_dry_run_default_logs_decision_without_calling_kfp(tmp_path: Path):
    engine, kfp, db_path = _make_engine(tmp_path, dry_run=True, drift_lookup=lambda _ts: "d" * 32)
    results = engine.handle_payload(_alert_payload())
    assert len(results) == 1
    res = results[0]
    assert res.decision == "dry_run"
    assert res.kfp_run_id is None
    assert res.mlflow_run_id is not None
    assert res.drift_report_run_id == "d" * 32
    assert kfp.created == []
    # State file must be 0600
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    run = mlflow.get_run(res.mlflow_run_id)
    assert run.data.params["decision"] == "dry_run"
    assert run.data.params["dry_run"] == "true"
    assert run.data.params["drift_report_run_id"] == "d" * 32
    assert run.data.params["pipeline_version_id"] == "ver-pinned-001"


def test_ignores_non_firing_wrong_alert_or_malformed_untrusted_labels(tmp_path: Path):
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False)
    cases = [
        _alert_payload(status="resolved"),
        _alert_payload(alertname="APCLLogMonitorDown"),
        _alert_payload(service="other-service"),
        _alert_payload(fingerprint="bad; DROP TABLE seen_keys;--"),
        _alert_payload(starts_at="not-a-timestamp"),
        _alert_payload(column="BRIGHTNESS;rm -rf"),
        {"status": "firing", "alerts": "not-a-list"},
    ]
    for payload in cases:
        results = engine.handle_payload(payload)
        assert all(r.decision == "ignored" for r in results)
    assert kfp.created == []


def test_idempotency_persists_across_store_restart(tmp_path: Path):
    now = [1_797_847_300.0]
    engine1, kfp1, db_path = _make_engine(tmp_path, dry_run=False, now_box=now)
    r1 = engine1.handle_payload(_alert_payload())[0]
    assert r1.decision == "triggered"
    assert r1.kfp_run_id == "kfp-run-1"
    assert len(kfp1.created) == 1

    # Re-instantiate engine on the same SQLite DB (simulating restart) and advance past cooldown
    now[0] += 100_000.0
    kfp2 = _FakeKfpClient()
    engine2 = wt.RetrainTriggerEngine(
        state_store=wt.TriggerStateStore(db_path),
        kfp_client=kfp2,
        pipeline_id="pipe-apcl-s3",
        pipeline_version_id="ver-pinned-001",
        fixed_parameters={"dataset": "kitti"},
        dataset="kitti",
        split="train",
        experiment="apcl/track-c/smoke-retrain-trigger",
        source="fixture",
        dry_run=False,
        clock=lambda: now[0],
        drift_run_lookup=lambda _ts: "unresolved",
    )
    r2 = engine2.handle_payload(_alert_payload())[0]
    assert r2.decision == "skipped_duplicate"
    assert kfp2.created == []


def test_cooldown_and_daily_cap_enforce_limits(tmp_path: Path):
    # 2026-12-21T10:00:00Z
    now = [1_797_847_200.0]
    engine, kfp, _ = _make_engine(
        tmp_path,
        dry_run=False,
        cooldown_s=3600.0,  # 1h cooldown to test daily cap separately
        max_runs_per_day=1,
        now_box=now,
    )
    r1 = engine.handle_payload(
        _alert_payload(fingerprint="aaaa0001", starts_at="2026-12-21T10:00:00Z")
    )[0]
    assert r1.decision == "triggered"

    # 30 min later -> blocked by cooldown
    now[0] += 1800.0
    r2 = engine.handle_payload(
        _alert_payload(fingerprint="aaaa0002", starts_at="2026-12-21T10:30:00Z")
    )[0]
    assert r2.decision == "skipped_cooldown"

    # 2h later (same UTC day, past 1h cooldown) -> blocked by daily cap (1/day)
    now[0] += 5400.0
    r3 = engine.handle_payload(
        _alert_payload(fingerprint="aaaa0003", starts_at="2026-12-21T12:00:00Z")
    )[0]
    assert r3.decision == "skipped_daily_cap"

    # Next UTC day (past cooldown & new day) -> allowed
    now[0] += 86_400.0
    r4 = engine.handle_payload(
        _alert_payload(fingerprint="aaaa0004", starts_at="2026-12-22T12:00:00Z")
    )[0]
    assert r4.decision == "triggered"
    assert len(kfp.created) == 2


def test_active_run_skips_without_queueing_and_logs_mlflow(tmp_path: Path):
    kfp = _FakeKfpClient(active=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    r = engine.handle_payload(_alert_payload())[0]
    assert r.decision == "skipped_active_run"
    assert r.mlflow_run_id is not None
    assert kfp.created == []
    run = mlflow.get_run(r.mlflow_run_id)
    assert run.data.params["decision"] == "skipped_active_run"


def test_live_submit_uses_pinned_pipeline_and_fixed_params_only(tmp_path: Path):
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False)
    payload = _alert_payload(
        extra_labels={"pipeline_id": "evil-pipe", "epochs": "999", "profile": "local-gpu"}
    )
    r = engine.handle_payload(payload)[0]
    assert r.decision == "triggered"
    assert len(kfp.created) == 1
    submitted = kfp.created[0]
    assert submitted["pipeline_id"] == "pipe-apcl-s3"
    assert submitted["pipeline_version_id"] == "ver-pinned-001"
    assert submitted["parameters"] == {"dataset": "kitti", "epochs": 50}


def test_kfp_submit_failure_does_not_burn_idempotency_or_daily_cap(tmp_path: Path):
    kfp = _FakeKfpClient(fail_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    r1 = engine.handle_payload(_alert_payload())[0]
    assert r1.decision == "error_kfp_submit"

    # Once KFP recovers, Alertmanager retry of the SAME alert succeeds
    kfp.fail_create = False
    r2 = engine.handle_payload(_alert_payload())[0]
    assert r2.decision == "triggered"
    assert len(kfp.created) == 1


def test_resolve_drift_report_run_id_finds_recent_drift_run_or_unresolved():
    from src.platform.tracking.mlflow_helpers import start_apcl_run

    exp = "apcl/track-c/smoke-drift-lookup"
    with start_apcl_run(
        exp, "drift-ok", track="C", dataset="kitti", split="val", source="fixture"
    ) as run:
        mlflow.log_param("state", "drift")
        expected_id = run.info.run_id
        start_s = run.info.start_time / 1000.0

    found = wt.resolve_drift_report_run_id(start_s + 60.0, experiment=exp)
    assert found == expected_id
    # Far in the past -> no matching run -> unresolved
    assert wt.resolve_drift_report_run_id(1000.0, experiment=exp) == "unresolved"
    # Non-existent experiment -> unresolved (never raises)
    assert (
        wt.resolve_drift_report_run_id(start_s, experiment="apcl/track-c/no-such-exp")
        == "unresolved"
    )


def test_http_server_hardening_and_end_to_end_post(tmp_path: Path):
    engine, _, _ = _make_engine(tmp_path, dry_run=True)
    srv = wt.make_server("127.0.0.1", 0, engine)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:

        def req(method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(method, path, body=body, headers=headers or {})
                resp = conn.getresponse()
                return resp.status, resp.read().decode()
            finally:
                conn.close()

        # DNS rebinding guard on GET and POST
        assert req("GET", "/healthz", headers={"Host": "evil.example:9096"})[0] == 421
        assert req("GET", "/healthz")[0] == 200
        assert req("GET", "/other")[0] == 404

        body = json.dumps(_alert_payload()).encode()
        assert (
            req(
                "POST",
                "/webhook/retrain",
                body,
                {"Host": "evil.example", "Content-Type": "application/json"},
            )[0]
            == 421
        )
        assert req("POST", "/wrong-path", body, {"Content-Type": "application/json"})[0] == 404
        assert req("POST", "/webhook/retrain", body, {"Content-Type": "text/plain"})[0] == 415
        assert (
            req("POST", "/webhook/retrain", b"not-json", {"Content-Type": "application/json"})[0]
            == 400
        )

        status, resp_text = req(
            "POST", "/webhook/retrain", body, {"Content-Type": "application/json"}
        )
        assert status == 200
        data = json.loads(resp_text)
        assert data["results"][0]["decision"] == "dry_run"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_cli_validates_loopback_mlflow_and_kfp_url(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    base = [
        "--state-db",
        str(tmp_path / "state.db"),
        "--pipeline-id",
        "pipe-1",
        "--pipeline-version-id",
        "ver-1",
        "--dataset",
        "kitti",
        "--split",
        "train",
        "--mlflow-uri",
        "http://127.0.0.1:5000",
    ]
    args = wt.parse_args(base)
    assert args.dry_run is True  # safe default

    for bad_extra, expected in [
        (["--host", "0.0.0.0"], "loopback"),
        (["--kfp-url", "http://10.0.0.5:8080"], "loopback"),
        (["--mlflow-uri", "sqlite:///mlruns/mlflow.db"], "single writer"),
        (["--experiment", "no-prefix"], "apcl/"),
        (["--source", "fixture"], "smoke-"),
        (["--cooldown-s", "-1"], "cooldown"),
        (["--max-runs-per-day", "0"], "max-runs-per-day"),
    ]:
        with pytest.raises(SystemExit) as exc:
            wt.parse_args(base + bad_extra)
        assert exc.value.code == 2 and expected in capsys.readouterr().err


def test_idempotency_canonicalizes_rfc3339_offsets_and_nanoseconds(tmp_path: Path):
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False, cooldown_s=0.0, max_runs_per_day=5)
    r1 = engine.handle_payload(
        _alert_payload(fingerprint="ff001122", starts_at="2026-12-21T10:00:00.000000000Z")
    )[0]
    r2 = engine.handle_payload(
        _alert_payload(fingerprint="ff001122", starts_at="2026-12-21T17:00:00+07:00")
    )[0]
    assert r1.decision == "triggered"
    assert r2.decision == "skipped_duplicate"
    assert len(kfp.created) == 1


def test_http_server_returns_502_on_kfp_error_and_rejects_missing_length(tmp_path: Path):
    kfp = _FakeKfpClient(fail_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            body = json.dumps(_alert_payload()).encode()
            conn.request(
                "POST", "/webhook/retrain", body=body, headers={"Content-Type": "application/json", **AUTH}
            )
            resp = conn.getresponse()
            assert resp.status == 502
            data = json.loads(resp.read().decode())
            assert data["results"][0]["decision"] == "error_kfp_submit"

            # Chunked / Transfer-Encoding rejected with 411
            conn.request(
                "POST",
                "/webhook/retrain",
                body=b"0\r\n\r\n",
                headers={"Content-Type": "application/json", **AUTH, "Transfer-Encoding": "chunked"},
            )
            resp2 = conn.getresponse()
            resp2.read()
            assert resp2.status == 411
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_kfp_http_client_against_local_stub_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    state = {"runs": [{"state": "SUCCEEDED"}], "submitted": []}

    class FakeKfpHandler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/apis/v2beta1/healthz":
                self._send(200, {"apiServerReady": True})
            elif self.path.startswith("/apis/v2beta1/runs"):
                self._send(200, {"runs": state["runs"]})
            else:
                self._send(404, {})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            state["submitted"].append(body)
            self._send(200, {"run_id": "kfp-live-001"})

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), FakeKfpHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = wt.KfpHttpClient(f"http://127.0.0.1:{port}")
        assert client.has_active_run() is False
        state["runs"] = [{"state": "RUNNING"}]
        assert client.has_active_run() is True
        run_id = client.create_run(
            pipeline_id="pipe-1",
            pipeline_version_id="ver-1",
            run_name="apcl-retrain-test",
            parameters={"epochs": 50},
        )
        assert run_id == "kfp-live-001"
        assert state["submitted"][0]["pipeline_version_reference"] == {
            "pipeline_id": "pipe-1",
            "pipeline_version_id": "ver-1",
        }
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_starts_at_overflow_and_bounds_and_http_500_wrapper(tmp_path: Path, monkeypatch):
    # Reference now: 2026-12-21T10:01:40Z (1_797_847_300.0)
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False)
    for bad_ts in [
        "0001-01-01T00:00:00+01:00",  # triggers OverflowError on astimezone(UTC)
        "9999-12-31T23:59:59-01:00",  # triggers OverflowError on astimezone(UTC)
        "2026-12-13T09:59:59Z",  # > 7 days old
        "2026-12-21T12:05:00Z",  # > 1 hour in the future
    ]:
        res = engine.handle_payload(_alert_payload(starts_at=bad_ts))
        assert len(res) == 1 and res[0].decision == "ignored"
    assert kfp.created == []
    # Timestamps inside [now - 7 days, now + 1 hour] are accepted by parse_drift_alert
    assert (
        wt.parse_drift_alert(
            _alert_payload(starts_at="2026-12-15T10:01:40Z")["alerts"][0], now=1_797_847_300.0
        )
        is not None
    )
    assert (
        wt.parse_drift_alert(
            _alert_payload(starts_at="2026-12-21T10:30:00Z")["alerts"][0], now=1_797_847_300.0
        )
        is not None
    )

    # Verify HTTP handler stays alive on OverflowError startsAt and wraps unhandled exceptions as 500
    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:

        def post(payload: dict[str, Any]) -> tuple[int, str]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                body = json.dumps(payload).encode()
                conn.request(
                    "POST", "/webhook/retrain", body=body, headers={"Content-Type": "application/json", **AUTH}
                )
                resp = conn.getresponse()
                return resp.status, resp.read().decode()
            finally:
                conn.close()

        status, text = post(_alert_payload(starts_at="0001-01-01T00:00:00+01:00"))
        assert status == 200
        assert json.loads(text)["results"][0]["decision"] == "ignored"

        def _boom(_payload: Any) -> list[wt.TriggerResult]:
            raise RuntimeError("sensitive internal db trace /secret/path")

        monkeypatch.setattr(engine, "handle_payload", _boom)
        status500, text500 = post(_alert_payload())
        assert status500 == 500
        assert json.loads(text500) == {"error": "internal"}
        assert "sensitive" not in text500
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_dry_run_rows_do_not_block_live_cooldown_or_daily_cap(tmp_path: Path):
    now = [1_797_847_200.0]  # 2026-12-21T10:00:00Z
    dry_engine, dry_kfp, db_path = _make_engine(
        tmp_path, dry_run=True, cooldown_s=86_400.0, max_runs_per_day=1, now_box=now
    )
    r_dry = dry_engine.handle_payload(
        _alert_payload(fingerprint="dry00001", starts_at="2026-12-21T10:00:00Z")
    )[0]
    assert r_dry.decision == "dry_run"
    assert dry_kfp.created == []

    # 60 seconds later on the same DB, a live engine must NOT be blocked by the dry-run row
    now[0] += 60.0
    live_kfp = _FakeKfpClient()
    live_engine = wt.RetrainTriggerEngine(
        state_store=wt.TriggerStateStore(db_path),
        kfp_client=live_kfp,
        pipeline_id="pipe-apcl-s3",
        pipeline_version_id="ver-pinned-001",
        fixed_parameters={"dataset": "kitti"},
        dataset="kitti",
        split="train",
        experiment="apcl/track-c/smoke-retrain-trigger",
        source="fixture",
        dry_run=False,
        cooldown_s=86_400.0,
        max_runs_per_day=1,
        clock=lambda: now[0],
        drift_run_lookup=lambda _ts: "unresolved",
    )
    r_live = live_engine.handle_payload(
        _alert_payload(fingerprint="live0001", starts_at="2026-12-21T10:01:00Z")
    )[0]
    assert r_live.decision == "triggered"
    assert len(live_kfp.created) == 1


def test_skip_decisions_do_not_burn_idempotency_key_and_keep_audit_rows(tmp_path: Path):
    now = [1_797_847_200.0]  # 2026-12-21T10:00:00Z
    kfp = _FakeKfpClient(active=True)
    engine, _, _ = _make_engine(
        tmp_path,
        dry_run=False,
        kfp=kfp,
        cooldown_s=3600.0,
        max_runs_per_day=1,
        now_box=now,
    )

    # 1. skipped_active_run must NOT burn idempotency key; once active run clears, same alert fires
    alert_a = _alert_payload(fingerprint="skip0001", starts_at="2026-12-21T10:00:00Z")
    r1 = engine.handle_payload(alert_a)[0]
    assert r1.decision == "skipped_active_run"
    assert r1.idempotency_key is not None
    assert engine.state_store.has_key(r1.idempotency_key) is False

    kfp.active = False
    r2 = engine.handle_payload(alert_a)[0]
    assert r2.decision == "triggered"
    assert engine.state_store.has_key(r1.idempotency_key) is True
    assert [a["decision"] for a in engine.state_store.audit_decisions(r1.idempotency_key)] == [
        "skipped_active_run",
        "submitting",
        "triggered",
    ]

    # 2. skipped_cooldown and skipped_daily_cap must NOT burn idempotency key for alert_b
    alert_b = _alert_payload(fingerprint="skip0002", starts_at="2026-12-21T10:30:00Z")
    now[0] += 1800.0  # 10:30:00Z -> within 1h cooldown
    rb1 = engine.handle_payload(alert_b)[0]
    assert rb1.decision == "skipped_cooldown"
    assert rb1.idempotency_key is not None
    assert engine.state_store.has_key(rb1.idempotency_key) is False

    now[0] += 5400.0  # 12:00:00Z -> past 1h cooldown, same UTC day -> daily cap
    rb2 = engine.handle_payload(alert_b)[0]
    assert rb2.decision == "skipped_daily_cap"
    assert engine.state_store.has_key(rb1.idempotency_key) is False

    now[0] += 86_400.0  # 2026-12-22T12:00:00Z -> next UTC day, still within 7d of startsAt
    rb3 = engine.handle_payload(alert_b)[0]
    assert rb3.decision == "triggered"
    assert engine.state_store.has_key(rb1.idempotency_key) is True
    assert [a["decision"] for a in engine.state_store.audit_decisions(rb1.idempotency_key)] == [
        "skipped_cooldown",
        "skipped_daily_cap",
        "submitting",
        "triggered",
    ]
    assert len(kfp.created) == 2


def test_crash_window_submitting_row_and_startup_reconciliation(
    tmp_path: Path, monkeypatch, caplog
):
    engine, kfp, db_path = _make_engine(tmp_path, dry_run=False)

    def _fail_record(**_kwargs: Any) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(engine.state_store, "complete_submission", _fail_record)

    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with caplog.at_level(logging.ERROR, logger=wt.logger.name):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                body = json.dumps(_alert_payload()).encode()
                conn.request(
                    "POST",
                    "/webhook/retrain",
                    body=body,
                    headers={"Content-Type": "application/json", **AUTH},
                )
                resp = conn.getresponse()
                status = resp.status
                data = json.loads(resp.read().decode())
            finally:
                conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

    # Caller gets 200 success (no Alertmanager retry storm) and ERROR log captures kfp_run_id
    assert status == 200
    assert data["results"][0]["decision"] == "triggered"
    assert data["results"][0]["kfp_run_id"] == "kfp-run-1"
    assert len(kfp.created) == 1
    assert any(
        rec.levelno == logging.ERROR and "kfp-run-1" in rec.getMessage() for rec in caplog.records
    )
    key = data["results"][0]["idempotency_key"]
    assert engine.state_store.has_key(key) is True

    # On restart, startup reconciliation logs leftover 'submitting' row and blocks duplicates
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger=wt.logger.name):
        restarted_store = wt.TriggerStateStore(db_path)
    assert any(
        rec.levelno == logging.ERROR and "submitting" in rec.getMessage() and key in rec.getMessage()
        for rec in caplog.records
    )
    kfp2 = kfp  # the same KFP: it holds the run created before the crash
    restarted_engine = wt.RetrainTriggerEngine(
        state_store=restarted_store,
        kfp_client=kfp2,
        pipeline_id="pipe-apcl-s3",
        pipeline_version_id="ver-pinned-001",
        fixed_parameters={"dataset": "kitti"},
        dataset="kitti",
        split="train",
        experiment="apcl/track-c/smoke-retrain-trigger",
        source="fixture",
        dry_run=False,
        clock=lambda: 1_797_847_300.0,
        drift_run_lookup=lambda _ts: "unresolved",
    )
    assert restarted_engine.reconcile() == {key: "triggered"}
    r_dup = restarted_engine.handle_payload(_alert_payload())[0]
    assert r_dup.decision == "skipped_duplicate"
    assert len(kfp.created) == 1
    audit = restarted_store.audit_decisions(key)
    assert [a["decision"] for a in audit] == ["submitting", "triggered"]
    assert audit[-1]["kfp_run_id"] == "kfp-run-1"


def test_kfp_http_client_disables_proxy_refuses_redirects_and_caps_response(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    state: dict[str, Any] = {"mode": "ok", "evil_hits": 0}

    class StubHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, body: bytes, extra_headers: dict[str, str] | None = None):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/evil":
                state["evil_hits"] += 1
                self._send_bytes(200, b"{}")
                return
            if state["mode"] == "redirect":
                self._send_bytes(
                    302, b"", {"Location": f"http://127.0.0.1:{self.server.server_port}/evil"}
                )
                return
            if self.path == "/apis/v2beta1/healthz":
                self._send_bytes(200, b'{"apiServerReady": true}')
                return
            if state["mode"] == "oversize":
                self._send_bytes(200, b" " * (wt.MAX_KFP_RESPONSE_BYTES + 64))
                return
            self._send_bytes(200, b'{"runs": []}')

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), StubHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Unreachable proxy in env must be ignored by ProxyHandler({})
        monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:9999")
        monkeypatch.setenv("http_proxy", "http://192.0.2.1:9999")
        client = wt.KfpHttpClient(f"http://127.0.0.1:{port}", timeout_s=3.0)
        assert client.has_active_run() is False

        # Redirect must raise HTTPError without following Location
        state["mode"] = "redirect"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            client.healthz()
        assert exc_info.value.code == 302
        exc_info.value.close()
        assert state["evil_hits"] == 0

        # Response > 1 MiB must raise ValueError
        state["mode"] = "oversize"
        with pytest.raises(ValueError, match="exceeded"):
            client.has_active_run()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_alert_amplification_cap_and_no_mlflow_on_duplicate_or_cooldown(tmp_path: Path):
    lookup_calls = [0]

    def counting_lookup(_ts: float) -> str:
        lookup_calls[0] += 1
        return "d" * 32

    now = [1_797_847_200.0]
    engine, kfp, _ = _make_engine(
        tmp_path,
        dry_run=False,
        cooldown_s=3600.0,
        max_runs_per_day=5,
        now_box=now,
        drift_lookup=counting_lookup,
    )

    # HTTP rejects payloads with > 50 alerts with 400
    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        big_payload = {
            "status": "firing",
            "alerts": [
                _alert_payload(fingerprint=f"amp{i:04d}")["alerts"][0]
                for i in range(wt.MAX_ALERTS_PER_PAYLOAD + 1)
            ],
        }
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/webhook/retrain",
                body=json.dumps(big_payload).encode(),
                headers={"Content-Type": "application/json", **AUTH},
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
    assert lookup_calls[0] == 0

    # First live alert triggers -> 1 drift lookup, 1 MLflow run
    alert1 = _alert_payload(fingerprint="amp0001", starts_at="2026-12-21T10:00:00Z")
    r1 = engine.handle_payload(alert1)[0]
    assert r1.decision == "triggered"
    assert lookup_calls[0] == 1
    exp = mlflow.get_experiment_by_name(engine.experiment)
    assert exp is not None
    runs_after_1 = mlflow.search_runs(experiment_ids=[exp.experiment_id], output_format="list")
    assert len(runs_after_1) == 1

    # Duplicate alert -> NO drift lookup, NO new MLflow run
    r_dup = engine.handle_payload(alert1)[0]
    assert r_dup.decision == "skipped_duplicate"
    assert r_dup.mlflow_run_id is None
    assert lookup_calls[0] == 1
    assert len(mlflow.search_runs(experiment_ids=[exp.experiment_id], output_format="list")) == 1

    # New alert during cooldown -> cooldown checked BEFORE drift lookup
    now[0] += 600.0
    alert2 = _alert_payload(fingerprint="amp0002", starts_at="2026-12-21T10:10:00Z")
    r_cd = engine.handle_payload(alert2)[0]
    assert r_cd.decision == "skipped_cooldown"
    assert lookup_calls[0] == 1
    assert len(kfp.created) == 1


def test_leakage_generic_reasons_truncated_mlflow_reason_healthz_and_canonical_starts_at(
    tmp_path: Path,
):
    secret_exc = "SECRET_TOKEN_" + "x" * 700
    kfp = _FakeKfpClient(fail_create=secret_exc)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            # GET /healthz must not expose dry_run
            conn.request("GET", "/healthz")
            h_resp = conn.getresponse()
            health = json.loads(h_resp.read().decode())
            assert h_resp.status == 200
            assert health == {"status": "ok"}
            assert "dry_run" not in health

            # POST with failing KFP and non-UTC startsAt
            payload = _alert_payload(starts_at="2026-12-21T17:00:00.123456789+07:00")
            conn.request(
                "POST",
                "/webhook/retrain",
                body=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", **AUTH},
            )
            p_resp = conn.getresponse()
            body_text = p_resp.read().decode()
            assert p_resp.status == 502
            assert "SECRET_TOKEN" not in body_text
            res = json.loads(body_text)["results"][0]
            assert res["decision"] == "error_kfp_submit"
            assert res["reason"] == "KFP submission failed"
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

    run = mlflow.get_run(res["mlflow_run_id"])
    assert len(run.data.params["reason"]) == wt.MAX_MLFLOW_PARAM_LEN
    assert run.data.params["reason"].startswith("SECRET_TOKEN_")
    assert run.data.params["alert_starts_at"] == "2026-12-21T10:00:00.123456+00:00"


def test_main_sets_umask_077_and_creates_state_dir_0700(tmp_path: Path, monkeypatch):
    old_umask = os.umask(0o022)
    captured_umask: list[int] = []

    class _DummyServer:
        def serve_forever(self) -> None:
            cur = os.umask(0o077)
            os.umask(cur)
            captured_umask.append(cur)

        def server_close(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    try:
        monkeypatch.setattr(wt, "make_server", lambda _h, _p, _e, **_kw: _DummyServer())
        monkeypatch.setattr(wt.signal, "signal", lambda *_a, **_kw: None)
        db_path = tmp_path / "nested" / "state_dir" / "state.db"
        rc = wt.main(
            [
                "--state-db",
                str(db_path),
                "--pipeline-id",
                "pipe-1",
                "--pipeline-version-id",
                "ver-1",
                "--dataset",
                "kitti",
                "--split",
                "train",
                "--experiment",
                "apcl/track-c/smoke-retrain-trigger",
                "--source",
                "fixture",
                "--mlflow-uri",
                "http://127.0.0.1:5000",
            ]
        )
        assert rc == 0
        assert captured_umask == [0o077]
        assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.parent.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


# --------------------------------------------------------------------------- T-10 hardening

TOKEN = "t" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _post(port: int, body: bytes, headers: dict[str, str]) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/webhook/retrain", body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode()
    finally:
        conn.close()


def test_auth_header_required_when_token_set(tmp_path: Path):
    engine, _, _ = _make_engine(tmp_path)
    srv = wt.make_server("127.0.0.1", 0, engine, auth_token=TOKEN)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        body = json.dumps(_alert_payload()).encode()
        ctype = {"Content-Type": "application/json"}
        assert _post(port, body, ctype)[0] == 401
        assert _post(port, body, {**ctype, "Authorization": "Bearer wrong"})[0] == 401
        assert _post(port, body, {**ctype, "Authorization": TOKEN})[0] == 401  # no scheme
        status, text = _post(port, body, {**ctype, "Authorization": f"Bearer {TOKEN}"})
        assert status == 200 and json.loads(text)["results"][0]["decision"] == "dry_run"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/healthz")
        assert conn.getresponse().status == 200  # liveness stays open
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
    # rejected requests never reached the engine
    assert [a["decision"] for a in engine.state_store.audit_decisions()] == ["dry_run"]


def test_load_auth_token_checks_mode_and_length(tmp_path: Path):
    f = tmp_path / "token"
    f.write_text(TOKEN + "\n")
    f.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        wt.load_auth_token(f)
    f.chmod(0o600)
    assert wt.load_auth_token(f) == TOKEN
    f.write_text("short")
    with pytest.raises(ValueError, match=">= 32"):
        wt.load_auth_token(f)


def test_cli_live_requires_auth_token_file(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    base = ["--state-db", str(tmp_path / "s.db"), "--pipeline-id", "p", "--pipeline-version-id",
            "v", "--dataset", "kitti", "--split", "train", "--mlflow-uri", "http://127.0.0.1:5000"]
    with pytest.raises(SystemExit) as e:
        wt.parse_args([*base, "--live"])
    assert e.value.code == 2 and "--auth-token-file" in capsys.readouterr().err
    tok = tmp_path / "token"
    tok.write_text(TOKEN)
    tok.chmod(0o600)
    args = wt.parse_args([*base, "--live", "--auth-token-file", str(tok)])
    assert args.auth_token == TOKEN and args.dry_run is False


def test_uncertain_create_keeps_guard_and_retry_reconciles_existing_run(tmp_path: Path):
    kfp = _FakeKfpClient(uncertain_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    r1 = engine.handle_payload(_alert_payload())[0]
    assert r1.decision == "error_kfp_submit_uncertain"
    key = r1.idempotency_key
    assert engine.state_store.key_decision(key) == "submitting"
    # M2: the live accepted_runs row was written with the guard -> cooldown/cap already hold
    assert engine.state_store.last_accepted_at() is not None
    assert engine.state_store.count_accepted_on_day("2026-12-21") == 1
    # Alertmanager retries: reconciliation finds the run KFP did create -> no second submit
    kfp.uncertain_create = False
    r2 = engine.handle_payload(_alert_payload())[0]
    assert r2.decision == "skipped_duplicate"
    assert len(kfp.created) == 1
    assert engine.state_store.key_decision(key) == "triggered"
    assert engine.state_store.count_accepted_on_day("2026-12-21") == 1
    assert kfp.created[0]["run_name"] == wt.run_name_for(key)


def test_uncertain_create_without_run_is_cleared_and_resubmitted(tmp_path: Path):
    now = [1_797_847_300.0]
    kfp = _FakeKfpClient(uncertain_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp, cooldown_s=0.0, now_box=now)
    key = engine.handle_payload(_alert_payload())[0].idempotency_key
    kfp.created.clear()  # KFP never stored the run
    kfp.uncertain_create = False
    # a young guard is kept even though KFP lists no run (the POST may still land)
    now[0] += wt.RECONCILE_MIN_AGE_S - 1
    assert engine.handle_payload(_alert_payload())[0].decision == "skipped_duplicate"
    assert kfp.created == []
    now[0] += 2
    r2 = engine.handle_payload(_alert_payload())[0]
    assert r2.decision == "triggered" and len(kfp.created) == 1
    decisions = [a["decision"] for a in engine.state_store.audit_decisions(key)]
    assert decisions == ["submitting", "error_kfp_submit_uncertain", "reconciled_not_found",
                         "submitting", "triggered"]
    assert engine.state_store.count_accepted_on_day("2026-12-21") == 1


def test_reconcile_keeps_guard_when_kfp_unreachable(tmp_path: Path):
    kfp = _FakeKfpClient(uncertain_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    key = engine.handle_payload(_alert_payload())[0].idempotency_key
    kfp.uncertain_create, kfp.fail_find = False, True
    assert engine.reconcile() == {key: "unknown"}
    assert engine.handle_payload(_alert_payload())[0].decision == "skipped_duplicate"
    assert len(kfp.created) == 1


def test_definite_refusal_clears_guard_and_accepted_row(tmp_path: Path):
    kfp = _FakeKfpClient(fail_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp)
    r = engine.handle_payload(_alert_payload())[0]
    assert r.decision == "error_kfp_submit"
    assert engine.state_store.key_decision(r.idempotency_key) is None
    assert engine.state_store.last_accepted_at() is None


def test_dry_run_keys_do_not_block_live_engine(tmp_path: Path):
    dry, _, db = _make_engine(tmp_path, dry_run=True)
    assert dry.handle_payload(_alert_payload())[0].decision == "dry_run"
    assert dry.handle_payload(_alert_payload())[0].decision == "skipped_duplicate"
    live, kfp, _ = _make_engine(tmp_path, dry_run=False)  # same state DB
    assert live.handle_payload(_alert_payload())[0].decision == "triggered"
    assert len(kfp.created) == 1


def test_repeated_skip_is_recorded_once(tmp_path: Path):
    now = [1_797_847_200.0]
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False, cooldown_s=3600.0, max_runs_per_day=5,
                                  now_box=now)
    assert engine.handle_payload(_alert_payload(fingerprint="first001"))[0].decision == "triggered"
    alert = _alert_payload(fingerprint="again001", starts_at="2026-12-21T10:05:00Z")
    now[0] += 300.0
    r1 = engine.handle_payload(alert)[0]
    now[0] += 300.0
    r2 = engine.handle_payload(alert)[0]  # Alertmanager repeat
    assert r1.decision == r2.decision == "skipped_cooldown"
    assert r1.mlflow_run_id is not None and r2.mlflow_run_id is None
    assert [a["decision"] for a in engine.state_store.audit_decisions(r1.idempotency_key)] == [
        "skipped_cooldown"]
    assert engine.state_store.audit_decisions(r1.idempotency_key)[0]["mlflow_run_id"] == (
        r1.mlflow_run_id)


def test_kfp_unavailable_is_audited(tmp_path: Path):
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=_FakeKfpClient(fail_active=True))
    r = engine.handle_payload(_alert_payload())[0]
    assert r.decision == "error_kfp_unavailable"
    assert [a["decision"] for a in engine.state_store.audit_decisions()] == [
        "error_kfp_unavailable"]


def test_mlflow_logging_happens_outside_the_engine_lock(tmp_path: Path, monkeypatch):
    engine, _, _ = _make_engine(tmp_path)
    held: list[bool] = []

    def spy(*_a, **_k):
        held.append(engine._lock.locked())
        return "run-x"

    monkeypatch.setattr(engine, "_log_decision", spy)
    r = engine.handle_payload(_alert_payload())[0]
    assert r.mlflow_run_id == "run-x" and held == [False]


def test_sqlite_connections_are_closed(tmp_path: Path, monkeypatch):
    opened: list[Any] = []
    real = wt.sqlite3.connect

    class _Tracked:
        def __init__(self, conn):
            self._c, self.closed = conn, False
            opened.append(self)

        def __getattr__(self, name):
            return getattr(self._c, name)

        def __enter__(self):
            return self._c.__enter__()

        def __exit__(self, *exc):
            return self._c.__exit__(*exc)

        def close(self):
            self.closed = True
            self._c.close()

    monkeypatch.setattr(wt.sqlite3, "connect", lambda *a, **k: _Tracked(real(*a, **k)))
    engine, _, _ = _make_engine(tmp_path)
    engine.handle_payload(_alert_payload())
    assert opened and all(c.closed for c in opened)


def test_existing_state_dir_is_tightened_and_home_refused(tmp_path: Path, monkeypatch):
    d = tmp_path / "state"
    d.mkdir(mode=0o755)
    d.chmod(0o755)
    wt.TriggerStateStore(d / "s.db")
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setattr(wt.Path, "home", staticmethod(lambda: home))
    with pytest.raises(ValueError, match="dedicated"):
        wt.TriggerStateStore(home / "s.db")


def _stub_kfp(handler_post_code: int | None = None, runs: list[dict] | None = None,
              health_code: int = 200):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: dict[str, Any] = {"queries": []}

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/apis/v2beta1/healthz":
                self._send(health_code, {})
            else:
                seen["queries"].append(self.path)
                self._send(200, {"runs": runs or []})

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            code = handler_post_code or 200
            self._send(code, {"run_id": "r-1"} if code == 200 else {"error": "x"})

        def log_message(self, *a: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.mark.parametrize("code, definite", [
    (400, True), (422, True), (429, True), (408, False), (409, False), (500, False), (503, False)])
def test_kfp_http_client_classifies_create_run_failures(code, definite):
    srv, _ = _stub_kfp(handler_post_code=code)
    try:
        client = wt.KfpHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        with pytest.raises(Exception) as e:
            client.create_run(pipeline_id="p", pipeline_version_id="v", run_name="n",
                              parameters={})
        assert isinstance(e.value, wt.KfpNotSubmittedError) is definite
    finally:
        srv.shutdown()
        srv.server_close()


def test_kfp_http_client_health_failure_and_refused_connection_are_definite():
    srv, _ = _stub_kfp(health_code=503)
    try:
        client = wt.KfpHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        with pytest.raises(wt.KfpNotSubmittedError):
            client.create_run(pipeline_id="p", pipeline_version_id="v", run_name="n",
                              parameters={})
    finally:
        srv.shutdown()
        srv.server_close()
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here
    with pytest.raises(wt.KfpNotSubmittedError):
        wt.KfpHttpClient(f"http://127.0.0.1:{port}").create_run(
            pipeline_id="p", pipeline_version_id="v", run_name="n", parameters={})


def test_kfp_http_client_find_run_by_name_filters_and_rechecks():
    import urllib.parse as up

    srv, seen = _stub_kfp(runs=[{"display_name": "other", "run_id": "x"},
                                {"display_name": "apcl-retrain-abc", "run_id": "r-9"}])
    try:
        client = wt.KfpHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        assert client.find_run_by_name("apcl-retrain-abc") == "r-9"
        assert client.find_run_by_name("missing") is None
        flt = json.loads(up.parse_qs(up.urlparse(seen["queries"][0]).query)["filter"][0])
        assert flt["predicates"][0] == {"key": "display_name", "operation": "EQUALS",
                                        "string_value": "apcl-retrain-abc"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_relative_state_db_never_chmods_a_shared_dir(tmp_path: Path, monkeypatch):
    shared = tmp_path / "repo"
    shared.mkdir()
    shared.chmod(0o755)
    (shared / "README.md").write_text("x")
    monkeypatch.chdir(shared)
    with pytest.raises(ValueError, match="not dedicated"):
        wt.TriggerStateStore(Path("state.db"))
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755


def test_make_server_rejects_short_or_empty_token(tmp_path: Path):
    engine, _, _ = _make_engine(tmp_path)
    for bad in ("", "short"):
        with pytest.raises(ValueError, match=">= 32"):
            wt.make_server("127.0.0.1", 0, engine, auth_token=bad)


def test_kfp_errors_are_logged_once_per_interval(tmp_path: Path):
    now = [1_797_847_300.0]
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=_FakeKfpClient(fail_active=True),
                                now_box=now)
    results = []
    for step in (0.0, 60.0, wt.ERROR_LOG_INTERVAL_S):
        now[0] += step
        results.append(engine.handle_payload(_alert_payload())[0])
    assert [r.decision for r in results] == ["error_kfp_unavailable"] * 3
    assert [r.mlflow_run_id is not None for r in results] == [True, False, True]
    assert len(engine.state_store.audit_decisions()) == 2


def test_find_run_by_name_pages_when_filter_is_ignored():
    import urllib.parse as up
    from http.server import BaseHTTPRequestHandler, HTTPServer

    pages = {"": ({"display_name": "a", "run_id": "1"}, "p2"),
             "p2": ({"display_name": "apcl-retrain-x", "run_id": "r-2"}, "")}

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            tok = up.parse_qs(up.urlparse(self.path).query).get("page_token", [""])[0]
            run, nxt = pages[tok]  # ignores the filter, like a KFP without filter support
            raw = json.dumps({"runs": [run], "next_page_token": nxt}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = wt.KfpHttpClient(f"http://127.0.0.1:{srv.server_address[1]}")
        assert client.find_run_by_name("apcl-retrain-x") == "r-2"
        assert client.find_run_by_name("missing") is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_concurrent_identical_alerts_submit_once(tmp_path: Path):
    engine, kfp, _ = _make_engine(tmp_path, dry_run=False)
    barrier = threading.Barrier(4)
    out: list[str] = []

    def worker() -> None:
        barrier.wait()
        out.append(engine.handle_payload(_alert_payload())[0].decision)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(out) == ["skipped_duplicate"] * 3 + ["triggered"]
    assert len(kfp.created) == 1


def test_stale_guard_of_another_key_does_not_wedge_cooldown(tmp_path: Path):
    now = [1_797_847_300.0]
    kfp = _FakeKfpClient(uncertain_create=True)
    engine, _, _ = _make_engine(tmp_path, dry_run=False, kfp=kfp, cooldown_s=3600.0,
                                max_runs_per_day=5, now_box=now)
    a = engine.handle_payload(_alert_payload(fingerprint="wedge001"))[0]
    assert a.decision == "error_kfp_submit_uncertain"
    kfp.created.clear()  # KFP never stored it; alert A is never retried
    kfp.uncertain_create = False
    now[0] += wt.RECONCILE_MIN_AGE_S + 1
    b = engine.handle_payload(_alert_payload(fingerprint="wedge002",
                                             starts_at="2026-12-21T10:05:00Z"))[0]
    assert b.decision == "triggered"  # A's guard and accepted row were reconciled away
    assert engine.state_store.key_decision(a.idempotency_key) is None


def test_make_server_requires_token_for_live_engine(tmp_path: Path):
    engine, _, _ = _make_engine(tmp_path, dry_run=False)
    with pytest.raises(ValueError, match="live engine requires auth_token"):
        wt.make_server("127.0.0.1", 0, engine)
    with pytest.raises(ValueError, match="printable ASCII"):
        wt.make_server("127.0.0.1", 0, engine, auth_token="x" * 31 + " y")


def test_token_file_rejects_symlink_and_fifo(tmp_path: Path):
    real = tmp_path / "real"
    real.write_text(TOKEN)
    real.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(OSError):
        wt.load_auth_token(link)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(ValueError, match="regular file"):
        wt.load_auth_token(fifo)


def test_dry_run_skip_audit_does_not_hide_live_skip(tmp_path: Path):
    now = [1_797_847_300.0]
    dry, _, _ = _make_engine(tmp_path, dry_run=True, kfp=_FakeKfpClient(active=True), now_box=now)
    assert dry.handle_payload(_alert_payload())[0].decision == "skipped_active_run"
    live, _, _ = _make_engine(tmp_path, dry_run=False, kfp=_FakeKfpClient(active=True),
                              now_box=now)
    r = live.handle_payload(_alert_payload())[0]
    assert r.decision == "skipped_active_run" and r.mlflow_run_id is not None
