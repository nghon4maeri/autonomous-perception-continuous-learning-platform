"""Alertmanager -> KFP retrain webhook trigger (task 3.12, the design notes / C6).

Runs on the host bound to loopback (same hardening pattern as ``scripts/alert_webhook_receiver.py``)
and talks to Kubeflow Pipelines v2 over a local ``kubectl port-forward`` (loopback only).

Security & policy invariants:
- Single-instance only (``threading.Lock`` is per process). On a laptop this trigger is NOT a
  full security enforcement boundary because ``kubectl port-forward`` is reachable by any local
  process; start port-forward on demand with ``--address 127.0.0.1``, and require a shared-secret
  authorization header (Alertmanager ``http_config.authorization`` with ``credentials_file``)
  before enabling ``--live``.
- The trigger is pinned at startup to ONE ``(pipeline_id, pipeline_version_id)`` and a fixed
  parameter dictionary. Alert labels are treated as untrusted data and NEVER override pipeline
  identity or training parameters.
- Accepts only ``POST /webhook/retrain`` with at most 50 alerts per payload,
  ``alertname=APCLInputDrift``, ``service=drift-monitor``, ``status=firing``, valid
  ``fingerprint``, ``startsAt`` (RFC3339 within ``[now - 7d, now + 1h]``), and ``column``
  (lowercase identifier).
- Persistent SQLite state (dir mode 0700, file mode 0600, process ``umask(0o077)``) enforces:
  1. idempotency on ``fingerprint:<canonical_startsAt>`` across restarts (only ``triggered``,
     ``dry_run``, and in-flight ``submitting`` block retries; skip decisions are audited without
     burning the key),
  2. skip without queueing if a KFP run is active (logged to MLflow),
  3. cooldown (default 24 h) and daily cap (default 1 run / UTC day) counting live runs only
     (``dry_run = 0``),
  4. crash-safe two-phase submission (``submitting`` row before ``create_run``, startup
     reconciliation).
- ``dry_run=True`` by default: records every decision in MLflow (``apcl/track-c/retrain-trigger``)
  without submitting any KFP run until ``--live`` is explicitly enabled after C8 sensitivity study.
- Provenance: looks up the latest confirmed ``state=drift`` run in MLflow only after local
  idempotency/cooldown/daily-cap/active checks pass; falls back to ``"unresolved"`` if unavailable.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import re
import signal
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

EXPERIMENT = "apcl/track-c/retrain-trigger"
DRIFT_EXPERIMENT = "apcl/track-c/kitti-drift-demo"
WEBHOOK_PATH = "/webhook/retrain"
MAX_BODY = 1 << 20  # 1 MiB
MAX_KFP_RESPONSE_BYTES = 1 << 20  # 1 MiB
MAX_ALERTS_PER_PAYLOAD = 50
MAX_ALERT_AGE_S = 7 * 86_400.0
MAX_ALERT_FUTURE_S = 3600.0
MAX_MLFLOW_PARAM_LEN = 500
REQUEST_TIMEOUT_S = 10.0
DEFAULT_COOLDOWN_S = 86_400.0
DEFAULT_MAX_RUNS_PER_DAY = 1
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_FINGERPRINT_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_COLUMN_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PROFILE_RE = re.compile(r"[A-Za-z0-9._-]{1,40}")
_FRAC_RE = re.compile(r"(\.\d{6})\d+")
_ACTIVE_KFP_STATES = frozenset({"PENDING", "RUNNING"})
_TERMINAL_DECISIONS = frozenset({"triggered", "dry_run"})


class PayloadTooManyAlertsError(ValueError):
    """Raised when an incoming Alertmanager payload exceeds ``MAX_ALERTS_PER_PAYLOAD``."""


class KfpClient(Protocol):
    def has_active_run(self) -> bool: ...

    def create_run(
        self,
        *,
        pipeline_id: str,
        pipeline_version_id: str,
        run_name: str,
        parameters: dict[str, Any],
    ) -> str: ...


@dataclass(frozen=True)
class ParsedDriftAlert:
    fingerprint: str
    starts_at: str
    starts_at_ts: float
    column: str
    profile: str | None = None

    @property
    def canonical_starts_at(self) -> str:
        return datetime.fromtimestamp(self.starts_at_ts, UTC).isoformat()

    @property
    def idempotency_key(self) -> str:
        return f"{self.fingerprint}:{self.canonical_starts_at}"


@dataclass(frozen=True)
class TriggerResult:
    decision: str
    idempotency_key: str | None = None
    kfp_run_id: str | None = None
    mlflow_run_id: str | None = None
    drift_report_run_id: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_loopback_host(host: str) -> bool:
    stripped = host.strip("[]").lower()
    if stripped == "localhost":
        return True
    try:
        return ipaddress.ip_address(stripped).is_loopback
    except ValueError:
        return False


def parse_rfc3339(value: str) -> float:
    """Parse RFC3339 timestamp (including >6 fractional digits) to UTC Unix epoch seconds."""
    if not isinstance(value, str) or not value:
        raise ValueError("empty timestamp")
    normalized = _FRAC_RE.sub(r"\1", value.strip())
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp missing timezone offset: {value!r}")
    return dt.astimezone(UTC).timestamp()


def parse_drift_alert(alert: Any, *, now: float | None = None) -> ParsedDriftAlert | None:
    """Validate one Alertmanager alert object; return None if irrelevant or malformed."""
    if not isinstance(alert, dict):
        return None
    if alert.get("status") != "firing":
        return None
    labels = alert.get("labels")
    if not isinstance(labels, dict):
        return None
    if labels.get("alertname") != "APCLInputDrift":
        return None
    if labels.get("service") != "drift-monitor":
        return None
    fp = alert.get("fingerprint")
    if not isinstance(fp, str) or not _FINGERPRINT_RE.fullmatch(fp):
        return None
    starts_at = alert.get("startsAt")
    if not isinstance(starts_at, str):
        return None
    try:
        starts_ts = parse_rfc3339(starts_at)
    except (ValueError, OverflowError, OSError):
        return None
    ref_now = time.time() if now is None else now
    if not (ref_now - MAX_ALERT_AGE_S <= starts_ts <= ref_now + MAX_ALERT_FUTURE_S):
        return None
    try:
        canonical_starts_at = datetime.fromtimestamp(starts_ts, UTC).isoformat()
    except (ValueError, OverflowError, OSError):
        return None
    col = labels.get("column")
    if not isinstance(col, str) or not _COLUMN_RE.fullmatch(col):
        return None
    profile = labels.get("profile")
    if profile is not None and (not isinstance(profile, str) or not _PROFILE_RE.fullmatch(profile)):
        return None
    return ParsedDriftAlert(
        fingerprint=fp,
        starts_at=canonical_starts_at,
        starts_at_ts=starts_ts,
        column=col,
        profile=profile,
    )


class TriggerStateStore:
    """Persistent SQLite store (dir 0700, file 0600) for idempotency, cooldown, and daily cap."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_keys (
                    idempotency_key TEXT PRIMARY KEY,
                    seen_at REAL NOT NULL,
                    decision TEXT NOT NULL,
                    kfp_run_id TEXT,
                    mlflow_run_id TEXT
                );
                CREATE TABLE IF NOT EXISTS accepted_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    triggered_at REAL NOT NULL,
                    utc_day TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    kfp_run_id TEXT,
                    dry_run INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS decision_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at REAL NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    kfp_run_id TEXT,
                    mlflow_run_id TEXT,
                    dry_run INTEGER NOT NULL
                );
                """
            )
        self.db_path.chmod(0o600)
        self.reconcile_submitting()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def reconcile_submitting(self) -> list[str]:
        """Log and return any leftover 'submitting' keys from a prior crash.

        Leftover rows remain in ``seen_keys`` so ``has_key()`` blocks duplicate
        submissions until an operator verifies KFP state.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT idempotency_key, seen_at FROM seen_keys "
                "WHERE decision = 'submitting' ORDER BY seen_at ASC"
            ).fetchall()
        keys: list[str] = []
        for key, seen_at in rows:
            key_str = str(key)
            keys.append(key_str)
            logger.error(
                "Startup reconciliation found leftover 'submitting' row for key=%s "
                "(started_at=%.3f); blocking new submissions for this key",
                key_str,
                float(seen_at),
            )
        return keys

    def has_key(self, idempotency_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM seen_keys WHERE idempotency_key = ? "
                "AND decision IN ('triggered', 'dry_run', 'submitting')",
                (idempotency_key,),
            ).fetchone()
            return row is not None

    def last_accepted_at(self) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(triggered_at) FROM accepted_runs WHERE dry_run = 0"
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else None

    def count_accepted_on_day(self, utc_day: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM accepted_runs WHERE utc_day = ? AND dry_run = 0",
                (utc_day,),
            ).fetchone()
            return int(row[0]) if row else 0

    def begin_submission(self, *, idempotency_key: str, now: float) -> None:
        """Persist an in-flight 'submitting' row before calling KFP ``create_run``."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO seen_keys
                    (idempotency_key, seen_at, decision, kfp_run_id, mlflow_run_id)
                VALUES (?, ?, 'submitting', NULL, NULL)
                """,
                (idempotency_key, now),
            )

    def clear_submission(self, *, idempotency_key: str) -> None:
        """Clear a 'submitting' row when KFP ``create_run`` fails before acceptance."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM seen_keys WHERE idempotency_key = ? AND decision = 'submitting'",
                (idempotency_key,),
            )

    def record_decision(
        self,
        *,
        idempotency_key: str,
        now: float,
        decision: str,
        kfp_run_id: str | None,
        mlflow_run_id: str | None,
        accepted: bool,
        dry_run: bool,
    ) -> None:
        utc_day = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_audit
                    (recorded_at, idempotency_key, decision, kfp_run_id, mlflow_run_id, dry_run)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, idempotency_key, decision, kfp_run_id, mlflow_run_id, int(dry_run)),
            )
            if decision in _TERMINAL_DECISIONS:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO seen_keys
                        (idempotency_key, seen_at, decision, kfp_run_id, mlflow_run_id)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (idempotency_key, now, decision, kfp_run_id, mlflow_run_id),
                )
            if accepted:
                conn.execute(
                    """
                    INSERT INTO accepted_runs
                        (triggered_at, utc_day, idempotency_key, kfp_run_id, dry_run)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (now, utc_day, idempotency_key, kfp_run_id, int(dry_run)),
                )

    def audit_decisions(self, idempotency_key: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if idempotency_key is None:
                rows = conn.execute(
                    "SELECT recorded_at, idempotency_key, decision, kfp_run_id, "
                    "mlflow_run_id, dry_run FROM decision_audit ORDER BY id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT recorded_at, idempotency_key, decision, kfp_run_id, "
                    "mlflow_run_id, dry_run FROM decision_audit "
                    "WHERE idempotency_key = ? ORDER BY id ASC",
                    (idempotency_key,),
                ).fetchall()
        return [
            {
                "recorded_at": float(r[0]),
                "idempotency_key": str(r[1]),
                "decision": str(r[2]),
                "kfp_run_id": r[3],
                "mlflow_run_id": r[4],
                "dry_run": bool(r[5]),
            }
            for r in rows
        ]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect refused ({code})", headers, fp
        )

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class KfpHttpClient:
    """Minimal loopback-only HTTP client for KFP v2beta1 over ``kubectl port-forward``."""

    def __init__(self, base_url: str, *, timeout_s: float = REQUEST_TIMEOUT_S) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid KFP URL: {base_url!r}")
        if not _is_loopback_host(parsed.hostname):
            raise ValueError(
                f"KFP URL must target a loopback port-forward (127.0.0.1/localhost), got {base_url!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            raw_bytes = resp.read(MAX_KFP_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_KFP_RESPONSE_BYTES:
                raise ValueError(f"KFP response exceeded {MAX_KFP_RESPONSE_BYTES} bytes")
            raw = raw_bytes.decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def healthz(self) -> None:
        self._request("GET", "/apis/v2beta1/healthz")

    def has_active_run(self) -> bool:
        self.healthz()
        data = self._request("GET", "/apis/v2beta1/runs?page_size=20&sort_by=created_at%20desc")
        runs = data.get("runs") or []
        return any(str(r.get("state", "")).upper() in _ACTIVE_KFP_STATES for r in runs)

    def create_run(
        self,
        *,
        pipeline_id: str,
        pipeline_version_id: str,
        run_name: str,
        parameters: dict[str, Any],
    ) -> str:
        self.healthz()
        payload = {
            "display_name": run_name,
            "pipeline_version_reference": {
                "pipeline_id": pipeline_id,
                "pipeline_version_id": pipeline_version_id,
            },
            "runtime_config": {"parameters": parameters},
        }
        resp = self._request("POST", "/apis/v2beta1/runs", body=payload)
        run_id = resp.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(f"KFP create_run returned no run_id: {resp!r}")
        return run_id


def resolve_drift_report_run_id(
    starts_at_ts: float,
    *,
    experiment: str = DRIFT_EXPERIMENT,
    lookback_s: float = 1800.0,
    forward_slack_s: float = 300.0,
) -> str:
    """Find the newest confirmed ``state=drift`` MLflow run near ``starts_at_ts``, else 'unresolved'."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        exp = client.get_experiment_by_name(experiment)
        if exp is None:
            return "unresolved"
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="params.state = 'drift'",
            order_by=["attributes.start_time DESC"],
            max_results=20,
        )
        lo_ms = int((starts_at_ts - lookback_s) * 1000)
        hi_ms = int((starts_at_ts + forward_slack_s) * 1000)
        for run in runs:
            start_ms = run.info.start_time
            if start_ms is not None and lo_ms <= start_ms <= hi_ms:
                return str(run.info.run_id)
    except Exception:
        logger.warning(
            "MLflow drift_report_run_id lookup failed; using 'unresolved'", exc_info=True
        )
    return "unresolved"


class RetrainTriggerEngine:
    """Thread-safe policy engine converting Alertmanager webhooks into pinned KFP runs."""

    def __init__(
        self,
        *,
        state_store: TriggerStateStore,
        kfp_client: KfpClient,
        pipeline_id: str,
        pipeline_version_id: str,
        fixed_parameters: dict[str, Any] | None = None,
        dataset: str = "kitti",
        split: str = "train",
        experiment: str = EXPERIMENT,
        source: str = "real",
        dry_run: bool = True,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        max_runs_per_day: int = DEFAULT_MAX_RUNS_PER_DAY,
        clock: Callable[[], float] = time.time,
        drift_run_lookup: Callable[[float], str] = resolve_drift_report_run_id,
    ) -> None:
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be >= 0")
        if max_runs_per_day < 1:
            raise ValueError("max_runs_per_day must be >= 1")
        if not pipeline_id or not pipeline_version_id:
            raise ValueError("pipeline_id and pipeline_version_id must be non-empty")
        self.state_store = state_store
        self.kfp_client = kfp_client
        self.pipeline_id = pipeline_id
        self.pipeline_version_id = pipeline_version_id
        self.fixed_parameters = dict(fixed_parameters or {})
        self.dataset = dataset
        self.split = split
        self.experiment = experiment
        self.source = source
        self.dry_run = dry_run
        self.cooldown_s = cooldown_s
        self.max_runs_per_day = max_runs_per_day
        self.clock = clock
        self.drift_run_lookup = drift_run_lookup
        self._lock = threading.Lock()

    def _log_decision(
        self,
        alert: ParsedDriftAlert,
        *,
        decision: str,
        drift_report_run_id: str,
        kfp_run_id: str | None,
        reason: str,
    ) -> str | None:
        try:
            import mlflow

            from src.platform.tracking.mlflow_helpers import start_apcl_run

            with start_apcl_run(
                self.experiment,
                f"trigger-{decision}-{alert.column}",
                track="C",
                dataset=self.dataset,
                split=self.split,
                source=self.source,
                tags={"retrain_trigger": "true", "decision": decision},
            ) as run:
                params = {
                    "decision": decision,
                    "dry_run": str(self.dry_run).lower(),
                    "idempotency_key": alert.idempotency_key,
                    "alert_fingerprint": alert.fingerprint,
                    "alert_starts_at": alert.canonical_starts_at,
                    "alert_column": alert.column,
                    "alert_profile": alert.profile or "",
                    "drift_report_run_id": drift_report_run_id,
                    "pipeline_id": self.pipeline_id,
                    "pipeline_version_id": self.pipeline_version_id,
                    "kfp_run_id": kfp_run_id or "",
                    "reason": reason[:MAX_MLFLOW_PARAM_LEN],
                }
                mlflow.log_params(params)
                return str(run.info.run_id)
        except Exception:
            logger.exception("failed to log trigger decision %s to MLflow", decision)
            return None

    def handle_alert(self, raw_alert: Any) -> TriggerResult:
        alert = parse_drift_alert(raw_alert, now=self.clock())
        if alert is None:
            return TriggerResult(
                decision="ignored", reason="not a valid firing APCLInputDrift alert"
            )

        with self._lock:
            now = self.clock()
            key = alert.idempotency_key

            if self.state_store.has_key(key):
                return TriggerResult(
                    decision="skipped_duplicate",
                    idempotency_key=key,
                    mlflow_run_id=None,
                    drift_report_run_id=None,
                    reason="duplicate alert",
                )

            last_ts = self.state_store.last_accepted_at()
            if last_ts is not None and (now - last_ts) < self.cooldown_s:
                detail = f"cooldown active ({now - last_ts:.0f}s < {self.cooldown_s:.0f}s)"
                mlflow_id = self._log_decision(
                    alert,
                    decision="skipped_cooldown",
                    drift_report_run_id="unresolved",
                    kfp_run_id=None,
                    reason=detail,
                )
                self.state_store.record_decision(
                    idempotency_key=key,
                    now=now,
                    decision="skipped_cooldown",
                    kfp_run_id=None,
                    mlflow_run_id=mlflow_id,
                    accepted=False,
                    dry_run=self.dry_run,
                )
                return TriggerResult(
                    decision="skipped_cooldown",
                    idempotency_key=key,
                    mlflow_run_id=mlflow_id,
                    drift_report_run_id=None,
                    reason="cooldown active",
                )

            utc_day = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
            day_count = self.state_store.count_accepted_on_day(utc_day)
            if day_count >= self.max_runs_per_day:
                detail = f"daily cap reached ({day_count}/{self.max_runs_per_day} on {utc_day})"
                mlflow_id = self._log_decision(
                    alert,
                    decision="skipped_daily_cap",
                    drift_report_run_id="unresolved",
                    kfp_run_id=None,
                    reason=detail,
                )
                self.state_store.record_decision(
                    idempotency_key=key,
                    now=now,
                    decision="skipped_daily_cap",
                    kfp_run_id=None,
                    mlflow_run_id=mlflow_id,
                    accepted=False,
                    dry_run=self.dry_run,
                )
                return TriggerResult(
                    decision="skipped_daily_cap",
                    idempotency_key=key,
                    mlflow_run_id=mlflow_id,
                    drift_report_run_id=None,
                    reason="daily cap reached",
                )

            try:
                active = self.kfp_client.has_active_run()
            except Exception as exc:
                if not self.dry_run:
                    logger.warning("KFP has_active_run failed for %s: %s", key, exc)
                    mlflow_id = self._log_decision(
                        alert,
                        decision="error_kfp_unavailable",
                        drift_report_run_id="unresolved",
                        kfp_run_id=None,
                        reason=str(exc),
                    )
                    return TriggerResult(
                        decision="error_kfp_unavailable",
                        idempotency_key=key,
                        mlflow_run_id=mlflow_id,
                        drift_report_run_id=None,
                        reason="KFP API unavailable",
                    )
                active = False

            if active:
                mlflow_id = self._log_decision(
                    alert,
                    decision="skipped_active_run",
                    drift_report_run_id="unresolved",
                    kfp_run_id=None,
                    reason="active KFP run in progress",
                )
                self.state_store.record_decision(
                    idempotency_key=key,
                    now=now,
                    decision="skipped_active_run",
                    kfp_run_id=None,
                    mlflow_run_id=mlflow_id,
                    accepted=False,
                    dry_run=self.dry_run,
                )
                return TriggerResult(
                    decision="skipped_active_run",
                    idempotency_key=key,
                    mlflow_run_id=mlflow_id,
                    drift_report_run_id=None,
                    reason="active KFP run in progress",
                )

            drift_run_id = self.drift_run_lookup(alert.starts_at_ts)

            if self.dry_run:
                mlflow_id = self._log_decision(
                    alert,
                    decision="dry_run",
                    drift_report_run_id=drift_run_id,
                    kfp_run_id=None,
                    reason="dry_run enabled; KFP submission suppressed",
                )
                self.state_store.record_decision(
                    idempotency_key=key,
                    now=now,
                    decision="dry_run",
                    kfp_run_id=None,
                    mlflow_run_id=mlflow_id,
                    accepted=True,
                    dry_run=True,
                )
                return TriggerResult(
                    decision="dry_run",
                    idempotency_key=key,
                    mlflow_run_id=mlflow_id,
                    drift_report_run_id=drift_run_id,
                    reason="submission suppressed",
                )

            self.state_store.begin_submission(idempotency_key=key, now=now)
            run_name = f"apcl-retrain-{utc_day}-{alert.fingerprint[:8]}"
            try:
                kfp_run_id = self.kfp_client.create_run(
                    pipeline_id=self.pipeline_id,
                    pipeline_version_id=self.pipeline_version_id,
                    run_name=run_name,
                    parameters=dict(self.fixed_parameters),
                )
            except Exception as exc:
                logger.exception("KFP create_run failed for %s", key)
                try:
                    self.state_store.clear_submission(idempotency_key=key)
                except Exception:
                    logger.error(
                        "Failed to clear 'submitting' row for %s after create_run error; "
                        "leaving lock in place",
                        key,
                        exc_info=True,
                    )
                mlflow_id = self._log_decision(
                    alert,
                    decision="error_kfp_submit",
                    drift_report_run_id=drift_run_id,
                    kfp_run_id=None,
                    reason=str(exc),
                )
                return TriggerResult(
                    decision="error_kfp_submit",
                    idempotency_key=key,
                    mlflow_run_id=mlflow_id,
                    drift_report_run_id=drift_run_id,
                    reason="KFP submission failed",
                )

            mlflow_id = self._log_decision(
                alert,
                decision="triggered",
                drift_report_run_id=drift_run_id,
                kfp_run_id=kfp_run_id,
                reason="submitted pinned KFP pipeline version",
            )
            try:
                self.state_store.record_decision(
                    idempotency_key=key,
                    now=now,
                    decision="triggered",
                    kfp_run_id=kfp_run_id,
                    mlflow_run_id=mlflow_id,
                    accepted=True,
                    dry_run=False,
                )
            except Exception:
                logger.error(
                    "KFP run %s was accepted for %s but record_decision failed; "
                    "leaving 'submitting' lock in place and returning success to prevent retry",
                    kfp_run_id,
                    key,
                    exc_info=True,
                )
            return TriggerResult(
                decision="triggered",
                idempotency_key=key,
                kfp_run_id=kfp_run_id,
                mlflow_run_id=mlflow_id,
                drift_report_run_id=drift_run_id,
                reason="submitted",
            )

    def handle_payload(self, payload: Any) -> list[TriggerResult]:
        if not isinstance(payload, dict):
            return [TriggerResult(decision="ignored", reason="invalid payload")]
        alerts = payload.get("alerts")
        if not isinstance(alerts, list):
            return [TriggerResult(decision="ignored", reason="invalid payload")]
        if len(alerts) > MAX_ALERTS_PER_PAYLOAD:
            raise PayloadTooManyAlertsError(
                f"payload contains {len(alerts)} alerts; max allowed is {MAX_ALERTS_PER_PAYLOAD}"
            )
        return [self.handle_alert(a) for a in alerts]


def make_server(
    host: str,
    port: int,
    engine: RetrainTriggerEngine,
) -> ThreadingHTTPServer:
    allowed_hosts = ALLOWED_HOSTS | {host.strip("[]").lower()}

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def _reply_json(self, code: int, obj: dict[str, Any]) -> None:
            body = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _host_allowed(self) -> bool:
            raw_host = self.headers.get("Host", "")
            name = raw_host.rsplit(":", 1)[0] if not raw_host.endswith("]") else raw_host
            return name.strip("[]").lower() in allowed_hosts

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._reply_json(421, {"error": "Host must be a loopback name"})
            elif self.path == "/healthz":
                self._reply_json(200, {"status": "ok"})
            else:
                self._reply_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._reply_json(421, {"error": "Host must be a loopback name"})
                return
            if self.path != WEBHOOK_PATH:
                self._reply_json(404, {"error": "not found"})
                return
            ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._reply_json(415, {"error": "Content-Type must be application/json"})
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or self.headers.get("Transfer-Encoding"):
                self._reply_json(411, {"error": "Content-Length required"})
                return
            try:
                length = int(raw_length)
            except ValueError:
                self._reply_json(400, {"error": "bad Content-Length"})
                return
            if length < 0 or length > MAX_BODY:
                self._reply_json(413, {"error": "body too large"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                self._reply_json(400, {"error": "body is not JSON"})
                return
            try:
                results = engine.handle_payload(payload)
            except PayloadTooManyAlertsError:
                self._reply_json(400, {"error": "too many alerts"})
                return
            except Exception:
                logger.exception("unhandled error processing webhook payload")
                self._reply_json(500, {"error": "internal"})
                return
            has_kfp_error = any(r.decision.startswith("error_") for r in results)
            status = 502 if has_kfp_error else 200
            self._reply_json(status, {"results": [r.to_dict() for r in results]})

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug(fmt, *args)

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        daemon_threads = True

    return Server((host, port), Handler)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Alertmanager -> KFP retrain webhook trigger (S3)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9096)
    p.add_argument("--state-db", type=Path, required=True, help="SQLite state DB path (mode 0600)")
    p.add_argument(
        "--kfp-url",
        default="http://127.0.0.1:8888",
        help="loopback KFP API URL (via kubectl port-forward)",
    )
    p.add_argument("--pipeline-id", required=True, help="pinned KFP pipeline ID")
    p.add_argument("--pipeline-version-id", required=True, help="pinned KFP pipeline version ID")
    p.add_argument(
        "--fixed-params-json",
        default="{}",
        help="JSON object of fixed KFP parameters (alert labels never override these)",
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument("--drift-experiment", default=DRIFT_EXPERIMENT)
    p.add_argument(
        "--source",
        default="real",
        choices=["real", "carla", "fixture"],
        help="MLflow source tag (fixture only in apcl/<track>/smoke-*)",
    )
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    p.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S)
    p.add_argument("--max-runs-per-day", type=int, default=DEFAULT_MAX_RUNS_PER_DAY)
    p.add_argument(
        "--live",
        action="store_true",
        help="actually submit KFP runs (default is dry_run=True until C8 sensitivity is complete)",
    )
    args = p.parse_args(argv)
    args.dry_run = not args.live

    if not _is_loopback_host(args.host):
        p.error("--host must be a loopback address")
    if args.cooldown_s < 0:
        p.error("--cooldown-s must be >= 0")
    if args.max_runs_per_day < 1:
        p.error("--max-runs-per-day must be >= 1")
    try:
        KfpHttpClient(args.kfp_url)
    except ValueError as exc:
        p.error(str(exc))
    try:
        parsed_params = json.loads(args.fixed_params_json)
        if not isinstance(parsed_params, dict):
            raise ValueError("--fixed-params-json must be a JSON object")
        args.fixed_parameters = parsed_params
    except ValueError as exc:
        p.error(str(exc))
    if not args.mlflow_uri:
        p.error("set --mlflow-uri or MLFLOW_TRACKING_URI")

    from src.platform.tracking.mlflow_helpers import (
        check_tracking_uri,
        require_experiment_prefix,
        validate_source,
    )

    try:
        check_tracking_uri(args.mlflow_uri)
        require_experiment_prefix(args.experiment)
        require_experiment_prefix(args.drift_experiment)
        validate_source(args.source, args.experiment)
    except ValueError as exc:
        p.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.umask(0o077)
    args.state_db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    engine = RetrainTriggerEngine(
        state_store=TriggerStateStore(args.state_db),
        kfp_client=KfpHttpClient(args.kfp_url),
        pipeline_id=args.pipeline_id,
        pipeline_version_id=args.pipeline_version_id,
        fixed_parameters=args.fixed_parameters,
        dataset=args.dataset,
        split=args.split,
        experiment=args.experiment,
        source=args.source,
        dry_run=args.dry_run,
        cooldown_s=args.cooldown_s,
        max_runs_per_day=args.max_runs_per_day,
        drift_run_lookup=lambda ts: resolve_drift_report_run_id(
            ts, experiment=args.drift_experiment
        ),
    )
    srv = make_server(args.host, args.port, engine)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    logger.info(
        "retrain trigger listening on http://%s:%d%s (dry_run=%s, pipeline=%s/%s)",
        args.host,
        args.port,
        WEBHOOK_PATH,
        args.dry_run,
        args.pipeline_id,
        args.pipeline_version_id,
    )
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
