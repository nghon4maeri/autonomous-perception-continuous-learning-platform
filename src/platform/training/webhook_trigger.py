"""Alertmanager -> KFP retrain webhook trigger (task 3.12).

Runs in the cluster (``--in-cluster``, configs/kubernetes/retraining), where the mesh lets only Alertmanager
in and only this service reach Kubeflow Pipelines from outside its namespace; or on the host bound to loopback (same
hardening pattern as ``scripts/alert_webhook_receiver.py``) over a local ``kubectl port-forward``.

Security & policy invariants:
- Single-instance only (``threading.Lock`` is per process). On a laptop this trigger is NOT a
  full security enforcement boundary because ``kubectl port-forward`` is reachable by any local
  process; start port-forward on demand with ``--address 127.0.0.1``.
- ``--auth-token-file`` (mode 0600, >= 32 chars): ``POST`` needs ``Authorization: Bearer <token>``
  (Alertmanager ``http_config.authorization.credentials_file``); ``--live`` refuses to start
  without it. In the cluster the token comes from ``APCL_RETRAIN_TOKEN`` and is always needed.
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
  4. crash-safe two-phase submission: one transaction writes the ``submitting`` guard and the
     live ``accepted_runs`` row before ``create_run``; the guard is cleared only when KFP
     definitely created nothing (``KfpNotSubmittedError``), otherwise it is reconciled against
     KFP by the deterministic run name (:func:`run_name_for`) on retry and at startup,
  5. dry-run keys never block a live engine; a skip is audited/logged once per (key, decision);
     MLflow writes happen outside the engine lock.
- ``dry_run=True`` by default: records every decision in MLflow (``apcl/track-c/retrain-trigger``)
  without submitting any KFP run until ``--live`` is explicitly enabled after C8 sensitivity study.
- Provenance: looks up the latest confirmed ``state=drift`` run in MLflow only after local
  idempotency/cooldown/daily-cap/active checks pass; falls back to ``"unresolved"`` if unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import signal
import socket
import sqlite3
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

EXPERIMENT = "apcl/track-c/retrain-trigger"
DRIFT_EXPERIMENT = "apcl/track-c/kitti-drift-demo"
WEBHOOK_PATH = "/webhook/retrain"
ALERT_NAME = "APCLInputDrift"  # configs/observability/alerts/apcl-drift.rules.yml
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
CLUSTER_HOSTS = frozenset({"apcl-retrain-trigger.apcl-monitoring.svc.cluster.local"})  # its Service
CLUSTER_KFP = "http://ml-pipeline.kubeflow.svc.cluster.local:8888"
TOKEN_ENV = "APCL_RETRAIN_TOKEN"  # noqa: S105 - a name, not a value
MIN_AUTH_TOKEN_LEN = 32
# a guard younger than this is never cleared: a timed-out POST may still finish server-side
RECONCILE_MIN_AGE_S = 300.0  # >> 2 x request timeout; also absorbs small clock steps
# 4xx that mean "request rejected, nothing created"; 408/409 and other 4xx stay uncertain
_DEFINITE_REJECT_CODES = frozenset({400, 401, 403, 404, 405, 411, 413, 415, 422, 429})
MAX_AUTH_TOKEN_BYTES = 4096
ERROR_LOG_INTERVAL_S = 900.0  # one audit row / MLflow run per (key, error) per 15 min
KFP_LIST_PAGE_SIZE = 100
KFP_LIST_MAX_PAGES = 50

_FINGERPRINT_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_COLUMN_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PROFILE_RE = re.compile(r"[A-Za-z0-9._-]{1,40}")
_FRAC_RE = re.compile(r"(\.\d{6})\d+")
_ACTIVE_KFP_STATES = frozenset({"PENDING", "RUNNING"})
_TERMINAL_DECISIONS = frozenset({"triggered", "dry_run"})


class PayloadTooManyAlertsError(ValueError):
    """Raised when an incoming Alertmanager payload exceeds ``MAX_ALERTS_PER_PAYLOAD``."""


class KfpNotSubmittedError(RuntimeError):
    """KFP definitely did NOT create a run (health check failed, connection refused, or the API
    refused the request with 4xx). Any other ``create_run`` failure (timeout, 5xx, unreadable
    response) leaves the outcome unknown and keeps the submission guard."""


def run_name_for(idempotency_key: str) -> str:
    """Deterministic KFP display name for one idempotency key (used to reconcile)."""
    return "apcl-retrain-" + hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:20]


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

    def find_run_by_name(self, run_name: str) -> str | None: ...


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
    if labels.get("alertname") != ALERT_NAME:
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
        _secure_state_dir(self.db_path)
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

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One transaction per block; the connection is always closed (``with conn`` alone only
        commits)."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _audit(
        conn: sqlite3.Connection,
        *,
        now: float,
        key: str,
        decision: str,
        kfp_run_id: str | None,
        mlflow_run_id: str | None,
        dry_run: bool,
    ) -> int:
        cur = conn.execute(
            """
            INSERT INTO decision_audit
                (recorded_at, idempotency_key, decision, kfp_run_id, mlflow_run_id, dry_run)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, key, decision, kfp_run_id, mlflow_run_id, int(dry_run)),
        )
        return int(cur.lastrowid)

    def reconcile_submitting(self) -> list[str]:
        """Log and return leftover 'submitting' keys (crash or unknown ``create_run`` outcome).

        They keep blocking their key until ``RetrainTriggerEngine.reconcile`` resolves them
        against KFP by the deterministic run name (:func:`run_name_for`).
        """
        keys = self.submitting_keys()
        for key in keys:
            logger.error(
                "Startup reconciliation found leftover 'submitting' row for key=%s; "
                "blocking new submissions for this key until reconciled with KFP",
                key,
            )
        return keys

    def submitting_keys(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT idempotency_key FROM seen_keys "
                "WHERE decision = 'submitting' ORDER BY seen_at ASC"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def key_decision(self, idempotency_key: str, *, include_dry_run: bool = True) -> str | None:
        """Blocking decision for ``idempotency_key`` (``triggered``/``submitting`` and, when
        ``include_dry_run``, ``dry_run``), else None. A live engine passes
        ``include_dry_run=False`` so keys burned in dry-run mode do not block real runs."""
        blocking = ("triggered", "submitting", "dry_run") if include_dry_run else (
            "triggered", "submitting")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT decision FROM seen_keys WHERE idempotency_key = ? "
                f"AND decision IN ({','.join('?' * len(blocking))})",
                (idempotency_key, *blocking),
            ).fetchone()
        return str(row[0]) if row else None

    def has_key(self, idempotency_key: str, *, include_dry_run: bool = True) -> bool:
        return self.key_decision(idempotency_key, include_dry_run=include_dry_run) is not None

    def has_audit(
        self, idempotency_key: str, decision: str, *, dry_run: bool, since: float | None = None
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM decision_audit WHERE idempotency_key = ? AND decision = ? "
                "AND dry_run = ? AND recorded_at >= ? LIMIT 1",
                (idempotency_key, decision, int(dry_run),
                 float("-inf") if since is None else since),
            ).fetchone()
        return row is not None

    def submission_started_at(self, idempotency_key: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT seen_at FROM seen_keys WHERE idempotency_key = ? AND decision = 'submitting'",
                (idempotency_key,),
            ).fetchone()
        return float(row[0]) if row else None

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
        """One transaction before KFP ``create_run``: the 'submitting' guard row, the live
        ``accepted_runs`` row (so cooldown/daily cap hold even if the final write fails) and an
        audit row."""
        utc_day = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO seen_keys
                    (idempotency_key, seen_at, decision, kfp_run_id, mlflow_run_id)
                VALUES (?, ?, 'submitting', NULL, NULL)
                """,
                (idempotency_key, now),
            )
            conn.execute(
                """
                INSERT INTO accepted_runs
                    (triggered_at, utc_day, idempotency_key, kfp_run_id, dry_run)
                VALUES (?, ?, ?, NULL, 0)
                """,
                (now, utc_day, idempotency_key),
            )
            self._audit(conn, now=now, key=idempotency_key, decision="submitting",
                        kfp_run_id=None, mlflow_run_id=None, dry_run=False)

    def complete_submission(self, *, idempotency_key: str, now: float, kfp_run_id: str) -> int:
        """Mark a submitted key ``triggered`` with its KFP run id; returns the audit row id."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE seen_keys SET decision = 'triggered', kfp_run_id = ?, seen_at = ? "
                "WHERE idempotency_key = ?",
                (kfp_run_id, now, idempotency_key),
            )
            conn.execute(
                "UPDATE accepted_runs SET kfp_run_id = ? "
                "WHERE idempotency_key = ? AND dry_run = 0 AND kfp_run_id IS NULL",
                (kfp_run_id, idempotency_key),
            )
            return self._audit(conn, now=now, key=idempotency_key, decision="triggered",
                               kfp_run_id=kfp_run_id, mlflow_run_id=None, dry_run=False)

    def clear_submission(self, *, idempotency_key: str) -> None:
        """Undo :meth:`begin_submission` once KFP definitely did not create the run."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM seen_keys WHERE idempotency_key = ? AND decision = 'submitting'",
                (idempotency_key,),
            )
            conn.execute(
                "DELETE FROM accepted_runs "
                "WHERE idempotency_key = ? AND dry_run = 0 AND kfp_run_id IS NULL",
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
    ) -> int:
        """Audit a decision (terminal ones also burn the key); returns the audit row id."""
        utc_day = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
        with self._connect() as conn:
            audit_id = self._audit(conn, now=now, key=idempotency_key, decision=decision,
                                   kfp_run_id=kfp_run_id, mlflow_run_id=mlflow_run_id,
                                   dry_run=dry_run)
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
        return audit_id

    def set_mlflow_run_id(self, audit_id: int, mlflow_run_id: str) -> None:
        """Attach the MLflow run id (logged after the lock is released) to an audit row and to
        the matching ``seen_keys`` row."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT idempotency_key, decision FROM decision_audit WHERE id = ?", (audit_id,)
            ).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE decision_audit SET mlflow_run_id = ? WHERE id = ?",
                (mlflow_run_id, audit_id),
            )
            conn.execute(
                "UPDATE seen_keys SET mlflow_run_id = ? WHERE idempotency_key = ? AND decision = ?",
                (mlflow_run_id, row[0], row[1]),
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


def _secure_state_dir(db_path: Path) -> None:
    """Create the state dir 0700, or tighten an existing one we own. A group/world accessible
    dir is tightened only when it holds nothing but this DB (and its sqlite side files), so a
    relative ``--state-db`` never chmods the cwd, the repo or ``$HOME``: use a dedicated
    directory."""
    path = db_path.parent
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.stat()
    if st.st_uid != os.getuid():
        raise ValueError(f"state dir {path} is not owned by the current user")
    if st.st_mode & 0o077:
        own = {db_path.name + suffix for suffix in ("", "-journal", "-wal", "-shm")}
        others = sorted(e.name for e in path.iterdir() if e.name not in own)
        if others or path.resolve() in (Path.home().resolve(), Path("/")):
            raise ValueError(
                f"state dir {path} is group/world accessible and not dedicated "
                f"(contains {len(others)} other entr{'y' if len(others) == 1 else 'ies'}); "
                "use a dedicated directory"
            )
        logger.warning("state dir %s had mode %o; tightening to 0700", path, st.st_mode & 0o777)
        path.chmod(0o700)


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
    """Minimal HTTP client for KFP v2beta1: over a loopback ``kubectl port-forward``, or at ``CLUSTER_KFP``."""

    def __init__(self, base_url: str, *, timeout_s: float = REQUEST_TIMEOUT_S) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid KFP URL: {base_url!r}")
        if base_url != CLUSTER_KFP and not _is_loopback_host(parsed.hostname):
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

    def find_run_by_name(self, run_name: str) -> str | None:
        """Run id of the run whose ``display_name`` equals ``run_name``, else None.

        Uses the v2beta1 ``filter`` (JSON predicate, EQUALS on display_name) and re-checks the
        name client-side. Checked against KFP 2.18.3 on 2026-12-24.
        """
        flt = json.dumps({"predicates": [
            {"key": "display_name", "operation": "EQUALS", "string_value": run_name}]})
        token = ""
        for _ in range(KFP_LIST_MAX_PAGES):
            params = {"filter": flt, "page_size": str(KFP_LIST_PAGE_SIZE)}
            if token:
                params["page_token"] = token
            data = self._request("GET", f"/apis/v2beta1/runs?{urllib.parse.urlencode(params)}")
            for run in data.get("runs") or []:
                if run.get("display_name") == run_name:
                    run_id = run.get("run_id")
                    if not isinstance(run_id, str) or not run_id:
                        raise RuntimeError(f"KFP listed run {run_name!r} without a run_id")
                    return run_id
            token = data.get("next_page_token") or ""
            if not token:
                return None  # every page seen (also correct if KFP ignored the filter)
        raise RuntimeError("KFP run listing exceeded the page limit; outcome unknown")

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
        try:
            self.healthz()
        except Exception as exc:  # nothing was sent: safe to clear the guard
            raise KfpNotSubmittedError(f"KFP health check failed: {exc}") from exc
        payload = {
            "display_name": run_name,
            "pipeline_version_reference": {
                "pipeline_id": pipeline_id,
                "pipeline_version_id": pipeline_version_id,
            },
            "runtime_config": {"parameters": parameters},
        }
        try:
            resp = self._request("POST", "/apis/v2beta1/runs", body=payload)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code in _DEFINITE_REJECT_CODES:  # rejected by the API: no run created
                raise KfpNotSubmittedError(f"KFP refused create_run ({exc.code})") from exc
            raise  # 408/409/other 4xx/5xx: the run may exist
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ConnectionRefusedError):
                raise KfpNotSubmittedError("KFP connection refused") from exc
            raise  # timeout / reset mid-request: outcome unknown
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


@dataclass(frozen=True)
class _PendingLog:
    """MLflow write deferred until the engine lock is released."""

    audit_id: int | None
    decision: str
    kfp_run_id: str | None
    detail: str
    lookup: bool  # resolve drift_report_run_id first (only for dry_run / submissions)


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

    def _skip(self, alert: ParsedDriftAlert, now: float, decision: str, detail: str,
              public_reason: str) -> tuple[TriggerResult, _PendingLog | None]:
        """Audit + MLflow for a skip, once per (key, decision): Alertmanager re-sends the same
        alert every ``repeat_interval`` and must not grow the audit table or MLflow."""
        key = alert.idempotency_key
        if self.state_store.has_audit(key, decision, dry_run=self.dry_run):
            return TriggerResult(decision=decision, idempotency_key=key,
                                 reason=f"{public_reason} (already recorded)"), None
        audit_id = self.state_store.record_decision(
            idempotency_key=key, now=now, decision=decision, kfp_run_id=None,
            mlflow_run_id=None, accepted=False, dry_run=self.dry_run,
        )
        return (TriggerResult(decision=decision, idempotency_key=key, reason=public_reason),
                _PendingLog(audit_id, decision, None, detail, lookup=False))

    def _error(self, alert: ParsedDriftAlert, now: float, decision: str, detail: str,
               public_reason: str) -> tuple[TriggerResult, _PendingLog | None]:
        """Audit + MLflow for a KFP error, at most once per (key, error) per
        ``ERROR_LOG_INTERVAL_S`` (Alertmanager retries while KFP is down)."""
        if self.state_store.has_audit(alert.idempotency_key, decision, dry_run=self.dry_run,
                                      since=now - ERROR_LOG_INTERVAL_S):
            return TriggerResult(decision=decision, idempotency_key=alert.idempotency_key,
                                 reason=public_reason), None
        audit_id = self.state_store.record_decision(
            idempotency_key=alert.idempotency_key, now=now, decision=decision, kfp_run_id=None,
            mlflow_run_id=None, accepted=False, dry_run=self.dry_run,
        )
        return (TriggerResult(decision=decision, idempotency_key=alert.idempotency_key,
                              reason=public_reason),
                _PendingLog(audit_id, decision, None, detail, lookup=decision.startswith(
                    "error_kfp_submit")))

    def _reconcile_key(self, idempotency_key: str) -> str:
        """Resolve a 'submitting' key against KFP by its deterministic run name (caller holds
        ``self._lock``).

        Returns ``triggered`` (run found: completed), ``cleared`` (KFP lists no such run and the
        guard is older than ``RECONCILE_MIN_AGE_S``: removed so a retry may submit) or
        ``unknown`` (KFP unreachable, guard too young, or no guard: kept).

        Limit: a run archived or deleted in KFP between the submission and the reconciliation
        may not be listed, which clears the guard and allows one resubmission. Do not delete
        trigger runs (``apcl-retrain-*``) while a guard is open.
        """
        if self.state_store.submission_started_at(idempotency_key) is None:
            return "unknown"  # no open guard (already completed or cleared)
        name = run_name_for(idempotency_key)
        try:
            run_id = self.kfp_client.find_run_by_name(name)
        except Exception as exc:
            logger.warning("cannot reconcile %s with KFP (%s); keeping the guard",
                           idempotency_key, exc)
            return "unknown"
        now = self.clock()
        if not run_id:
            started = self.state_store.submission_started_at(idempotency_key)
            if started is not None and now - started < RECONCILE_MIN_AGE_S:
                logger.warning("KFP has no run for %s yet, but the guard is only %.0fs old; "
                               "keeping it", idempotency_key, now - started)
                return "unknown"
        if run_id:
            self.state_store.complete_submission(idempotency_key=idempotency_key, now=now,
                                                 kfp_run_id=run_id)
            logger.info("reconciled %s: KFP run %s exists", idempotency_key, run_id)
            return "triggered"
        self.state_store.clear_submission(idempotency_key=idempotency_key)
        self.state_store.record_decision(
            idempotency_key=idempotency_key, now=now, decision="reconciled_not_found",
            kfp_run_id=None, mlflow_run_id=None, accepted=False, dry_run=False,
        )
        logger.warning("reconciled %s: no KFP run named %s; guard cleared", idempotency_key, name)
        return "cleared"

    def reconcile(self) -> dict[str, str]:
        """Startup reconciliation of every leftover 'submitting' key (live mode only)."""
        if self.dry_run:
            return {}
        with self._lock:
            return {k: self._reconcile_key(k) for k in self.state_store.submitting_keys()}

    def handle_alert(self, raw_alert: Any) -> TriggerResult:
        alert = parse_drift_alert(raw_alert, now=self.clock())
        if alert is None:
            return TriggerResult(
                decision="ignored", reason="not a valid firing APCLInputDrift alert"
            )
        with self._lock:
            result, pending = self._decide(alert)
        if pending is None:
            return result
        # MLflow (network) outside the lock: the decision and state are already persisted
        drift_run_id = self.drift_run_lookup(alert.starts_at_ts) if pending.lookup else "unresolved"
        mlflow_id = self._log_decision(
            alert, decision=pending.decision, drift_report_run_id=drift_run_id,
            kfp_run_id=pending.kfp_run_id, reason=pending.detail,
        )
        if mlflow_id and pending.audit_id is not None:
            try:
                self.state_store.set_mlflow_run_id(pending.audit_id, mlflow_id)
            except Exception:
                logger.error("could not attach MLflow run %s to audit row %s", mlflow_id,
                             pending.audit_id, exc_info=True)
        return dataclasses.replace(
            result, mlflow_run_id=mlflow_id,
            drift_report_run_id=drift_run_id if pending.lookup else None,
        )

    def _decide(self, alert: ParsedDriftAlert) -> tuple[TriggerResult, _PendingLog | None]:
        now = self.clock()
        key = alert.idempotency_key

        seen = self.state_store.key_decision(key, include_dry_run=self.dry_run)
        if seen == "submitting" and not self.dry_run:
            seen = None if self._reconcile_key(key) == "cleared" else "submitting"
        if not self.dry_run:
            # a guard nobody retries would otherwise hold cooldown/cap for every other key
            for other in self.state_store.submitting_keys():
                if other != key:
                    self._reconcile_key(other)
        if seen is not None:
            return TriggerResult(decision="skipped_duplicate", idempotency_key=key,
                                 reason="duplicate alert"), None

        last_ts = self.state_store.last_accepted_at()
        if last_ts is not None and (now - last_ts) < self.cooldown_s:
            detail = f"cooldown active ({now - last_ts:.0f}s < {self.cooldown_s:.0f}s)"
            return self._skip(alert, now, "skipped_cooldown", detail, "cooldown active")

        utc_day = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
        day_count = self.state_store.count_accepted_on_day(utc_day)
        if day_count >= self.max_runs_per_day:
            detail = f"daily cap reached ({day_count}/{self.max_runs_per_day} on {utc_day})"
            return self._skip(alert, now, "skipped_daily_cap", detail, "daily cap reached")

        try:
            active = self.kfp_client.has_active_run()
        except Exception as exc:
            if not self.dry_run:
                logger.warning("KFP has_active_run failed for %s: %s", key, exc)
                return self._error(alert, now, "error_kfp_unavailable", str(exc),
                                   "KFP API unavailable")
            active = False
        if active:
            return self._skip(alert, now, "skipped_active_run", "active KFP run in progress",
                              "active KFP run in progress")

        if self.dry_run:
            audit_id = self.state_store.record_decision(
                idempotency_key=key, now=now, decision="dry_run", kfp_run_id=None,
                mlflow_run_id=None, accepted=True, dry_run=True,
            )
            return (TriggerResult(decision="dry_run", idempotency_key=key,
                                  reason="submission suppressed"),
                    _PendingLog(audit_id, "dry_run", None,
                                "dry_run enabled; KFP submission suppressed", lookup=True))

        self.state_store.begin_submission(idempotency_key=key, now=now)
        try:
            kfp_run_id = self.kfp_client.create_run(
                pipeline_id=self.pipeline_id,
                pipeline_version_id=self.pipeline_version_id,
                run_name=run_name_for(key),
                parameters=dict(self.fixed_parameters),
            )
        except KfpNotSubmittedError as exc:
            logger.warning("KFP did not create a run for %s: %s", key, exc)
            try:
                self.state_store.clear_submission(idempotency_key=key)
            except Exception:
                logger.error("failed to clear 'submitting' row for %s; guard stays", key,
                             exc_info=True)
            return self._error(alert, now, "error_kfp_submit", str(exc), "KFP submission failed")
        except Exception as exc:
            # timeout / 5xx / unreadable reply: the run may exist. Keep the guard; the next
            # retry (or restart) reconciles by run name instead of submitting twice.
            logger.exception("KFP create_run outcome unknown for %s; guard kept", key)
            return self._error(alert, now, "error_kfp_submit_uncertain", str(exc),
                               "KFP submission outcome unknown")

        audit_id: int | None = None
        try:
            audit_id = self.state_store.complete_submission(idempotency_key=key, now=now,
                                                            kfp_run_id=kfp_run_id)
        except Exception:
            logger.error(
                "KFP run %s was accepted for %s but complete_submission failed; the "
                "'submitting' guard stays and is reconciled by run name; returning success",
                kfp_run_id, key, exc_info=True,
            )
        return (TriggerResult(decision="triggered", idempotency_key=key, kfp_run_id=kfp_run_id,
                              reason="submitted"),
                _PendingLog(audit_id, "triggered", kfp_run_id,
                            "submitted pinned KFP pipeline version", lookup=True))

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


def load_auth_token(path: Path) -> str:
    """Read the shared secret Alertmanager sends as ``Authorization: Bearer <token>``
    (``http_config.authorization.credentials_file``). The file must be owned by the current user,
    not group/world accessible, and hold at least ``MIN_AUTH_TOKEN_LEN`` characters."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # no symlink, no FIFO hang
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"auth token file {path} is not a regular file")
        if st.st_uid != os.getuid():
            raise ValueError(f"auth token file {path} is not owned by the current user")
        if st.st_mode & 0o077:
            raise ValueError(
                f"auth token file {path} must be mode 0600 (got {st.st_mode & 0o777:o})"
            )
        raw = os.read(fd, MAX_AUTH_TOKEN_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_AUTH_TOKEN_BYTES:
        raise ValueError(f"auth token file {path} is larger than {MAX_AUTH_TOKEN_BYTES} bytes")
    token = raw.decode("utf-8").strip()
    _check_token(token)
    return token


def _check_token(token: str) -> None:
    if len(token) < MIN_AUTH_TOKEN_LEN or not token.isascii() or any(
        c.isspace() or not c.isprintable() for c in token
    ):
        raise ValueError(
            f"auth token must be >= {MIN_AUTH_TOKEN_LEN} printable ASCII characters "
            "without whitespace"
        )


def make_server(
    host: str,
    port: int,
    engine: RetrainTriggerEngine,
    *,
    auth_token: str | None = None,
    names: frozenset[str] = frozenset(),
) -> ThreadingHTTPServer:
    """``auth_token`` set: ``POST`` must carry ``Authorization: Bearer <token>`` (401 otherwise,
    compared in constant time, checked before the body is read). ``GET /healthz`` stays open.
    ``names``: further values of the ``Host`` header that are answered."""
    allowed_hosts = ALLOWED_HOSTS | names | {host.strip("[]").lower()}
    if auth_token is not None:
        _check_token(auth_token)
    elif not engine.dry_run:
        raise ValueError("a live engine requires auth_token")
    expected_auth = f"Bearer {auth_token}".encode() if auth_token is not None else None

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
                self._reply_json(421, {"error": "unknown Host"})
            elif self.path == "/healthz":
                self._reply_json(200, {"status": "ok"})
            else:
                self._reply_json(404, {"error": "not found"})

        def _authorized(self) -> bool:
            if expected_auth is None:
                return True
            got = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return hmac.compare_digest(got, expected_auth)

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._reply_json(421, {"error": "unknown Host"})
                return
            if not self._authorized():
                self.close_connection = True
                self._reply_json(401, {"error": "unauthorized"})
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
        "--auth-token-file",
        type=Path,
        help="shared secret (mode 0600) Alertmanager sends as 'Authorization: Bearer'; "
        "required with --live",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="actually submit KFP runs (default is dry_run=True until C8 sensitivity is complete)",
    )
    p.add_argument(
        "--in-cluster",
        action="store_true",
        help=f"listen on every address, reach KFP by its Service and take the token from ${TOKEN_ENV}",
    )
    args = p.parse_args(argv)
    args.dry_run = not args.live

    args.auth_token = None
    if args.in_cluster:
        args.host, args.kfp_url = "0.0.0.0", CLUSTER_KFP
        args.auth_token = os.getenv(TOKEN_ENV, "")
        try:
            _check_token(args.auth_token)
        except ValueError as exc:
            p.error(f"${TOKEN_ENV}: {exc}")
    elif not _is_loopback_host(args.host):
        p.error("--host must be a loopback address")
    if args.auth_token_file is not None:
        try:
            args.auth_token = load_auth_token(args.auth_token_file)
        except (OSError, ValueError) as exc:
            p.error(f"--auth-token-file: {exc}")
    if args.live and args.auth_token is None:
        p.error("--live requires --auth-token-file (shared-secret Authorization header)")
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
    for key, outcome in engine.reconcile().items():
        logger.warning("startup reconciliation: %s -> %s", key, outcome)
    srv = make_server(
        args.host, args.port, engine, auth_token=args.auth_token, names=CLUSTER_HOSTS if args.in_cluster else frozenset()
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    logger.info(
        "retrain trigger listening on http://%s:%d%s (dry_run=%s, auth=%s, pipeline=%s/%s)",
        args.host,
        args.port,
        WEBHOOK_PATH,
        args.dry_run,
        args.auth_token is not None,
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
