"""Continuous input-drift monitor for the Phase 3 exit demo.

Every ``--interval-s`` it reads the Silver inference logs, compares a sliding window of the latest
rows with a fixed reference replay run, exports the result as Prometheus gauges (alerted on by
``configs/observability/alerts/apcl-drift.rules.yml``) and logs an MLflow run when the state
changes. Design notes:

- **Frame-paired windows.** KITTI sequences differ in brightness by more than the drift threshold
  (S2 smoke: 0.172 > 0.1 between sequences), so the reference holds exactly the frames of the
  current window: rows of ``reference_run_id`` with the same ``(sequence, frame, camera)``
  (``__L<k>`` replay suffix stripped). A change is then due to the images, not the scene mix.
  This only works for replay (production has no counterfactual frame).
- **Explicit unknown.** Fewer than ``min_rows`` paired rows (or only stale ones) => state
  ``unknown``, ``apcl_drift_detected`` = 0 and score NaN: old data never keeps an alert firing.
- **Debounced MLflow runs.** One run per confirmed state change (``confirm_evals`` consecutive
  known evaluations); ``unknown`` is never logged; a failed log is retried next evaluation.
- **Incremental reads.** Of those, only recent rows and the reference stay in memory. Only UTC ``dt`` partitions of today/yesterday (plus the reference's);
  each Parquet object (immutable, offset-ranged key) is fetched once and evicted when no longer
  listed.
- **Unpaired windows.** With ``--unpaired`` any traffic is compared with the whole reference run, also
  pictures from the camera stream, whose request ids name no frame. This is what runs in the cluster.
- **Window composition.** Each evaluation reports the share of window rows per replay run, so
  an alert can be stated as "at X % injected rows", not only as a time.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Protocol

from src.platform.ingestion.replay_producer import parse_loop_frame_id
from src.platform.monitoring.drift import (
    DEFAULT_LOG_COLUMNS,
    MIN_ROWS,
    ColumnDrift,
    DriftReport,
    compute_drift,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

PREFIX = "inference-logs"
EXPERIMENT = "apcl/track-c/kitti-drift-demo"
STATES = ("unknown", "no_drift", "drift")

# Unpaired mode compares different scenes, where Evidently's default 0.1 flagged 3/3 unperturbed
# controls on both columns (C8 study). Both thresholds are PROVISIONAL (2026-12-24, max control
# score x 1.5) and valid only for UNPAIRED_WINDOW_ROWS current rows. ``blur_score`` also falls when
# images darken, so read it together with ``brightness``. A column left out of
# UNPAIRED_ALERT_COLUMNS is report-only: scored and exported, never alerting.
# Paired mode was not part of the studies and keeps the defaults on every column.
UNPAIRED_THRESHOLD_RUN_IDS = {  # MLflow summary run each threshold comes from
    "brightness": "caf20f59d3ba42689c169914a7964d12",
    "blur_score": "826bd639029d426ebb8074cb69ef2ffe",
}
UNPAIRED_WINDOW_ROWS = 1000
UNPAIRED_COLUMNS: tuple[ColumnDrift, ...] = (
    ColumnDrift("brightness", "wasserstein", threshold=1.632),
    ColumnDrift("blur_score", "wasserstein", threshold=1.104),
)
UNPAIRED_ALERT_COLUMNS = frozenset({"brightness", "blur_score"})
COLUMNS = (
    "request_id",
    "timestamp",
    "status",
    "kafka_partition",
    "kafka_offset",
    "width",
    "height",
    *(c.column for c in DEFAULT_LOG_COLUMNS),
)


class ObjectLister(Protocol):
    def get(self, key: str) -> bytes: ...

    def list(self, prefix: str) -> list[str]: ...


def frame_key(request_id: str) -> tuple[str, str, str]:
    """``<run>/<seq>/<frame>[__L<k>]/<cam>`` -> ``(seq, frame, cam)``."""
    parts = request_id.split("/")
    if len(parts) != 4:
        raise ValueError(f"request_id must be <run>/<seq>/<frame>/<camera>, got {request_id!r}")
    _, seq, frame, cam = parts
    return seq, parse_loop_frame_id(frame)[0], cam


def _safe_key(request_id: object) -> tuple[str, str, str] | None:
    if not isinstance(request_id, str):
        return None
    try:
        return frame_key(request_id)
    except ValueError:
        return None


_RUN_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
MAX_LOGGED_RUNS = 20


def run_of(request_id: str) -> str:
    """Replay run id: the first ``/`` component of a request id. Ids without one are random: those of the camera stream
    (``stream-<random>``) are one run, and all others, of requests to the gateway, are another."""
    if "/" in request_id:
        run = request_id.split("/", 1)[0]
        return run if _RUN_NAME.fullmatch(run) else "requests"  # a client may choose the id, and this becomes a name in MLflow
    return "stream" if request_id.startswith("stream-") else "requests"


@dataclass
class Windows:
    reference: pd.DataFrame
    current: pd.DataFrame
    current_runs: list[str] = field(default_factory=list)
    pairing_coverage: float | None = 0.0  # paired / recent non-ref rows; None when unpaired
    missing_values: int = 0  # recent rows without a monitored value


def select_windows(
    df: pd.DataFrame,
    reference_run_id: str,
    *,
    window_rows: int,
    max_age_s: float,
    now: float,
    current_run_prefix: str | None = None,
    unpaired: bool = False,
    reference_dt: Sequence[str] | None = None,
) -> Windows:
    """Latest ``window_rows`` ok, recent, non-reference rows and their reference window.

    In paired mode (default, ``unpaired=False``), only recent rows whose frame exists in the
    reference are kept, and the reference holds those exact frames (one per frame, first by
    timestamp). In unpaired mode (``unpaired=True``), the latest ``window_rows``
    usable recent rows are compared against the full deduplicated reference distribution without
    frame-key pairing (``pairing_coverage=None``).

    Rows with a missing ``request_id`` are skipped, and in paired mode those whose id names no frame. A row without a monitored value
    cannot be compared (``compute_drift`` would drop it and the window would fall below
    ``min_rows``): such a reference row is dropped, and such a recent row is excluded while still
    counted in ``missing_values`` (and in the ``pairing_coverage`` denominator in paired mode),
    so bad data stays visible. ``current_run_prefix`` keeps only current rows whose
    ``replay_run_id`` starts with it (a demo must not see still-recent rows of an earlier demo).
    ``reference_dt``: the UTC days of the reference run. A row of another day that has its id was named so by a client of the
    gateway; it is a current row like any other."""
    import pandas as pd

    ok = df[df["status"] == "ok"] if "status" in df.columns else df
    ok = ok[ok["request_id"].map(lambda r: isinstance(r, str) and bool(r))]
    ts = pd.to_numeric(ok["timestamp"], errors="coerce")
    is_ref = ok["request_id"].str.startswith(reference_run_id + "/")
    if reference_dt:
        is_ref &= pd.to_datetime(ts, unit="s", utc=True).dt.strftime("%Y-%m-%d").isin(reference_dt)
    ok = ok.assign(_key=ok["request_id"].map(_safe_key))
    keep = ok["_key"].notna() | (unpaired & ~is_ref)  # only pairing needs to know the frame
    monitored = [c.column for c in DEFAULT_LOG_COLUMNS if c.column in ok.columns]
    ok, ts, is_ref = ok[keep], ts[keep], is_ref[keep]
    ref = ok[is_ref].sort_values("timestamp", kind="stable").drop_duplicates("_key", keep="first")
    ref = ref.dropna(subset=monitored)
    recent = ok[~is_ref & (ts >= now - max_age_s)]
    if current_run_prefix is not None:
        recent = recent[recent["request_id"].str.startswith(current_run_prefix)]
    usable = recent.dropna(subset=monitored)
    if unpaired:
        cur = usable.sort_values("timestamp", kind="stable").tail(window_rows)
        reference = ref
        coverage: float | None = None
    else:
        paired = usable[usable["_key"].isin(set(ref["_key"]))]
        coverage = len(paired) / len(recent) if len(recent) else 0.0
        cur = paired.sort_values("timestamp", kind="stable").tail(window_rows)
        reference = pd.merge(cur[["_key"]], ref, on="_key", how="left")
    return Windows(
        reference=reference.drop(columns="_key"),
        current=cur.drop(columns="_key"),
        current_runs=sorted({run_of(r) for r in cur["request_id"]}),
        pairing_coverage=coverage,
        missing_values=len(recent) - len(usable),
    )


@dataclass
class Evaluation:
    state: str  # unknown | no_drift | drift
    report: DriftReport | None
    n_current: int
    current_runs: list[str] = field(default_factory=list)
    window_start: float | None = None
    window_end: float | None = None
    run_shares: dict[str, float] = field(default_factory=dict)
    pairing_coverage: float | None = 0.0
    missing_values: int = 0
    newest_row_age_s: float | None = None
    reference_rows: int = 0
    reference_sha256: str = ""
    mode: str = "paired"  # paired | unpaired
    # columns that may set state=drift and apcl_drift_detected; the others are report-only
    alert_columns: frozenset[str] = frozenset(c.column for c in DEFAULT_LOG_COLUMNS)

    @property
    def drifted_columns(self) -> list[str]:
        """Alerting columns above their threshold."""
        cols = self.report.columns if self.report else []
        return [c.column for c in cols if c.drifted and c.column in self.alert_columns]


def evaluate(
    df: pd.DataFrame,
    reference_run_id: str,
    *,
    window_rows: int = MIN_ROWS,
    max_age_s: float = 600.0,
    now: float | None = None,
    min_rows: int = MIN_ROWS,
    current_run_prefix: str | None = None,
    unpaired: bool = False,
    reference_dt: Sequence[str] | None = None,
) -> Evaluation:
    """Score one window. With ``unpaired=True`` the approved threshold only holds for
    ``window_rows=UNPAIRED_WINDOW_ROWS`` (enforced by the CLI, not here)."""
    now = time.time() if now is None else now
    w = select_windows(
        df,
        reference_run_id,
        window_rows=window_rows,
        max_age_s=max_age_s,
        now=now,
        current_run_prefix=current_run_prefix,
        unpaired=unpaired,
        reference_dt=reference_dt,
    )
    n = len(w.current)
    ts = w.current["timestamp"].astype(float)
    shares = (
        {run: cnt / n for run, cnt in w.current["request_id"].map(run_of).value_counts().items()}
        if n
        else {}
    )
    ref_ids = "\n".join(sorted(w.reference["request_id"])) if len(w.reference) else ""
    common = {
        "current_runs": w.current_runs,
        "window_start": float(ts.min()) if n else None,
        "window_end": float(ts.max()) if n else None,
        "run_shares": shares,
        "pairing_coverage": w.pairing_coverage,
        "missing_values": w.missing_values,
        "newest_row_age_s": now - float(ts.max()) if n else None,
        "reference_rows": len(w.reference),
        "reference_sha256": hashlib.sha256(ref_ids.encode()).hexdigest(),
        "mode": "unpaired" if unpaired else "paired",
    }
    columns = UNPAIRED_COLUMNS if unpaired else DEFAULT_LOG_COLUMNS
    if unpaired:
        common["alert_columns"] = UNPAIRED_ALERT_COLUMNS
    if n < min_rows or len(w.reference) < min_rows:
        return Evaluation("unknown", None, n, **common)
    report = compute_drift(w.reference, w.current, columns, min_rows=min_rows)
    ev = Evaluation("no_drift", report, n, **common)
    if ev.drifted_columns:
        ev.state = "drift"
    return ev


class DriftMetrics:
    """Prometheus series (names used by the alert rules and the Grafana dashboard)."""

    def __init__(self, registry=None) -> None:
        from prometheus_client import REGISTRY, Counter, Gauge

        reg = registry if registry is not None else REGISTRY
        self.score = Gauge(
            "apcl_drift_score",
            "Drift score per column (NaN when unknown)",
            ["column"],
            registry=reg,
        )
        self.detected = Gauge(
            "apcl_drift_detected",
            "1 if an alerting column drifted in the last known evaluation; 0 if not, unknown or "
            "report-only",
            ["column"],
            registry=reg,
        )
        self.threshold = Gauge(
            "apcl_drift_threshold",
            "Drift threshold of an alerting column (NaN when unknown or report-only)",
            ["column"],
            registry=reg,
        )
        self.share = Gauge(
            "apcl_drift_share", "Share of alerting columns that drifted", registry=reg
        )
        self.rows = Gauge(
            "apcl_drift_window_rows", "Paired rows in the current window", registry=reg
        )
        self.missing = Gauge(
            "apcl_drift_rows_missing_values",
            "Recent rows without a monitored value (excluded from the window)",
            registry=reg,
        )
        self.coverage = Gauge(
            "apcl_drift_pairing_coverage",
            "Recent non-reference rows whose frame is in the reference",
            registry=reg,
        )
        self.row_age = Gauge(
            "apcl_drift_newest_row_age_seconds",
            "Age of the newest window row (NaN when the window is empty)",
            registry=reg,
        )
        self.state = Gauge("apcl_drift_state", "1 for the current state", ["state"], registry=reg)
        self.last_eval = Gauge(
            "apcl_drift_last_eval_timestamp_seconds",
            "Unix time of the last evaluation",
            registry=reg,
        )
        self.errors = Counter("apcl_drift_eval_errors", "Failed evaluations", registry=reg)
        self.log_errors = Counter(
            "apcl_drift_mlflow_log_errors", "Failed MLflow logs of a state change", registry=reg
        )
        self._set_unknown()

    def _set_unknown(self) -> None:
        for c in DEFAULT_LOG_COLUMNS:
            self.detected.labels(column=c.column).set(0)
            self.score.labels(column=c.column).set(float("nan"))
            self.threshold.labels(column=c.column).set(float("nan"))
        self.share.set(0)
        for s in STATES:
            self.state.labels(state=s).set(1 if s == "unknown" else 0)

    def update(self, ev: Evaluation, now: float) -> None:
        self.rows.set(ev.n_current)
        self.coverage.set(float("nan") if ev.pairing_coverage is None else ev.pairing_coverage)
        self.missing.set(ev.missing_values)
        self.row_age.set(float("nan") if ev.newest_row_age_s is None else ev.newest_row_age_s)
        self.last_eval.set(now)
        if ev.report is None:
            self._set_unknown()
            return
        for s in STATES:
            self.state.labels(state=s).set(1 if s == ev.state else 0)
        for c in ev.report.columns:
            self.score.labels(column=c.column).set(c.score)
            alerting = c.column in ev.alert_columns
            self.detected.labels(column=c.column).set(1 if alerting and c.drifted else 0)
            self.threshold.labels(column=c.column).set(c.threshold if alerting else float("nan"))
        self.share.set(len(ev.drifted_columns) / max(1, len(ev.alert_columns)))

    def record_error(self, now: float) -> None:
        """A failed evaluation: count it and fall back to unknown (never a frozen alert)."""
        self.errors.inc()
        self.last_eval.set(now)
        self._set_unknown()


class StateTracker:
    """``observe`` is True when a known state has been seen ``confirm_evals`` times in a row and
    differs from the last *logged* one; call ``mark_logged`` only after logging succeeded, so a
    failed log is retried. ``unknown`` neither confirms nor resets a streak."""

    def __init__(self, confirm_evals: int = 2) -> None:
        if confirm_evals < 1:
            raise ValueError("confirm_evals must be >= 1")
        self.confirm_evals = confirm_evals
        self.logged: str | None = None
        self._candidate: str | None = None
        self._streak = 0
        self.retry_at = 0.0  # backoff after a failed MLflow log
        self._failures = 0

    def observe(self, state: str) -> bool:
        if state == "unknown":
            return False
        if state == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = state, 1
        return self._streak >= self.confirm_evals and state != self.logged

    def mark_logged(self, state: str) -> None:
        self.logged = state
        self.retry_at, self._failures = 0.0, 0

    def log_failed(self, now: float, base_s: float = 30.0, max_s: float = 300.0) -> None:
        self.retry_at = now + min(max_s, base_s * 2**self._failures)
        self._failures += 1


class SilverCache:
    """Parsed Silver Parquet objects by key. Keys are offset-ranged and never rewritten, so each
    is fetched once; keys no longer listed (older dt partitions) are evicted."""

    def __init__(self, store: ObjectLister, prefix: str = PREFIX) -> None:
        self.store, self.prefix = store, prefix
        self._frames: dict[str, pd.DataFrame] = {}

    def rows(self, dts: Sequence[str], keep: Callable[[pd.DataFrame], pd.Series] | None = None) -> pd.DataFrame:
        """``keep``: which rows are still needed. The others leave the memory for good."""
        import pandas as pd
        import pyarrow.parquet as pq

        keys = sorted(
            k
            for d in dts
            for k in self.store.list(f"{self.prefix}/dt={d}/")
            if k.endswith(".parquet")
        )
        frames: dict[str, pd.DataFrame] = {}
        for k in keys:
            if k in self._frames:
                frame = self._frames[k]
            else:
                table = pq.read_table(io.BytesIO(self.store.get(k)))
                frame = table.select([c for c in COLUMNS if c in table.column_names]).to_pandas()
            if keep is not None and len(frame):
                needed = keep(frame)
                frame = frame if needed.all() else frame[needed].copy()
            frames[k] = self._frames[k] = frame  # at once: a failed read later on must not lose it
        self._frames = frames
        filled = [f for f in frames.values() if len(f)]
        if not filled:
            return pd.DataFrame(columns=["request_id", "timestamp", "status"])
        df = pd.concat(filled, ignore_index=True)
        if {"kafka_partition", "kafka_offset"} <= set(df.columns):
            # By time first: a client may send an id again, and offsets start at 0 in a new Kafka. The first row with an id counts.
            df = df.sort_values(["timestamp", "kafka_partition", "kafka_offset"], kind="stable")
        return df.drop_duplicates("request_id", keep="first").reset_index(drop=True)


def utc_dts(now: float) -> list[str]:
    today = datetime.fromtimestamp(now, UTC)
    return [(today - timedelta(days=1)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")]


def log_transition(
    ev: Evaluation,
    *,
    reference_run_id: str,
    dataset: str,
    split: str,
    experiment: str = EXPERIMENT,
    source: str = "real",
    demo_run_id: str | None = None,
) -> str:
    """One MLflow run for a confirmed state change. Git commit: MLflow's automatic
    ``mlflow.source.git.commit`` tag; the replay-run -> augment mapping lives in the demo run
    (``demo_run_id`` links the two)."""
    from src.platform.monitoring.drift import log_drift_to_mlflow

    if ev.report is None:
        raise ValueError("cannot log an unknown evaluation")
    largest = sorted(ev.run_shares.items(), key=lambda x: -x[1])[:MAX_LOGGED_RUNS]
    metrics = {f"window_share.{run}": share for run, share in largest}
    runs = ev.current_runs[:MAX_LOGGED_RUNS] + (["and more"] if len(ev.current_runs) > MAX_LOGGED_RUNS else [])
    if ev.pairing_coverage is not None:
        metrics["pairing_coverage"] = ev.pairing_coverage
    if ev.window_start is not None and ev.window_end is not None:
        metrics["window_start_ts"], metrics["window_end_ts"] = ev.window_start, ev.window_end
    tags = {"drift_monitor": "true"}
    if demo_run_id:
        tags["demo_run_id"] = demo_run_id
    extra = (
        {f"threshold_run_id.{c}": rid for c, rid in UNPAIRED_THRESHOLD_RUN_IDS.items()}
        if ev.mode == "unpaired"
        else {}
    )
    ref_mode = "unpaired" if ev.mode == "unpaired" else "frame-paired"
    return log_drift_to_mlflow(
        ev.report,
        dataset=dataset,
        split=split,
        reference_desc=f"run={reference_run_id},{ref_mode}",
        current_desc=f"runs={'+'.join(runs)}",
        experiment=experiment,
        source=source,
        extra_params={
            "state": ev.state,
            "comparison_mode": ev.mode,
            "reference_run_id": reference_run_id,
            "current_replay_runs": ",".join(runs),
            "reference_rows": ev.reference_rows,
            "reference_request_ids_sha256": ev.reference_sha256,
            # <column>_drifted / drift_share of the report also cover report-only columns
            "alert_columns": ",".join(sorted(ev.alert_columns)),
            "drifted_columns": ",".join(ev.drifted_columns),
            **extra,
        },
        extra_metrics=metrics,
        tags=tags,
    )


def tick(
    cache: SilverCache,
    metrics: DriftMetrics,
    tracker: StateTracker,
    args: argparse.Namespace,
    now: float,
) -> Evaluation | None:
    """One evaluation. Errors are counted and logged, never fatal. A failed read or evaluation
    sets the gauges to unknown (no frozen alert) and returns None; a failed MLflow log keeps the
    gauges and is retried at the next evaluation."""
    try:
        dts = sorted(set(utc_dts(now)) | set(args.reference_dt or []))
        unpaired = bool(getattr(args, "unpaired", False))
        ev = evaluate(
            cache.rows(dts, lambda f: (f["timestamp"] >= now - args.max_age_s) | f["request_id"].str.startswith(args.reference_run_id + "/", na=False)),
            args.reference_run_id,
            window_rows=args.window_rows,
            max_age_s=args.max_age_s,
            now=now,
            current_run_prefix=getattr(args, "current_run_prefix", None),
            unpaired=unpaired,
            reference_dt=args.reference_dt,
        )
        metrics.update(ev, now)
        if ev.n_current == 0 or ev.reference_rows == 0:
            if unpaired:
                logger.warning(
                    "unpaired eval incomplete (reference_rows=%d current_rows=%d): "
                    "is reference run %s in dt %s? (use --reference-dt)",
                    ev.reference_rows,
                    ev.n_current,
                    args.reference_run_id,
                    ",".join(dts),
                )
            else:
                logger.warning(
                    "no paired rows: is reference run %s in dt %s? (use --reference-dt)",
                    args.reference_run_id,
                    ",".join(dts),
                )
        scores = {c.column: round(c.score, 4) for c in ev.report.columns} if ev.report else {}
        shares = {r: round(s, 3) for r, s in ev.run_shares.items()}
        cov_str = "n/a" if ev.pairing_coverage is None else f"{ev.pairing_coverage:.3f}"
        logger.info(
            "eval mode=%s state=%s rows=%d ref_rows=%d coverage=%s missing=%d shares=%s scores=%s",
            ev.mode,
            ev.state,
            ev.n_current,
            ev.reference_rows,
            cov_str,
            ev.missing_values,
            shares,
            scores,
        )
    except Exception:
        logger.exception("evaluation failed")
        metrics.record_error(now)
        return None
    if tracker.observe(ev.state) and now >= tracker.retry_at:
        # an MLflow outage must not hide a real drift: gauges stay, the log is retried next tick
        try:
            run_id = log_transition(
                ev,
                reference_run_id=args.reference_run_id,
                dataset=args.dataset,
                split=args.split,
                experiment=args.experiment,
                demo_run_id=args.demo_run_id,
                source=args.source,
            )
        except Exception:
            logger.exception(
                "MLflow logging of state %s failed; retrying next evaluation", ev.state
            )
            metrics.log_errors.inc()
            tracker.log_failed(now)
            return ev
        tracker.mark_logged(ev.state)
        logger.info("state change -> %s logged as MLflow run %s", ev.state, run_id)
    return ev


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous frame-paired drift monitor (Phase 3 demo)")
    p.add_argument("--store", default="s3", help="'s3' (apcl-silver) or 'local:<dir>'")
    p.add_argument("--reference-run-id", required=True, help="replay_run_id of the baseline pass")
    p.add_argument(
        "--reference-dt",
        action="append",
        default=None,
        help="UTC dt partition(s) holding the reference run (default: today/yesterday)",
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--interval-s", type=float, default=30.0)
    p.add_argument("--window-rows", type=int, default=MIN_ROWS)
    p.add_argument("--max-age-s", type=float, default=600.0)
    p.add_argument(
        "--current-run-prefix",
        default=None,
        help="only replay runs whose id starts with this count as current (default: all "
        "non-reference runs); a demo passes its own prefix to ignore earlier demos",
    )
    p.add_argument(
        "--unpaired",
        action="store_true",
        help="compare the current window against the full reference run distribution without "
        "frame-key pairing (for cross-sequence / production traffic)",
    )
    p.add_argument("--confirm-evals", type=int, default=2)
    p.add_argument(
        "--metrics-host",
        default="127.0.0.1",
        help="bind address of /metrics (loopback: Prometheus must run with network_mode host)",
    )
    p.add_argument("--metrics-port", type=int, default=9108)
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument(
        "--source",
        default="real",
        choices=["real", "carla", "fixture"],
        help="MLflow source tag (fixture only in apcl/<track>/smoke-* experiments)",
    )
    p.add_argument("--demo-run-id", default=None, help="MLflow run id of the demo (tag link)")
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    args = p.parse_args(argv)
    if args.window_rows < MIN_ROWS:
        p.error(f"--window-rows must be >= {MIN_ROWS} (drift.MIN_ROWS; smaller false-alarms)")
    if args.unpaired and args.window_rows != UNPAIRED_WINDOW_ROWS:
        p.error(
            f"--unpaired needs --window-rows {UNPAIRED_WINDOW_ROWS}: its threshold was measured at "
            "that size only (scripts/drift_sensitivity.py --n measures another one)"
        )
    if not args.mlflow_uri:
        p.error("set --mlflow-uri or MLFLOW_TRACKING_URI")
    if args.current_run_prefix is not None and not re.fullmatch(
        r"[A-Za-z0-9._-]{1,40}", args.current_run_prefix
    ):
        p.error("--current-run-prefix must be a replay_run_id prefix ([A-Za-z0-9._-]{1,40})")
    # fail at startup, not on the first state change (which would be retried forever)
    from src.platform.tracking.mlflow_helpers import (
        check_tracking_uri,
        require_experiment_prefix,
        validate_source,
    )

    try:
        check_tracking_uri(args.mlflow_uri)
        require_experiment_prefix(args.experiment)
        validate_source(args.source, args.experiment)
    except ValueError as exc:
        p.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    import evidently  # noqa: F401 - only the first full window needs it, but a broken installation must show at the start
    from prometheus_client import start_http_server

    from src.platform.monitoring.log_monitor_service import LocalObjectStore, S3ObjectStore
    from src.platform.storage.minio_client import get_client

    args = _parse_args(argv)
    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    # an MLflow outage must not block the loop for minutes (gauges would go stale)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    store = (
        LocalObjectStore(args.store.split(":", 1)[1])
        if args.store.startswith("local:")
        else S3ObjectStore(client=get_client("drift"))  # can only read
    )
    cache, metrics, tracker = SilverCache(store), DriftMetrics(), StateTracker(args.confirm_evals)
    start_http_server(args.metrics_port, addr=args.metrics_host)
    logger.info(
        "metrics on http://%s:%d/metrics; reference=%s mode=%s",
        args.metrics_host,
        args.metrics_port,
        args.reference_run_id,
        "unpaired" if args.unpaired else "paired",
    )
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        now = time.time()
        tick(cache, metrics, tracker, args, now)
        stop.wait(max(0.0, args.interval_s - (time.time() - now)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
