"""Data drift between two windows of inference logs (task 3.5), Evidently 0.7.23.

Every column declares its ``method`` explicitly (Evidently's default picks a method by sample
size, so the result would change with the window size). ``ValueDrift`` returns only a score,
so the drift decision is made here with the method's direction:

- distance methods (score > threshold = drift): wasserstein (normed), jensenshannon, kl_div,
  psi, hellinger;
- p-value methods (score < threshold = drift): ks, chisquare.

``threshold=None`` uses Evidently's default for the method (reported back in the result).
Image size is not a statistical test: ``size_mismatch`` is an exact-match rule on the set of
``WxH`` values. Rows with ``status != ok`` and missing values are excluded per column.

CLI (two days of Silver logs written by the log monitor)::

    python -m src.platform.monitoring.drift --store local:/tmp/silver \\
        --reference-dt 2026-12-17 --current-dt 2026-12-18 --dataset kitti --split val

``--reference-sequences`` / ``--current-sequences`` (comma lists) further restrict a window to
some ``sequence_id`` values, e.g. two groups of scenes logged on the same day.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EXPERIMENT = "apcl/track-c/inference-drift"
DISTANCE_METHODS = frozenset({"wasserstein", "jensenshannon", "kl_div", "psi", "hellinger"})
P_VALUE_METHODS = frozenset({"ks", "chisquare"})
# Windows smaller than this are rejected. Simulation (not a benchmark): two samples from the
# SAME normal distribution, 40 seeds, normed wasserstein at Evidently's default threshold 0.1
# flagged drift in 95% of trials at n=100, 37.5% at n=400 and 0% at n=1000/2000/5000.
MIN_ROWS = 1000


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    method: str
    threshold: float | None = None
    kind: str = "numerical"  # numerical | categorical

    def __post_init__(self) -> None:
        if self.method not in DISTANCE_METHODS | P_VALUE_METHODS:
            raise ValueError(
                f"unsupported drift method {self.method!r}; use one of "
                f"{sorted(DISTANCE_METHODS | P_VALUE_METHODS)}"
            )
        if self.kind not in ("numerical", "categorical"):
            raise ValueError(f"kind must be numerical or categorical, got {self.kind!r}")


# Columns of the log monitor's Parquet rows (image_stats). Prediction-level columns
# (num_detections: jensenshannon, mean_confidence: kl_div, class counts: chisquare) need the
# apcl.inference.results join and are added by the caller when present.
DEFAULT_LOG_COLUMNS: tuple[ColumnDrift, ...] = (
    ColumnDrift("brightness", "wasserstein"),
    ColumnDrift("blur_score", "wasserstein"),
)


@dataclass
class ColumnResult:
    column: str
    method: str
    threshold: float
    score: float
    drifted: bool


@dataclass
class DriftReport:
    columns: list[ColumnResult]
    n_reference: int
    n_current: int
    size_mismatch: bool
    reference_sizes: list[str] = field(default_factory=list)
    current_sizes: list[str] = field(default_factory=list)

    @property
    def drift_share(self) -> float:
        return sum(c.drifted for c in self.columns) / len(self.columns) if self.columns else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "drift_share": self.drift_share}


def _ok_rows(df):
    return df[df["status"] == "ok"] if "status" in df.columns else df


def _sizes(df) -> list[str]:
    if not {"width", "height"} <= set(df.columns):
        return []
    sub = df[["width", "height"]].dropna()
    return sorted({f"{int(w)}x{int(h)}" for w, h in zip(sub["width"], sub["height"], strict=True)})


def _column_drift(ref, cur, spec: ColumnDrift, min_rows: int) -> ColumnResult:
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    r = ref[[spec.column]].dropna()
    c = cur[[spec.column]].dropna()
    if len(r) < min_rows or len(c) < min_rows:
        raise ValueError(
            f"column {spec.column!r}: need at least {min_rows} rows per window "
            f"(reference {len(r)}, current {len(c)})"
        )
    key = "numerical_columns" if spec.kind == "numerical" else "categorical_columns"
    definition = DataDefinition(**{key: [spec.column]})
    report = Report([ValueDrift(column=spec.column, method=spec.method, threshold=spec.threshold)])
    snapshot = report.run(
        Dataset.from_pandas(c, data_definition=definition),
        Dataset.from_pandas(r, data_definition=definition),
    )
    (metric,) = snapshot.dict()["metrics"]
    score = float(metric["value"])
    threshold = float(metric["config"]["threshold"])
    drifted = score < threshold if spec.method in P_VALUE_METHODS else score > threshold
    return ColumnResult(spec.column, spec.method, threshold, score, drifted)


def compute_drift(
    reference,
    current,
    columns: Sequence[ColumnDrift] = DEFAULT_LOG_COLUMNS,
    min_rows: int = MIN_ROWS,
) -> DriftReport:
    """Drift of ``current`` vs ``reference`` (pandas DataFrames of log rows).

    ``min_rows`` per column and window (default ``MIN_ROWS``; lowering it raises false alarms).
    """
    ref, cur = _ok_rows(reference), _ok_rows(current)
    for spec in columns:
        for name, df in (("reference", ref), ("current", cur)):
            if spec.column not in df.columns:
                raise ValueError(f"column {spec.column!r} missing from the {name} window")
    results = [_column_drift(ref, cur, spec, min_rows) for spec in columns]
    n_ref = min((len(ref[s.column].dropna()) for s in columns), default=len(ref))
    n_cur = min((len(cur[s.column].dropna()) for s in columns), default=len(cur))
    ref_sizes, cur_sizes = _sizes(ref), _sizes(cur)
    return DriftReport(
        columns=results,
        n_reference=n_ref,
        n_current=n_cur,
        size_mismatch=bool(ref_sizes and cur_sizes and ref_sizes != cur_sizes),
        reference_sizes=ref_sizes,
        current_sizes=cur_sizes,
    )


def log_drift_to_mlflow(
    report: DriftReport,
    *,
    dataset: str,
    split: str,
    reference_desc: str,
    current_desc: str,
    experiment: str = EXPERIMENT,
    source: str = "real",
    extra_params: dict[str, Any] | None = None,
    extra_metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """One MLflow run: per-column method/threshold params, score/drifted metrics, JSON report.

    ``extra_params``/``extra_metrics``/``tags`` carry traceability (e.g. the drift monitor's
    reference run id and the replay runs of the current window); ``source`` follows the
    mlflow-tracking rules. Extra keys may not override computed ones."""
    import mlflow

    from src.platform.tracking.mlflow_helpers import _hardware_string, start_apcl_run

    params: dict[str, Any] = {
        "reference": reference_desc,
        "current": current_desc,
        "n_reference": report.n_reference,
        "n_current": report.n_current,
        "evidently_version": "0.7.23",
        "hardware": _hardware_string(),
    }
    metrics = {"drift_share": report.drift_share, "size_mismatch": float(report.size_mismatch)}
    for c in report.columns:
        params[f"{c.column}_method"] = c.method
        params[f"{c.column}_threshold"] = c.threshold
        metrics[f"{c.column}_drift_score"] = c.score
        metrics[f"{c.column}_drifted"] = float(c.drifted)
    # checked before the run opens, so a bad call leaves no FAILED run behind
    checks = (("params", params, extra_params), ("metrics", metrics, extra_metrics))
    for name, computed, extra in checks:
        clash = sorted(set(computed) & set(extra or {}))
        if clash:
            raise ValueError(f"extra_{name} collide with computed {name}: {clash}")
    params.update(extra_params or {})
    metrics.update(extra_metrics or {})

    with start_apcl_run(
        experiment,
        f"drift-{current_desc}",
        track="C",
        dataset=dataset,
        split=split,
        source=source,
        tags=tags,
    ) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "drift_report.json"
            path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            mlflow.log_artifact(str(path))
        return run.info.run_id


def _seq_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    seqs = [s.strip() for s in value.split(",") if s.strip()]
    if not seqs:
        raise ValueError("empty sequence list")
    return seqs


def select_window(
    df,
    dt: str,
    sequences: Sequence[str] | None = None,
    *,
    include_replay_loops: bool = False,
):
    """Rows of one ``dt`` partition, optionally only some ``sequence_id``; and a description.

    Replay loop repeats (``loop_index > 0``) are dropped unless asked for: they are the same
    frames again and would make two windows look more alike than they are.
    """
    rows = df[df["dt"] == dt]
    if not include_replay_loops and "loop_index" in rows.columns:
        rows = rows[rows["loop_index"] == 0]
    desc = f"dt={dt}"
    if sequences is not None:
        rows = rows[rows["sequence_id"].isin(list(sequences))]
        desc += ",seq=" + "+".join(sequences)
    return rows, desc


def main(argv: Sequence[str] | None = None) -> int:
    from src.platform.monitoring.log_monitor_service import (
        LocalObjectStore,
        S3ObjectStore,
        read_logs,
    )

    p = argparse.ArgumentParser(description="Drift between two dt partitions of Silver logs")
    p.add_argument("--store", default="s3", help="'s3' (apcl-silver) or 'local:<dir>'")
    p.add_argument("--reference-dt", required=True)
    p.add_argument("--current-dt", required=True)
    p.add_argument("--dataset", required=True, help="dataset the logged traffic came from")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument(
        "--reference-sequences",
        default=None,
        help="comma list of sequence_id kept in the reference window (default: all)",
    )
    p.add_argument(
        "--current-sequences",
        default=None,
        help="comma list of sequence_id kept in the current window (default: all)",
    )
    p.add_argument(
        "--include-replay-loops",
        action="store_true",
        help="keep loop_index > 0 rows (load-test repeats; excluded by default)",
    )
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    p.add_argument("--experiment", default=EXPERIMENT, help="MLflow experiment (apcl/ prefix)")
    args = p.parse_args(argv)
    if not args.mlflow_uri:
        print("error: set --mlflow-uri or MLFLOW_TRACKING_URI")
        return 2
    try:
        ref_seqs, cur_seqs = _seq_list(args.reference_sequences), _seq_list(args.current_sequences)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    if args.reference_dt == args.current_dt and (
        ref_seqs is None or cur_seqs is None or set(ref_seqs) & set(cur_seqs)
    ):
        print(
            "error: same dt for both windows needs disjoint --reference-sequences and "
            "--current-sequences (otherwise the windows share rows)"
        )
        return 2
    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    store = (
        LocalObjectStore(args.store.split(":", 1)[1])
        if args.store.startswith("local:")
        else S3ObjectStore()
    )
    df = read_logs(store)
    ref, ref_desc = select_window(
        df, args.reference_dt, ref_seqs, include_replay_loops=args.include_replay_loops
    )
    cur, cur_desc = select_window(
        df, args.current_dt, cur_seqs, include_replay_loops=args.include_replay_loops
    )
    report = compute_drift(ref, cur)
    run_id = log_drift_to_mlflow(
        report,
        dataset=args.dataset,
        split=args.split,
        reference_desc=ref_desc,
        current_desc=cur_desc,
        experiment=args.experiment,
    )
    print(json.dumps({**report.to_dict(), "mlflow_run_id": run_id}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
