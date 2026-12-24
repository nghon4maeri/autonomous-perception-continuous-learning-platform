"""C8 drift-sensitivity study: one MLflow run per replicate of a fixed plan.

Reads the log monitor's Silver rows (``--store s3`` = apcl-silver, or ``local:<dir>``) for the
given UTC dates, evaluates every replicate of ``--plan`` with
``src.platform.monitoring.drift_sensitivity`` and logs to ``apcl/track-c/kitti-drift-sensitivity``:

- one run per replicate (group, replicate, perturbation and level, reference/current runs, sequences,
  drives, overlap_*, n, sampling, seeds, rows per run, dropped rows, thresholds, request-id
  hashes; metrics score.<col>, drifted.<col>, drifted_any, <brightness|blur>_mean_ratio);
- one summary run (tag ``summary=true``) with ``summary.json`` (per-group statistics, proposal,
  replicate run ids) and the plan file. ``proposed_threshold.<col>`` is logged ONLY when the
  proposal status is ``ok``.

Everything that can fail on the data (plan, drive map, missing rows, overlap, protected
sequences, windows too small, pseudo-replicates, over-long params, an earlier study with the same
plan) is checked BEFORE the first MLflow run. A failure while logging tags the runs already
written ``incomplete=true`` (never deleted) and exits 3. All runs of one invocation share a
``study_id`` tag.

The drive map comes from the KITTI object devkit (``--devkit-dir``) and the LOCAL, gitignored
overlap report written by ``scripts/kitti_drive_overlap.py`` (``--overlap-json``). It is valid
only for KITTI tracking training sequences, hence ``--dataset kitti_tracking`` and no ``test``.

Plan file (YAML)::

    reference_run_id: ref-a            # default reference; a replicate may override it
    replicates:
      - {group: control, replicate: 1, brightness_factor: 1.0, current_run_ids: [ctl-b]}
      - {group: brightness-0.85, replicate: 1, brightness_factor: 0.85, current_run_ids: [b085-b]}
      - {group: control, replicate: 2, brightness_factor: 1.0, current_run_ids: [ctl-c],
         reference_run_id: ref-b}

A blur study sets ``perturbation: blur`` at the top level and ``blur_sigma`` (0.0 for the control)
instead of ``brightness_factor``; it proposes a ``blur_score`` threshold.

Usage:
  python scripts/drift_sensitivity.py --plan plan.yaml --dt 2026-12-24 \\
      --mlflow-uri http://localhost:5000 [--n 1000] [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.platform.monitoring.drift import MIN_ROWS  # noqa: E402
from src.platform.monitoring.drift_sensitivity import (  # noqa: E402
    DEFAULT_MARGIN,
    DEFAULT_MIN_REPLICATES,
    SAMPLING_MODES,
    SENSITIVITY_EXPERIMENT,
    DisjointnessError,
    check_study,
    evaluate_replicate,
    load_plan,
    replicate_metrics,
    replicate_params,
    summarize,
    tracking_drives_from_devkit,
)

logger = logging.getLogger("drift_sensitivity")
_DT_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--store", default="s3", help="'s3' (apcl-silver) or 'local:<dir>'")
    p.add_argument("--dt", action="append", required=True, help="UTC date partition (repeatable)")
    p.add_argument("--dataset", default="kitti_tracking", choices=["kitti_tracking"])
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--source", default="real", choices=["real", "fixture"])
    p.add_argument("--n", type=int, default=MIN_ROWS,
                   help="current rows per replicate; use the live monitor's --window-rows")
    p.add_argument("--sampling", default="contiguous", choices=list(SAMPLING_MODES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-rows", type=int, default=MIN_ROWS)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--min-replicates", type=int, default=DEFAULT_MIN_REPLICATES)
    p.add_argument(
        "--overlap-json", type=Path,
        default=REPO_ROOT / "datasets" / "metadata" / "kitti_tracking_object_overlap.json",
    )
    p.add_argument("--devkit-dir", type=Path, default=Path.home() / "datasets/kitti/object/devkit")
    p.add_argument(
        "--allow-overlap", action="store_true",
        help="skip the disjointness check; only for an apcl/<track>/smoke-* experiment",
    )
    p.add_argument("--force", action="store_true",
                   help="log even if runs with the same plan_sha256 already exist")
    p.add_argument("--experiment", default=SENSITIVITY_EXPERIMENT)
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    p.add_argument("--dry-run", action="store_true", help="evaluate and print, log nothing")
    args = p.parse_args(argv)
    if args.min_rows < MIN_ROWS:
        p.error(f"--min-rows must be >= {MIN_ROWS} (drift.MIN_ROWS; smaller false-alarms)")
    if args.n < args.min_rows:
        p.error("--n must be >= --min-rows")
    if not math.isfinite(args.margin) or args.margin < 1.0:
        p.error("--margin must be a finite number >= 1.0")
    if args.min_replicates < 1:
        p.error("--min-replicates must be >= 1")
    for d in args.dt:
        if not _DT_RE.fullmatch(d):
            p.error(f"--dt must be YYYY-MM-DD, got {d!r}")
    if args.min_replicates < 3 and "/smoke-" not in args.experiment:
        p.error("--min-replicates below 3 is only allowed for an apcl/<track>/smoke-* experiment")
    if args.allow_overlap and "/smoke-" not in args.experiment:
        p.error("--allow-overlap is only allowed for an apcl/<track>/smoke-* experiment")
    return args


def _load_rows(store_spec: str, dts: list[str]):
    from src.platform.monitoring.drift_monitor import SilverCache
    from src.platform.monitoring.log_monitor_service import LocalObjectStore, S3ObjectStore

    store = (
        LocalObjectStore(store_spec.split(":", 1)[1])
        if store_spec.startswith("local:")
        else S3ObjectStore()
    )
    return SilverCache(store).rows(sorted(set(dts)))


def _fail(msg: str, code: int = 2) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import yaml

    from src.platform.tracking.mlflow_helpers import require_experiment_prefix, validate_source

    try:
        require_experiment_prefix(args.experiment)
        validate_source(args.source, args.experiment)
        plan, plan_sha = load_plan(args.plan)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        return _fail(f"plan/experiment: {exc}")
    drive_info = None
    if not args.allow_overlap:
        try:
            drive_info = tracking_drives_from_devkit(args.overlap_json, args.devkit_dir)
        except Exception as exc:  # devkit/report problems: report, never a traceback
            return _fail(f"drive map: {type(exc).__name__}: {exc}")
    try:
        df = _load_rows(args.store, args.dt)
    except Exception as exc:  # S3 / parquet errors: report, never a traceback
        return _fail(f"loading Silver rows: {type(exc).__name__}: {exc}")
    if df.empty:
        return _fail(f"no Silver rows for {','.join(args.dt)} in {args.store}")
    logger.info("loaded %d Silver rows for %s", len(df), ",".join(args.dt))

    results = []
    for rep in plan.replicates:
        try:
            res = evaluate_replicate(
                df, rep, n=args.n, seed=args.seed, sampling=args.sampling,
                min_rows=args.min_rows, drive_info=drive_info,
                require_disjoint=not args.allow_overlap,
            )
        except (DisjointnessError, ValueError) as exc:
            return _fail(f"{rep.group} #{rep.replicate}: {exc}")
        results.append(res)
        scores = " ".join(f"{c}={s:.4f}" for c, s in res.scores.items())
        print(f"{rep.group:18s} #{rep.replicate} n={res.n_current:5d} {res.state:8s} {scores}")
    try:
        check_study(results)
        params = [replicate_params(r, study_seed=args.seed) for r in results]
        summary = summarize(results, margin=args.margin, min_replicates=args.min_replicates)
    except ValueError as exc:
        return _fail(str(exc))
    print(json.dumps(summary["proposal"], indent=2, sort_keys=True))
    for w in summary["warnings"]:
        print(f"WARNING: {w}")
    from importlib.metadata import version

    import cv2

    from src.platform.tracking.mlflow_helpers import _hardware_string

    try:
        common = {
            "plan_sha256": plan_sha, "hardware": _hardware_string(),
            "dates": ",".join(sorted(set(args.dt))), "min_rows": args.min_rows,
            "evidently_version": version("evidently"),
            # this host's OpenCV; replay and gateway ran in the same environment only by convention
            "opencv_version": cv2.__version__,
            **(drive_info.provenance if drive_info else {}),
        }
    except Exception as exc:
        return _fail(f"provenance: {type(exc).__name__}: {exc}")
    long = sorted(k for k, v in common.items() if len(str(v)) > 500)
    if long:
        return _fail(f"param(s) over 500 chars: {', '.join(long)}")
    # the rerun guard keys on plan AND study arguments: same plan with another n/seed/dates is new
    study_args = {"dates": common["dates"], "n": args.n, "seed": args.seed,
                  "sampling": args.sampling, "min_rows": args.min_rows, "source": args.source,
                  "margin": args.margin, "min_replicates": args.min_replicates}
    args_sha = hashlib.sha256(json.dumps(study_args, sort_keys=True).encode()).hexdigest()
    if args.dry_run:
        print("dry run: nothing logged")
        return 0

    import mlflow
    from mlflow import MlflowClient

    from src.platform.tracking.mlflow_helpers import resolve_tracking_uri, start_apcl_run

    if args.mlflow_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    try:  # preflight: server reachable, no earlier study with this plan
        # explicit URI: mlflow.set_tracking_uri (called by start_apcl_run) is process-global
        tracking_uri = resolve_tracking_uri()
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri)
        exp = client.get_experiment_by_name(args.experiment)
        if exp is not None and not args.force:
            earlier = client.search_runs(  # both values are sha256 hex: safe in the filter
                [exp.experiment_id],
                f"tags.plan_sha256 = '{plan_sha}' and tags.args_sha256 = '{args_sha}'",
                max_results=1,
            )
            if earlier:
                note = " (tagged incomplete=true)" if earlier[0].data.tags.get("incomplete") else ""
                return _fail(
                    f"a study with this plan and these arguments already exists (e.g. "
                    f"{earlier[0].info.run_id}{note}); use --force to log another one"
                )
    except Exception as exc:
        return _fail(f"MLflow preflight: {type(exc).__name__}: {exc}")

    study_id = uuid.uuid4().hex
    tags = {"disjoint_checked": str(not args.allow_overlap).lower(), "plan_sha256": plan_sha,
            "args_sha256": args_sha, "study_id": study_id}
    logged: list[str] = []
    try:
        for res, p in zip(results, params, strict=True):
            with start_apcl_run(
                args.experiment, f"{res.group}-r{res.replicate}", track="C", dataset=args.dataset,
                split=args.split, source=args.source, tags={**tags, "state": res.state},
            ) as run:
                logged.append(run.info.run_id)
                mlflow.log_params({**p, **common})
                mlflow.log_metrics(replicate_metrics(res))
                print(f"{res.group} #{res.replicate}: mlflow_run_id={run.info.run_id}")
        summary["replicate_run_ids"] = {
            f"{r.group}#{r.replicate}": rid for r, rid in zip(results, logged, strict=True)
        }
        with start_apcl_run(
            args.experiment, "summary", track="C", dataset=args.dataset, split=args.split,
            source=args.source, tags={**tags, "summary": "true"},
        ) as run:
            logged.append(run.info.run_id)
            mlflow.log_params({
                **common, "perturbation": plan.perturbation, "replicates": len(results),
                "margin": args.margin, "seed": args.seed,
                "n_requested": args.n, "sampling": args.sampling,
                "min_replicates": args.min_replicates,
            })
            mlflow.log_param("summary_warnings", len(summary["warnings"]))
            for col, prop in summary["proposal"].items():
                if not isinstance(prop, dict):  # control missing/unscored: {"status": "..."}
                    mlflow.log_param("proposal_status", str(prop)[:500])
                    continue
                mlflow.log_param(f"proposal_status.{col}", str(prop["status"])[:500])
                mlflow.log_metric(f"control_max.{col}", prop["control_max"])
                if prop["status"] == "ok" and prop["proposed_threshold"] is not None:
                    mlflow.log_metric(f"proposed_threshold.{col}", prop["proposed_threshold"])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "summary.json"
                path.write_text(json.dumps(summary, indent=2, sort_keys=True))
                mlflow.log_artifact(str(path))
                mlflow.log_artifact(str(args.plan), artifact_path="plan")
            print(f"summary: mlflow_run_id={run.info.run_id}")
    except Exception as exc:
        # a run created inside start_apcl_run before its yield never reached `logged`
        with contextlib.suppress(Exception):
            exp_id = client.get_experiment_by_name(args.experiment).experiment_id
            for r in client.search_runs([exp_id], f"tags.study_id = '{study_id}'"):
                if r.info.run_id not in logged:
                    logged.append(r.info.run_id)
        for rid in logged:  # best effort: the ids are printed below either way
            with contextlib.suppress(Exception):
                client.set_tag(rid, "incomplete", "true")
        return _fail(
            f"logging failed ({type(exc).__name__}: {exc}); runs tagged incomplete=true: "
            f"{', '.join(logged) or 'none'}",
            code=3,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
