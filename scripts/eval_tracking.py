#!/usr/bin/env python
"""ByteTrack vs OC-SORT on KITTI tracking, scored by TrackEval (HOTA, MOTA, IDF1). Task 1.3.

Both trackers consume the SAME cached detections (computed once, stored as JSON), run over
the sequences of one split, and are scored with TrackEval Kitti2DBox (HOTA/CLEAR/Identity,
classes car+pedestrian). One MLflow run per tracker in ``apcl/track-a/kitti-tracking``.

The split comes from ``<root>/training/evaluate_tracking.seqmap.<split>`` (sequence-level).
Allowed splits: training | val | training_minus_val | val_clean (all have GT, all read from training/;
``test`` is rejected). In TrackEval's layout val is a SUBSET of training: pair val with
training_minus_val, never with training. KITTI ships NO official tracking val split: the val
seqmap must be written by the user (rows ``<seq> empty 000000 <num_frames>``); the legacy
17-20 in KITTITrackingAdapter is only a precedent.

Usage:
  real:   python scripts/eval_tracking.py --root /data/kitti_tracking --split val \\
              --detector weights.pt --detector-run-id <32-hex MLflow run id of the detector>
          python scripts/eval_tracking.py --root ... --detections dets.json   # reuse a cache
  smoke:  python scripts/eval_tracking.py --smoke   # synthetic fixture, no model, no dataset
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402

from src.perception.tracking.evaluation import evaluate_kitti_tracking  # noqa: E402
from src.perception.tracking.kitti_pipeline import (  # noqa: E402
    ALLOWED_SPLITS,
    VAL_SPLITS,
    SeqmapKITTITrackingAdapter,
    check_split_integrity,
    compute_detections_cache,
    file_sha256,
    load_detections_cache,
    run_tracker_on_split,
    seqmap_path,
    subset_detections_cache,
    validate_cache_for,
    write_detections_cache,
    yolo_detect_fn,
)
from src.perception.tracking.synthetic_fixture import make_kitti_tracking_fixture  # noqa: E402
from src.perception.tracking.tracker_factory import TrackerFactory  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    start_apcl_run,
    validate_source,
)

EXPERIMENT = "apcl/track-a/kitti-tracking"
SMOKE_EXPERIMENT = "apcl/track-a/smoke-tracking"
TRACKERS = ("bytetrack", "ocsort")
CLASSES = ("car", "pedestrian")
DEFAULT_TRACKER_CONFIGS = {
    "bytetrack": REPO_ROOT / "configs" / "tracking" / "bytetrack_kitti.yaml",
    "ocsort": REPO_ROOT / "configs" / "tracking" / "ocsort_kitti.yaml",
}
BANNER = "SMOKE ONLY — synthetic fixture, numbers are meaningless, never copy to baseline.json"

logger = logging.getLogger("eval_tracking")


def resolve_tracker_config(name: str, overrides: list[str] | None) -> Path | None:
    """Config YAML for tracker ``name``: an override ``name=path`` wins, else the shipped default."""
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"--tracker-config must be NAME=PATH, got '{item}'")
        if key == name:
            return Path(value)
    return DEFAULT_TRACKER_CONFIGS.get(name)


_RUN_ID_RE = re.compile(r"[0-9a-f]{32}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", type=Path, help="KITTI tracking root (contains training/)")
    p.add_argument(
        "--split", default="val", choices=list(ALLOWED_SPLITS),
        help="TrackEval split with GT. NOTE: KITTI has no official tracking val split; the val "
             "seqmap (evaluate_tracking.seqmap.val) must be a sequence-level file you write. "
             "val is a subset of training; pair it with training_minus_val. val_clean (S3 C4) is "
             "a whole-sequence subset of val.",
    )
    p.add_argument(
        "--train-split", choices=list(ALLOWED_SPLITS),
        help="training split referenced by this experiment; must share no sequence with --split "
             "(default: auto-detect the sibling seqmap, val|val_clean <-> training_minus_val)",
    )
    p.add_argument("--detections", type=Path, help="cached detections JSON (read, or written if absent)")
    p.add_argument(
        "--source-detections", type=Path,
        help="cache of any allowed split containing --split's sequences (e.g. val); it is "
             "validated against its own split and restricted to --split's sequences; written to "
             "--detections if absent, else must match it exactly. sha256 logged as source_detections_sha256",
    )
    p.add_argument("--detector", type=Path, help="local YOLO weights used only if --detections is absent")
    p.add_argument(
        "--detector-run-id",
        help="MLflow run id (32 hex) that trained the detector behind the detections; "
             "required for real runs, logged as param detector_mlflow_run_id",
    )
    p.add_argument("--trackers", nargs="+", default=list(TRACKERS))
    p.add_argument(
        "--tracker-config", action="append", metavar="NAME=PATH",
        help="override a tracker's boxmot YAML (repeatable, e.g. ocsort=my.yaml); default: "
             "configs/tracking/<name>_kitti.yaml",
    )
    p.add_argument("--out-dir", type=Path, help="results directory (default: a temp dir)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default="local-dev")
    p.add_argument(
        "--mlflow-uri",
        help="e.g. http://localhost:5000 (else $MLFLOW_TRACKING_URI; "
             "--smoke defaults to sqlite under --out-dir)",
    )
    p.add_argument("--smoke", action="store_true", help="synthetic fixture, no model, no dataset")
    return p.parse_args(argv)


def _effective_config_file(tracker_name: str, out_dir: Path, config_path: Path | None = None) -> Path:
    """Write the tracker's effective boxmot config as JSON (for hashing and as an artifact)."""
    inner = TrackerFactory.create(tracker_name, class_names=[], config_path=config_path)._inner
    path = out_dir / "configs" / f"{tracker_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inner.config.to_dict(), sort_keys=True, indent=2))
    return path


def _fixture_mlflow_ok() -> bool:
    try:
        validate_source("fixture", SMOKE_EXPERIMENT)
    except (ValueError, TypeError):
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except ImportError:
        cuda = False
    logger.info("CUDA available: %s (trackers are CPU/NumPy; only the detector would use a GPU)", cuda)

    if args.smoke and args.source_detections is not None:
        print("error: --source-detections cannot be used with --smoke", file=sys.stderr)
        return 2
    out_dir = args.out_dir or Path(tempfile.mkdtemp(prefix="eval_tracking_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = args.smoke
    if smoke:
        print(f"\n*** {BANNER} ***\n")
        fx = make_kitti_tracking_fixture(out_dir / "fixture", seed=args.seed)
        root, split = fx.gt_root.parent, "val"
        dets_path = out_dir / "detections.json"
        smoke_ad = SeqmapKITTITrackingAdapter(root, split)
        write_detections_cache(
            dets_path, "fixture-gt-noisy", smoke_ad.class_names(), fx.detections,
            split=split, split_hash=smoke_ad.compute_split_hash(),
        )
    else:
        if args.root is None:
            print("error: --root is required unless --smoke", file=sys.stderr)
            return 2
        if not _RUN_ID_RE.fullmatch(args.detector_run_id or ""):
            print(
                "error: --detector-run-id must be the 32-hex MLflow run id that trained the "
                f"detector (got {args.detector_run_id!r})",
                file=sys.stderr,
            )
            return 2
        root, split = args.root, args.split
        if not seqmap_path(root, split).is_file():
            print(f"error: seqmap not found: {seqmap_path(root, split)}", file=sys.stderr)
            return 2
        dets_path = args.detections or out_dir / "detections.json"

    check_split_integrity(root, split, train_split=args.train_split)  # sequence-level leakage
    adapter = SeqmapKITTITrackingAdapter(root, split=split, profile=args.profile)
    source_sha = None
    if args.source_detections is not None:
        if args.detector is not None:
            print("error: --source-detections and --detector are exclusive", file=sys.stderr)
            return 2
        source = load_detections_cache(args.source_detections)
        sub = subset_detections_cache(source, adapter)  # validates source against its own split
        source_sha = file_sha256(args.source_detections)
        if dets_path.is_file():
            if load_detections_cache(dets_path) != sub:  # detector_id, classes, split metadata too
                print(
                    f"error: {dets_path} exists and differs from --source-detections restricted "
                    f"to split {split}; delete it or drop --source-detections",
                    file=sys.stderr,
                )
                return 2
        else:
            write_detections_cache(
                dets_path, sub.detector_id, sub.class_names, sub.detections,
                split=sub.split, split_hash=sub.split_hash,
            )
    if not dets_path.is_file():
        if args.detector is None:
            print("error: no detections cache and no --detector to compute one", file=sys.stderr)
            return 2
        cache = compute_detections_cache(
            adapter, yolo_detect_fn(args.detector, adapter.class_names()), detector_id=args.detector.stem
        )
        write_detections_cache(
            dets_path, cache.detector_id, cache.class_names, cache.detections,
            split=cache.split, split_hash=cache.split_hash,
        )
    cache = load_detections_cache(dets_path)
    validate_cache_for(cache, adapter)  # ValueError if computed for another split/class set
    dets_sha = file_sha256(dets_path)

    trackers_root = out_dir / "trackers"
    cfg_paths = {n: resolve_tracker_config(n, args.tracker_config) for n in args.trackers}
    for name in args.trackers:
        logger.info("tracker %s config: %s", name, cfg_paths[name] or "(boxmot defaults)")
        run_tracker_on_split(name, adapter, cache, trackers_root, config_path=cfg_paths[name])
    results = evaluate_kitti_tracking(
        adapter.root / "training", trackers_root, args.trackers, split=split, classes=CLASSES
    )

    protocol = (
        f"TrackEval Kitti2DBox HOTA/CLEAR/Identity, classes {'+'.join(CLASSES)}, split {split}"
    )
    use_mlflow = True
    experiment = SMOKE_EXPERIMENT if smoke else EXPERIMENT
    if smoke and not _fixture_mlflow_ok():
        print("WARNING: start_apcl_run rejects source='fixture'; smoke runs WITHOUT MLflow.")
        use_mlflow = False
    if args.mlflow_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    elif smoke and not os.environ.get("MLFLOW_TRACKING_URI"):
        # never fall through to start_apcl_run's http://localhost:5000 default for a smoke run
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(out_dir / 'mlflow.db').resolve()}"
    if use_mlflow:
        print(f"MLflow tracking URI: {os.environ.get('MLFLOW_TRACKING_URI', '(default)')}")

    split_hash = adapter.compute_split_hash()
    run_ids: dict[str, str] = {}
    for name in args.trackers:
        metrics_json = out_dir / f"metrics_{name}.json"
        metrics_json.write_text(json.dumps(results[name], indent=2, sort_keys=True))
        cfg_file = _effective_config_file(name, out_dir, cfg_paths[name])
        if use_mlflow:
            with start_apcl_run(
                experiment, f"{name}-{split}", track="A", dataset=adapter.dataset_id,
                split="val" if split in VAL_SPLITS else "train",  # MLflow tag vocabulary
                source="fixture" if smoke else "real",
                tags={"tracker": name, "eval_split": split},
            ) as run:
                log_required_params(
                    split_hash=split_hash, seed=args.seed, dataset_id=adapter.dataset_id,
                    profile=args.profile, model_config_hash=hash_config_file(cfg_file),
                )
                mlflow.log_params({
                    "tracker": name, "detector_id": cache.detector_id,
                    "detector_mlflow_run_id": "fixture" if smoke else args.detector_run_id,
                    "detections_sha256": dets_sha, "eval_protocol": protocol,
                    "cuda_available": cuda,
                    **({"source_detections_sha256": source_sha} if source_sha else {}),
                })
                for cls, m in results[name].items():
                    mlflow.log_metrics({f"{cls}_{k}": float(v) for k, v in m.items()})
                mlflow.log_artifact(str(metrics_json))
                mlflow.log_artifact(str(cfg_file))
                run_ids[name] = run.info.run_id

    print(f"\nProtocol: {protocol}\nDetections: {dets_path} sha256={dets_sha[:16]} detector={cache.detector_id}")
    print(f"split_hash={split_hash} sequences={adapter.list_sequences()}")
    for name in args.trackers:
        for cls, m in results[name].items():
            print(f"{name:9s} {cls:11s} HOTA={m['HOTA']:.4f} MOTA={m['MOTA']:.4f} "
                  f"IDF1={m['IDF1']:.4f} IDSW={m['IDSW']}")
        print(f"{name:9s} mlflow_run_id={run_ids.get(name, 'n/a (MLflow skipped)')}")
    if smoke:
        print(f"\n*** {BANNER} ***")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
