#!/usr/bin/env python
"""Have a person label the selected hard frames, with Label Studio in between.

    set -a; . ./.env; set +a
    python scripts/select_hard_cases.py ... --label-source auto            # frames that wait for a reviewer
    python scripts/label_queue.py export --run <run> --sha256 <hash> --out <directory>
    # Label Studio: new project, labeling interface = labeling_config.xml, import tasks.json, label, export as JSON
    python scripts/label_queue.py import --run <run> --sha256 <hash> --file <export.json>

`import` logs a new manifest with label_source=human and prints its MLflow run id and sha256 as JSON, the two values for
``train_detection.py --flywheel-run --flywheel-sha256``. Skipped and unfinished pictures are left out.

The default picture addresses are for Label Studio's local storage with $APCL_DATA_ROOT as document root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from datasets.adapters.image_size import png_size  # noqa: E402
from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.kitti.drives import DriveLeakageError, FrameRef  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.select_hard_cases import EXPERIMENT, PROFILE  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.platform.labeling.label_studio import labeling_config, read_reviewed, task  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training import flywheel  # noqa: E402

IMAGE_URL = "/data/local-files/?d=kitti/tracking"


def image_path(ref: str) -> str:
    """Path of a picture below the KITTI tracking root."""
    r = FrameRef.parse(ref)
    return f"{r.split}/image_02/{r.sequence}/{r.frame}.png"


def picture_sizes(manifest: dict, tracking_root: Path) -> dict[str, tuple[int, int]]:
    return {f["ref"]: png_size(tracking_root / image_path(f["ref"])) for f in manifest["frames"]}


def export_tasks(manifest: dict, sha256: str, tracking_root: Path, image_url: str, out: Path) -> int:
    """Write the two files for Label Studio. -> number of tasks"""
    if manifest["label_source"] != "auto":
        raise ValueError(f"label_source={manifest['label_source']}: only frames selected with "
                         "--label-source auto wait for a reviewer")
    tasks = [
        task(ref, sha256, f"{image_url}/{quote(image_path(ref))}", size)
        for ref, size in picture_sizes(manifest, tracking_root).items()
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "labeling_config.xml").write_text(labeling_config(YOLO_CLASSES))
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")
    return len(tasks)


def import_review(
    queue: dict, matches: Path, args: argparse.Namespace, kitti_root: Path, tracking_root: Path
) -> tuple[str, str]:
    """Log the reviewed frames as a training manifest. -> (MLflow run id, sha256 of the manifest)"""
    sizes = picture_sizes(queue, tracking_root)
    try:
        boxes, missing = read_reviewed(json.loads(args.file.read_text()), args.sha256, sizes, YOLO_CLASSES)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{args.file} is not a JSON export of Label Studio: {type(e).__name__} {e}") from e
    manifest = flywheel.build_reviewed_manifest(
        queue, args.sha256, {ref: [asdict(b) for b in found] for ref, found in boxes.items()}, sizes,
        flywheel.GuardData.load(kitti_root, matches),
    )  # fmt: skip
    data = flywheel.manifest_bytes(manifest)
    sha256 = hashlib.sha256(data).hexdigest()
    train, val = (KITTIDetectionAdapter(root=kitti_root, split=s, profile=PROFILE) for s in ("train", "val"))
    with start_apcl_run(
        EXPERIMENT, f"review-{args.run[:8]}", track="C", dataset="kitti_tracking", split="train", source="real",
        tags={"step": "review", "label_source": "human", "queue_run": args.run},
    ) as run:
        log_required_params(
            split_hash=train.compute_split_hash(), seed=0, dataset_id="kitti", profile=PROFILE,  # no random part
            model_config_hash=hashlib.sha256(labeling_config(YOLO_CLASSES).encode()).hexdigest(),
        )
        mlflow.log_params({"protected_split_hash": val.compute_split_hash(), "queue_sha256": args.sha256,
                           "manifest_sha256": sha256})
        mlflow.log_metrics({
            "frames_reviewed": len(boxes), "frames_not_reviewed": len(missing),
            "frames_without_objects": sum(not b for b in boxes.values()), "boxes": sum(map(len, boxes.values())),
        })
        mlflow.log_text(data.decode(), flywheel.MANIFEST_ARTIFACT)
        mlflow.log_text(matches.read_text(), flywheel.MATCHES_ARTIFACT)
        mlflow.log_artifact(str(args.file), "label_studio")  # who has labelled what
    return run.info.run_id, sha256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = ap.add_subparsers(dest="action", required=True)
    p = actions.add_parser("export", help="write the files for Label Studio")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--image-url", default=IMAGE_URL, help="address of the KITTI tracking folder for Label Studio")
    p = actions.add_parser("import", help="read the JSON export of Label Studio")
    p.add_argument("--file", required=True, type=Path)
    p.add_argument("--kitti-root", default=None)
    for p in actions.choices.values():
        p.add_argument("--run", required=True, help="MLflow run of the selection")
        p.add_argument("--sha256", required=True, help="hash of its manifest")
        p.add_argument("--tracking-root", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    try:
        tracking_root = resolve_dataset_root("kitti_tracking", args.tracking_root)
        with tempfile.TemporaryDirectory() as tmp:
            manifest, matches = flywheel.fetch_manifest(args.run, args.sha256, Path(tmp))
            if args.action == "export":
                n = export_tasks(manifest, args.sha256, tracking_root, args.image_url, args.out)
                print(f"{n} tasks in {args.out / 'tasks.json'}")
            else:
                kitti_root = resolve_dataset_root("kitti", args.kitti_root)
                run_id, sha256 = import_review(manifest, matches, args, kitti_root, tracking_root)
                print(json.dumps({"run_id": run_id, "sha256": sha256}))
    except (DriveLeakageError, MlflowException, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
