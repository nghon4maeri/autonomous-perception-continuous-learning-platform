#!/usr/bin/env python
"""Judge trained detectors on the recorded CARLA scenarios, each as a separate MLflow run that the promotion gate reads.

    set -a; . ./.env; set +a
    python scripts/run_scenarios.py --run <training run id> [...]
    python scripts/run_scenarios.py --lidar-run <run of the 3D detector>            # the LiDAR alone, with a perfect camera
    python scripts/run_scenarios.py --lidar-run <3D run> --run <training run id>    # the whole chain

With --lidar-run the boxes of the LiDAR come from that model and not from the truth. The gate does not count such runs.

The recordings come from scripts/record_carla.py; CARLA itself need not run. The rules: src/platform/simulation/judge.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts.run_lidar_detector import load_model, min_confidence  # noqa: E402
from src.common.types import Detection  # noqa: E402
from src.perception.detection.pointpillars import ego_boxes  # noqa: E402
from src.perception.detection.trainer import _git_commit, describe_hardware  # noqa: E402
from src.platform.fusion.rig import Rig  # noqa: E402
from src.platform.simulation import judge as rules  # noqa: E402
from src.platform.simulation.scenario import Scenario  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)

EXPERIMENT = "apcl/track-a/carla-scenarios"
RIG = REPO_ROOT / rules.RIG


def detector(weights: Path, imgsz: int) -> rules.Detector:
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(pictures: Sequence[Path]) -> list[list[Detection]]:
        out = []
        for picture in pictures:
            (found,) = model.predict(str(picture), imgsz=imgsz, conf=rules.MIN_CONFIDENCE, verbose=False)
            out.append([
                Detection(int(c), model.names[int(c)], float(p), tuple(b)) for b, c, p in
                zip(found.boxes.xyxy.tolist(), found.boxes.cls.tolist(), found.boxes.conf.tolist(), strict=True)
            ])
        return out

    return detect


def detector_3d(run_id: str, rig: Rig) -> rules.Detector3D:
    model = load_model(run_id, "cuda" if torch.cuda.is_available() else "cpu")
    model.min_score = min_confidence(rig)  # as in the live program
    camera = rig.to_camera()
    return lambda points: ego_boxes(model, points, camera, rig.classes, rig.road_z)


def load_recordings(root: Path, name: str) -> list[rules.Recording]:
    missing = [s for s in rules.SCENARIOS if not (root / s / name / "metadata.json").is_file()]
    if missing:
        raise FileNotFoundError(f"{root}: no recording {name} of {', '.join(missing)}; run scripts/record_carla.py")
    recordings = [rules.Recording.load(root / s / name) for s in rules.SCENARIOS]
    for s, recording in zip(rules.SCENARIOS, recordings, strict=True):
        now = Scenario.load(REPO_ROOT / f"configs/carla/scenarios/{s}.yaml")
        if recording.metadata.get("outages", []) != [o.model_dump() for o in now.outages]:
            raise ValueError(f"{recording.folder} has other sensor outages than the scenario file; record it again")
    return recordings


def run_one(
    run_id: str | None, recordings: Sequence[rules.Recording], name: str, experiment: str = EXPERIMENT, lidar_run: str | None = None,
) -> tuple[str, list]:
    """``run_id``: the camera model, or None for a camera that finds everything (then ``lidar_run`` is judged alone).
    -> (id of the new run, verdicts)"""
    evaluated = run_id or lidar_run
    if evaluated is None:
        raise ValueError("a camera model or a 3D detector is needed")
    params, rig = mlflow.get_run(evaluated).data.params, Rig.load(RIG)
    if run_id is None:  # the perfect camera would sort out the false persons of the LiDAR and confirm the weak ones
        rig = rig.model_copy(update={"camera_check": False})
    details = {"rules": rules.RULES}
    if lidar_run is not None:
        details = {"rules": rules.CHAIN_RULES, "lidar_run": lidar_run, "lidar_min_confidence": min_confidence(rig),
                   "camera_check": rig.camera_check, "camera": "model" if run_id else "true boxes"}
    with tempfile.TemporaryDirectory() as tmp:
        if run_id is not None:
            weights = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="best.pt", dst_path=tmp))
            details["weights_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
        with start_apcl_run(
            experiment, f"scenarios-{params['model']}-seed{params['seed']}", track="A", dataset="carla", split="test",
            source="carla", tags={"evaluated_run": evaluated},
        ) as run:
            hashes = "".join(r.sha256(with_scans=lidar_run is not None) for r in recordings)
            log_required_params(
                split_hash=hashlib.sha256(hashes.encode()).hexdigest()[:16],
                seed=int(params["seed"]), dataset_id="carla", profile=name, model_config_hash=hash_config_file(RIG),
                hardware=describe_hardware(torch.cuda.is_available()),
            )
            mlflow.log_params({
                "model": params["model"], "git_commit": _git_commit(), **details,
                "scenarios": ",".join(rules.SCENARIOS), "carla_version": recordings[0].metadata["carla_version"],
            })
            detect = detector(weights, int(params["train_imgsz"])) if run_id is not None else None
            detect_3d = detector_3d(lidar_run, rig) if lidar_run is not None else None
            verdicts = [rules.judge(r, detect or rules.true_camera(r), rig, detect_3d) for r in recordings]
            mlflow.log_metrics({
                "scenarios_failed": sum(not v.passed for v in verdicts),
                **{f"{v.scenario}_{k}": n for v in verdicts for k, n in v.numbers.items() if n is not None},
            })
            mlflow.log_dict({"verdicts": [dataclasses.asdict(v) | {"passed": v.passed} for v in verdicts]}, "scenarios.json")
            mlflow.log_artifact(str(RIG))
            return run.info.run_id, verdicts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", nargs="+", default=[], help="training run ids (artifact best.pt)")
    ap.add_argument("--lidar-run", default=None, help="run of the 3D detector that gives the LiDAR boxes; without --run it is judged alone")
    ap.add_argument("--recording", default=rules.RECORDING, help=f"the gate counts only {rules.RECORDING}")
    ap.add_argument("--carla-root", default=None)
    args = ap.parse_args(argv)
    if not args.run and args.lidar_run is None:
        ap.error("--run or --lidar-run is needed")
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")
    mlflow.set_tracking_uri(resolve_tracking_uri())
    try:
        recordings = load_recordings(resolve_dataset_root("carla", args.carla_root), args.recording)
        for source in args.run or [None]:
            run_id, verdicts = run_one(source, recordings, args.recording, lidar_run=args.lidar_run)
            for v in verdicts:
                print(json.dumps({"model": source or args.lidar_run, "judged_by": run_id, "scenario": v.scenario, "passed": v.passed,
                                  **v.numbers, "failures": v.failures}), flush=True)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
