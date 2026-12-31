#!/usr/bin/env python
"""Train the camera model on pictures from CARLA and score it on real streets. Rule: experiments/sim-to-real/spec.yaml.

    python scripts/train_sim_to_real.py pack --drives <folder of record_carla_drives.py> --pictures randomized --out <folder>
    python scripts/train_sim_to_real.py train --inputs <folder> --arm carla_dr --seed 42 --weights-dir <folder> --work-dir <folder>

``pack`` gives the pictures the noise of a camera (configs/training/sim_to_real.yaml) and writes <out>/carla_<pictures>.tar. ``train`` runs in
a job of scripts/colab_job.py with that file, keyframes.json.gz, bdd100k_sha256.json.gz and picks.json (scripts/frame_selection.py) as inputs. All arms
are scored alike: last epoch, official val splits of KITTI and BDD100K. Both steps stop when a map, a person or a vehicle is also in the
scenarios of the gate (configs/carla/scenarios).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import mlflow  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from datasets.adapters.bdd100k import keyframes as kf  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from scripts import frame_selection as sel  # noqa: E402
from scripts.train_detection import ensure_dataset, labels_sha256, resolve_weights, split_hashes  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.perception.detection.trainer import YOLOTrainer  # noqa: E402
from src.perception.domain.randomizer import (  # noqa: E402
    DomainRandomizer,
    Drive,
    Recording,
    check_apart,
    gate_scenarios,
)
from src.platform.tracking.mlflow_helpers import hash_config_file, resolve_tracking_uri  # noqa: E402

SETTINGS = REPO_ROOT / "configs/training/sim_to_real.yaml"
GATE = REPO_ROOT / "configs/carla/scenarios"
TRIAL, PLAN = "apcl/track-a/smoke-sim-to-real", "plan.json"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive_name(pictures: str) -> str:
    return f"carla_{pictures}.tar"


def pack(folder: Path, pictures: str, out: Path) -> dict[str, int]:
    """The whole arm or nothing: an arm with fewer pictures than the other would not be a fair comparison."""
    settings = Recording.load(SETTINGS)
    randomizer, scenarios = DomainRandomizer(settings), gate_scenarios(GATE)
    made_by = {json.dumps(json.loads(m.read_text())["made_by"], sort_keys=True) for m in sorted(folder.glob("*/metadata.json"))}  # both arms
    if len(made_by) != 1:
        raise ValueError(f"{folder} must hold drives of one recorder and one CARLA, not of {len(made_by)}")
    drives, labels = randomizer.plan(pictures), dict.fromkeys(YOLO_CLASSES, 0)
    out.mkdir(parents=True, exist_ok=True)
    target = out / archive_name(pictures)
    partial = target.with_suffix(".partial")

    def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))

    if target.exists():
        raise FileExistsError(target)
    with tarfile.open(partial, "w") as tar:
        blueprints: set[str] = set()
        for drive in drives:
            source = folder / drive.name
            metadata = json.loads((source / "metadata.json").read_text())
            if Drive.model_validate(metadata["drive"]) != drive:
                raise ValueError(f"{source} was recorded with other settings")
            check_apart(scenarios, [drive.map], metadata["blueprints"], [drive.name])
            blueprints |= set(metadata["blueprints"])
            for i in range(settings.pictures_per_drive):
                picture = cv2.imread(str(source / "rgb" / f"{i:04d}.png"))
                if picture is None:
                    raise ValueError(f"{source}: no picture {i}")
                text = (source / "labels" / f"{i:04d}.txt").read_text()
                for line in text.splitlines():
                    labels[YOLO_CLASSES[int(line.split()[0])]] += 1
                add(tar, f"images/carla_{drive.name}_{i:04d}.jpg", randomizer.jpeg(picture, drive, i))
                add(tar, f"labels/carla_{drive.name}_{i:04d}.txt", text.encode())
        add(tar, PLAN, json.dumps({"drives": [d.model_dump() for d in drives], "blueprints": sorted(blueprints), "made_by": json.loads(made_by.pop())}).encode())
    partial.rename(target)
    return {"pictures": len(drives) * settings.pictures_per_drive, **labels}


def unpack(archive: Path, pictures: str, target: Path) -> tuple[int, str, dict[str, str]]:
    """Adds the pictures to the train split of the YOLO dataset ``target``. -> (their number, hash of drives and labels, what recorded them)"""
    settings = Recording.load(SETTINGS)
    with tarfile.open(archive) as tar:
        plan = json.loads(tar.extractfile(PLAN).read())
        drives = [Drive.model_validate(d) for d in plan["drives"]]
        if drives != DomainRandomizer(settings).plan(pictures):
            raise ValueError(f"{archive.name} was made with other settings")
        check_apart(gate_scenarios(GATE), [d.map for d in drives], plan["blueprints"], [d.name for d in drives])
        count = {"images": 0, "labels": 0}
        content = hashlib.sha256(json.dumps(plan["drives"], sort_keys=True).encode())
        for kind in count:
            (target / kind / "train").mkdir(parents=True, exist_ok=True)
        for entry in tar:
            folder, _, name = entry.name.rpartition("/")
            if folder in count:
                data = tar.extractfile(entry).read()
                (target / folder / "train" / Path(name).name).write_bytes(data)
                if folder == "labels":  # always in the order of the plan
                    content.update(name.encode() + b"\0" + data + b"\0")
                count[folder] += 1
    wanted = len(drives) * settings.pictures_per_drive
    if set(count.values()) != {wanted}:
        raise ValueError(f"{archive.name} has {count}, not {wanted} of each")
    return wanted, content.hexdigest()[:16], plan["made_by"]


def train(inputs: Path, arm: str, seed: int, weights_dir: str, work: Path, epochs: int | None) -> str:
    settings = yaml.safe_load(SETTINGS.read_text())
    if arm not in settings["arms"] or seed not in settings["seeds"]:
        raise ValueError(f"{SETTINGS.name} has no training {arm} with seed {seed}")
    pictures, real, todo = settings["arms"][arm]["pictures"], settings["arms"][arm]["real"], settings["training"]
    keyframes, kitti = kf.load(inputs / sel.LABELS), resolve_dataset_root("kitti")
    yolo, bdd = work / "yolo", work / "bdd100k"
    train_hash, val_hash, counts = split_hashes(kitti, sel.PROFILE)
    dataset_yaml, _ = ensure_dataset(kitti, yolo, sel.PROFILE, train_hash, val_hash, counts)
    learned = yolo if real else work / "carla"
    archive = inputs / archive_name(pictures)
    expected, drives_hash, made_by = unpack(archive, pictures, learned)
    params = {"arm": arm, "carla_sha256": sha256(archive), "carla_drives_hash": drives_hash, "selection_config_hash": hash_config_file(SETTINGS),
              "bdd100k_eval_protocol": sel.PROTOCOL, "bdd100k_labels_sha256": sha256(inputs / sel.LABELS), "carla_version": made_by["carla"],
              "recorder_sha256": made_by["recorder_sha256"]}
    if real:
        params["picks_sha256"] = sha256(inputs / sel.PICKS)
        if params["picks_sha256"] != settings["picks_sha256"]:
            raise ValueError(f"{sel.PICKS} is not the choice the baseline learned from")
        names = json.loads((inputs / sel.PICKS).read_text())["people"]
        if set(names) - set(sel.pool_of(keyframes)):
            raise ValueError("the picks are not from the train split")
        sel.write_labels(keyframes["train"], names, sel.picture_root() / "train", yolo / "images" / "train", yolo / "labels" / "train", "bdd100k_")
        expected += counts["train"] + len(names)
    names_of_classes = dict(enumerate(YOLO_CLASSES))
    learned_yaml = work / f"{arm}.yaml"
    learned_yaml.write_text(yaml.safe_dump({  # the scores on KITTI val after each epoch are only shown: the last epoch counts
        "path": str(work), "train": str(learned / "images" / "train"), "val": str(yolo / "images" / "val"), "names": names_of_classes}))
    sel.write_labels(keyframes["val"], sorted(keyframes["val"]), sel.picture_root() / "val", bdd / "images" / "val", bdd / "labels" / "val", "")
    (bdd / "dataset.yaml").write_text(yaml.safe_dump({"path": str(bdd), "train": "images/val", "val": "images/val", "names": names_of_classes}))
    model = todo["model"]
    trial = {"experiment_name": TRIAL, "source": "fixture"} if epochs else {"experiment_name": settings["experiment"], "source": "real" if real else "carla"}
    result = YOLOTrainer(model_name=model, profile=sel.PROFILE).train(
        dataset_yaml=learned_yaml, **trial, run_name=f"{arm}-{model}-seed{seed}", split_hash=train_hash if real else drives_hash, val_split_hash=val_hash,
        config_path=REPO_ROOT / "configs" / "detection" / f"{model}_kitti.yaml", seed=seed, project_dir=work / "runs",
        weights=resolve_weights(model, weights_dir), extra_params={"epochs": epochs or todo["epochs"], "imgsz": todo["imgsz"]},
        dataset="kitti" if real else "carla", tags={"step": "train", "arm": arm, "added_dataset": "bdd100k, carla" if real else "none"},
        data_params=params | {"train_labels_sha256": labels_sha256(learned, "train")},
    )
    last = result.save_dir / "weights" / "last.pt"
    with mlflow.start_run(run_id=result.run_id), tempfile.TemporaryDirectory() as tmp:
        mlflow.log_artifact(str(last))  # before the checks: they must not cost the finished training
        mlflow.log_artifact(str(SETTINGS))
        sel.check_used(learned / "labels" / "train.cache", expected)
        for name, target, count in (("bdd100k", bdd / "dataset.yaml", len(keyframes["val"])), ("kitti", dataset_yaml, counts["val"])):
            metrics, recorder = sel.score(last, target, todo["imgsz"], work)
            mlflow.log_metrics({f"last_{name}_{k}": v for k, v in metrics.items()})
            if recorder.stats is None or len(recorder.stats.images) != count:
                raise RuntimeError(f"{name}: not every one of the {count} val pictures was scored")
            recorder.stats.save(Path(tmp) / f"val_stats_{name}.npz")
            mlflow.log_artifact(str(Path(tmp) / f"val_stats_{name}.npz"))
            print(name, {k: round(v, 4) for k, v in metrics.items()}, flush=True)
    return result.run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = ap.add_subparsers(dest="step", required=True)
    p = steps.add_parser("pack")
    p.add_argument("--drives", required=True, type=Path)
    p.add_argument("--pictures", required=True, choices=["plain", "randomized"])
    p.add_argument("--out", required=True, type=Path)
    p = steps.add_parser("train")
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=None, help="to try the script: goes to a smoke experiment")
    args = ap.parse_args(argv)
    if args.step == "pack":
        print(json.dumps(pack(args.drives, args.pictures, args.out)))
        return 0
    if not torch.cuda.is_available():
        print("error: this step needs a GPU", file=sys.stderr)
        return 2
    os.environ["MLFLOW_TRACKING_URI"] = resolve_tracking_uri()
    work = args.work_dir.expanduser().resolve()
    try:
        print(json.dumps({"run_id": train(args.inputs, args.arm, args.seed, args.weights_dir, work, args.epochs)}))
    finally:  # the next training needs the disk
        for folder in ("runs", "yolo", "bdd100k", "carla"):
            shutil.rmtree(work / folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
