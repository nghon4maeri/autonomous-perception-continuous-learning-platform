#!/usr/bin/env python
"""Does choosing new pictures by a strategy beat a random choice? The experiment of configs/training/frame_selection.yaml.

    python scripts/frame_selection.py pack --labels <bdd100k_labels.zip> --images <bdd100k_images_100k.zip> --out <folder>
    python scripts/frame_selection.py pick --inputs <folder> --work-dir <folder>       # GPU: scores the pool, picks
    python scripts/frame_selection.py train --inputs <folder> --strategy random --seed 42 --weights-dir <folder> --work-dir <folder>
    python scripts/frame_selection.py people --inputs <folder>      # the choice of configs/training/more_people.yaml, by labels
    python scripts/frame_selection.py pack-zod --labels <annotations.tar.gz> --pictures <folder> --inputs <folder>   # more_people_zod.yaml

``pack`` makes the small input files of the other two: the labels, the hashes of the pictures and nothing else. ``pick`` and
``train`` run on Kaggle (scripts/kaggle_job.py) and read the pictures from $APCL_DATA_ROOT/bdd100k/images. ``pick`` sees no
label. ``train`` trains YOLO11n on the KITTI train split plus the picked pictures and scores the last epoch on the official val
splits of BDD100K and KITTI; the results per picture (val_stats) stay with the run for the comparison.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from datasets.adapters.bdd100k import keyframes as kf  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from datasets.adapters.zod import keyframes as zod  # noqa: E402
from scripts.train_detection import ensure_dataset, labels_sha256, resolve_weights, split_hashes  # noqa: E402
from src.common.val_stats import ValStatsRecorder  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402
from src.perception.detection.trainer import (  # noqa: E402
    YOLOTrainer,
    _ultralytics_mlflow_off,
    describe_hardware,
)
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    resolve_tracking_uri,
    start_apcl_run,
)
from src.platform.training import frame_selection as fs  # noqa: E402

EXPERIMENT, TRIAL = "apcl/track-a/bdd100k-selection", "apcl/track-a/smoke-bdd100k-selection"
SETTINGS = REPO_ROOT / "configs" / "training" / "frame_selection.yaml"
PEOPLE = REPO_ROOT / "configs" / "training" / "more_people.yaml"
PEOPLE_ZOD = PEOPLE.with_name("more_people_zod.yaml")
PROFILE = "local-gpu"  # the full official split
LABELS, HASHES, PICKS, SCORES, BASE = "keyframes.json.gz", "bdd100k_sha256.json.gz", "picks.json", "scores.npz", "base.pt"
ZOD_LABELS, ZOD_HASHES = "zod_keyframes.json.gz", "zod_sha256.json.gz"  # of the chosen pictures only
PROTOCOL = "ultralytics-val mAP@0.5, conf 0.001, NMS IoU 0.7, 300 boxes, last epoch, official val split of BDD100K (3 classes)"
VAL = {"conf": 0.001, "iou": 0.7, "max_det": 300}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack(labels: Path, images: Path, out: Path) -> dict[str, int]:
    keyframes = kf.read_archive(labels)
    hashes = {}
    with zipfile.ZipFile(images) as z:
        for entry in z.namelist():
            path = Path(entry)
            if path.suffix == ".jpg" and path.parent.name in kf.SPLITS:
                hashes[f"{path.parent.name}/{path.name}"] = sha256(z.read(entry))
    wanted = {f"{s}/{n}.jpg" for s, names in keyframes.items() for n in names}
    if missing := sorted(wanted - hashes.keys()):
        raise ValueError(f"{len(missing)} labelled pictures are not in the archive, e.g. {missing[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    kf.save(keyframes, out / LABELS)
    content = json.dumps({n: hashes[n] for n in sorted(wanted)}, separators=(",", ":")).encode()
    (out / HASHES).write_bytes(gzip.compress(content, mtime=0))
    return {s: len(names) for s, names in keyframes.items()}


def pool_of(keyframes: Mapping[str, Mapping[str, kf.Keyframe]]) -> list[str]:
    """The train pictures whose recording is not in the val split."""
    val = {kf.recording_of(n) for n in keyframes["val"]}
    return sorted(n for n in keyframes["train"] if kf.recording_of(n) not in val)


def choose(names: Sequence[str], signals: Mapping[str, np.ndarray], vectors: np.ndarray, known: np.ndarray,
           settings: Mapping) -> tuple[dict[str, list[str]], np.ndarray]:
    """-> (strategy, or strategy-seed, -> names; which pictures passed the quality filter)"""
    good = (signals["brightness"] >= settings["pool"]["min_brightness"]) & (signals["sharpness"] >= settings["pool"]["min_sharpness"])
    pool, count = [n for n, g in zip(names, good, strict=True) if g], settings["budget"]
    scores = [None if np.isnan(s) else float(s) for s in signals["instability"][good]]
    picks = {f"random-{seed}": fs.pick_random(pool, count, seed) for seed in settings["seeds"]}
    picks["instability"] = fs.pick_highest(pool, scores, count)
    picks["novelty_diversity"] = fs.pick_spread(
        pool, fs.novelty(vectors[good], known), vectors[good], count, settings["novelty_diversity"]["min_distance"]
    )
    return picks, good


def describe(names: Sequence[str], keyframes: Mapping[str, kf.Keyframe]) -> dict[str, float]:
    """What a choice contains, by its labels. Only for the report: the choice is made already."""
    frames = [keyframes[n] for n in names]
    boxes = Counter(c for f in frames for c, _ in f.boxes)
    return {
        "pictures": len(frames), "without_objects": sum(not f.boxes for f in frames),
        "night": sum(f.timeofday == "night" for f in frames), "rain_or_snow": sum(f.weather in ("rainy", "snowy") for f in frames),
        "recordings": len({kf.recording_of(n) for n in names}), **{f"boxes_{c}": boxes[c] for c in YOLO_CLASSES},
    }


def choose_people(keyframes: Mapping[str, Mapping[str, kf.Keyframe]], settings: Mapping) -> dict[str, list[str]]:
    """Random pictures of the pool with a person of at least the given height. The same ones for every seed of the training."""
    least, seed = settings["people"]["min_height_px"], settings["seeds"][0]
    names = [n for n in pool_of(keyframes)
             if any(c == "Pedestrian" and y1 - y0 >= least for c, (_, y0, _, y1) in keyframes["train"][n].boxes)]
    return {"people": fs.pick_random(names, settings["budget"], seed)}


def choose_zod(pictures: Mapping[str, zod.Picture], settings: Mapping) -> list[str]:
    """Random pictures with a pedestrian or cyclist of at least the given height and nothing unclear that matters."""
    wanted = settings["zod"]
    names = sorted(n for n, p in pictures.items() if p.unclear_px <= wanted["max_unclear_px"]
                   and any(c != "Car" and y1 - y0 >= wanted["min_height_px"] for c, (_, y0, _, y1) in p.keyframe.boxes))
    return sorted(fs.pick_random(names, wanted["budget"], settings["seeds"][0]))


def pack_zod(labels: Path, pictures: Path, inputs: Path, settings: Mapping) -> dict[str, float]:
    """The labels and hashes of the chosen pictures, as two more input files of ``train``."""
    found = zod.read_archive(labels)
    names = choose_zod(found, settings)
    chosen = {n: found[n].keyframe for n in names}
    hashes = {f"{n}.jpg": sha256((pictures / f"{n}.jpg").read_bytes()) for n in names}
    kf.save({"train": chosen}, inputs / ZOD_LABELS)
    (inputs / ZOD_HASHES).write_bytes(gzip.compress(json.dumps(hashes, separators=(",", ":")).encode(), mtime=0))
    content = describe(names, chosen)
    return {k: content[k] for k in content if k == "pictures" or k.startswith("boxes_")}  # nothing is known about the rest


def picture_root(dataset: str = "bdd100k") -> Path:
    return resolve_dataset_root("kitti").parents[1] / dataset / "images"


def pick(inputs: Path, work: Path, settings: Mapping) -> str:
    from src.perception.detection.frame_signals import embeddings, flip_signals, load_dino

    keyframes, kitti = kf.load(inputs / LABELS), resolve_dataset_root("kitti")
    names = pool_of(keyframes)
    paths = [picture_root() / "train" / f"{n}.jpg" for n in names]
    train_ids = (kitti / "ImageSets" / "train.txt").read_text().split()
    known_paths = [kitti / "training" / "image_2" / f"{i}.png" for i in train_ids]
    base = sha256((inputs / BASE).read_bytes())
    if base != settings["instability"]["model_sha256"]:
        raise ValueError(f"{BASE} is not the model of run {settings['instability']['model_run']}")
    work.mkdir(parents=True, exist_ok=True)
    net = load_dino(work)  # first: it needs the network, the rest takes long
    with start_apcl_run(EXPERIMENT, "pick", track="A", dataset="bdd100k", split="train", source="real", tags={"step": "select"}) as run:
        log_required_params(
            split_hash=sha256("\n".join(names).encode()), seed=settings["seeds"][0], dataset_id="bdd100k", profile=PROFILE,
            model_config_hash=hash_config_file(SETTINGS), hardware=describe_hardware(True),
        )
        mlflow.log_params({"base_weights_sha256": base, "labels_sha256": sha256((inputs / LABELS).read_bytes()),
                           "model_run": settings["instability"]["model_run"], "pool": len(names), "budget": settings["budget"]})
        mlflow.log_artifact(str(SETTINGS))
        signals = flip_signals(inputs / BASE, paths, settings["instability"]["confidence"], "cuda")
        np.savez_compressed(work / SCORES, names=np.array(names), **signals)
        mlflow.log_artifact(str(work / SCORES))  # kept even if a later step fails
        vectors, known = embeddings(net, paths, "cuda"), embeddings(net, known_paths, "cuda")
        np.savez_compressed(work / SCORES, names=np.array(names), **signals, novelty=fs.novelty(vectors, known))
        mlflow.log_artifact(str(work / SCORES))
        picks, good = choose(names, signals, vectors, known, settings)
        mlflow.log_metrics({"pool_dropped": int((~good).sum()), "pool_without_boxes": int(np.isnan(signals["instability"]).sum())})
        mlflow.log_dict(picks, PICKS)
        mlflow.log_dict({name: describe(chosen, keyframes["train"]) for name, chosen in picks.items()}, "content.json")
    return run.info.run_id


def write_labels(frames: Mapping[str, kf.Keyframe], names: Sequence[str], pictures: Path, images: Path, labels: Path, prefix: str) -> None:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    width, height = kf.SIZE
    for n in names:
        if not (source := pictures / f"{n}.jpg").is_file():
            raise FileNotFoundError(source)
        (images / f"{prefix}{n}.jpg").symlink_to(source)
        (labels / f"{prefix}{n}.txt").write_text("\n".join(
            f"{YOLO_CLASSES.index(c)} {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
            for c, (x0, y0, x1, y1) in frames[n].boxes
        ))


def score(weights: Path, dataset_yaml: Path, imgsz: int, work: Path) -> tuple[dict[str, float], ValStatsRecorder]:
    from ultralytics import YOLO

    model, recorder = YOLO(str(weights)), ValStatsRecorder()
    model.add_callback("on_val_batch_end", recorder)
    with _ultralytics_mlflow_off():
        batch = max(1, 32 * 640**2 // imgsz**2)  # as many pixels at once as 32 pictures at 640
        results = model.val(data=str(dataset_yaml), imgsz=imgsz, batch=batch, workers=4, plots=False, verbose=False, device=0,
                            project=str(work), name="val", exist_ok=True, **VAL)
    metrics = {k: v for k, v in YOLOTrainer._extract_metrics(results).items() if k in ("mAP50", "mAP50_95")}
    return metrics | {f"AP50_{results.names[int(c)]}": float(a) for c, a in zip(results.box.ap_class_index, results.box.ap50, strict=True)}, recorder


def check_used(cache: Path, expected: int) -> None:
    """Ultralytics leaves out pictures that it cannot read, with a warning only. Its label cache lists the ones it used."""
    used = len(np.load(str(cache), allow_pickle=True).item()["labels"])  # written by the training of a moment ago
    if used != expected:
        raise RuntimeError(f"the training used {used} of {expected} pictures")


def train(inputs: Path, strategy: str, seed: int, weights_dir: str, work: Path, settings_file: Path, epochs: int | None,
          model: str | None = None) -> str:
    settings = yaml.safe_load(settings_file.read_text())
    todo = settings["training"]
    models = todo.get("models") or [todo["model"]]
    model = model or models[0]
    if model not in models or strategy not in settings["strategies"] or seed not in settings["seeds"]:
        raise ValueError(f"{settings_file.name} has no training of {model} with {strategy}, seed {seed}")
    keyframes, kitti = kf.load(inputs / LABELS), resolve_dataset_root("kitti")
    picks_file = (inputs / PICKS).read_bytes()
    names = json.loads(picks_file)[f"random-{seed}" if strategy == "random" else strategy]
    if len(names) != settings["budget"] or set(names) - set(pool_of(keyframes)):
        raise ValueError(f"{strategy}: the picks are not {settings['budget']} pictures of the pool")
    yolo, bdd = work / "yolo", work / "bdd100k"
    train_hash, val_hash, counts = split_hashes(kitti, PROFILE)
    dataset_yaml, _ = ensure_dataset(kitti, yolo, PROFILE, train_hash, val_hash, counts)
    write_labels(keyframes["train"], names, picture_root() / "train", yolo / "images" / "train", yolo / "labels" / "train", "bdd100k_")
    added, zod_params = len(names), {}
    if "zod" in settings:
        extra = kf.load(inputs / ZOD_LABELS)["train"]
        if len(extra) != settings["zod"]["budget"]:
            raise ValueError(f"{ZOD_LABELS} has {len(extra)} pictures, not {settings['zod']['budget']}")
        write_labels(extra, sorted(extra), picture_root("zod"), yolo / "images" / "train", yolo / "labels" / "train", "zod_")
        added, zod_params = added + len(extra), {"zod_labels_sha256": sha256((inputs / ZOD_LABELS).read_bytes())}
    write_labels(keyframes["val"], sorted(keyframes["val"]), picture_root() / "val", bdd / "images" / "val", bdd / "labels" / "val", "")
    (bdd / "dataset.yaml").write_text(yaml.safe_dump({"path": str(bdd), "train": "images/val", "val": "images/val", "names": dict(enumerate(YOLO_CLASSES))}))
    trial = {"experiment_name": TRIAL, "source": "fixture"} if epochs else {"experiment_name": settings.get("experiment", EXPERIMENT)}
    result = YOLOTrainer(model_name=model, profile=PROFILE).train(
        dataset_yaml=dataset_yaml, **trial, run_name=f"{strategy}-{model}-seed{seed}", split_hash=train_hash,
        val_split_hash=val_hash, config_path=REPO_ROOT / "configs" / "detection" / f"{model}_kitti.yaml", seed=seed, project_dir=work / "runs", weights=resolve_weights(model, weights_dir),
        extra_params={"epochs": epochs or todo["epochs"], "imgsz": todo["imgsz"], **({"batch": todo["batch"]} if "batch" in todo else {})},
        tags={"step": "train", "strategy": strategy, "added_dataset": "bdd100k, zod" if zod_params else "bdd100k"},
        data_params={"strategy": strategy, "picks_sha256": sha256(picks_file), "selection_config_hash": hash_config_file(settings_file),
                     "bdd100k_labels_sha256": sha256((inputs / LABELS).read_bytes()), "train_labels_sha256": labels_sha256(yolo, "train"),
                     "bdd100k_eval_protocol": PROTOCOL, **zod_params},
    )
    last = result.save_dir / "weights" / "last.pt"
    with mlflow.start_run(run_id=result.run_id), tempfile.TemporaryDirectory() as tmp:
        mlflow.log_artifact(str(last))  # before the checks: they must not cost the finished training
        check_used(yolo / "labels" / "train.cache", counts["train"] + added)
        for name, target, pictures in (("bdd100k", bdd / "dataset.yaml", len(keyframes["val"])), ("kitti", dataset_yaml, counts["val"])):
            metrics, recorder = score(last, target, todo["imgsz"], work)
            mlflow.log_metrics({f"last_{name}_{k}": v for k, v in metrics.items()})
            if recorder.stats is None or len(recorder.stats.images) != pictures:
                raise RuntimeError(f"{name}: not every one of the {pictures} val pictures was scored")
            recorder.stats.save(Path(tmp) / f"val_stats_{name}.npz")
            mlflow.log_artifact(str(Path(tmp) / f"val_stats_{name}.npz"))
            print(name, {k: round(v, 4) for k, v in metrics.items()}, flush=True)
    return result.run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = ap.add_subparsers(dest="step", required=True)
    p = steps.add_parser("pack")
    for name in ("--labels", "--images", "--out"):
        p.add_argument(name, required=True, type=Path)
    for step in ("pick", "train"):
        p = steps.add_parser(step)
        p.add_argument("--inputs", required=True, type=Path)
        p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--settings", type=Path, default=SETTINGS, help="the experiment, a file in configs/training")
    p.add_argument("--strategy", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--model", default=None, help="when the settings name several")
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--epochs", type=int, default=None, help="to try the script: goes to a smoke experiment")
    steps.add_parser("people").add_argument("--inputs", required=True, type=Path)
    p = steps.add_parser("pack-zod")
    for name in ("--labels", "--pictures", "--inputs"):
        p.add_argument(name, required=True, type=Path)
    args = ap.parse_args(argv)
    if args.step == "pack-zod":
        print(json.dumps(pack_zod(args.labels, args.pictures, args.inputs, yaml.safe_load(PEOPLE_ZOD.read_text()))))
        return 0
    if args.step == "pack":
        print(json.dumps(pack(args.labels, args.images, args.out)))
        return 0
    if args.step == "people":
        keyframes = kf.load(args.inputs / LABELS)
        picks = choose_people(keyframes, yaml.safe_load(PEOPLE.read_text()))
        with (args.inputs / PICKS).open("x") as f:  # never over the choice of another experiment
            json.dump(picks, f)
        print(json.dumps({name: describe(chosen, keyframes["train"]) for name, chosen in picks.items()}))
        return 0
    cuda = torch.cuda.is_available()
    print(f"torch.cuda.is_available() = {cuda}")
    if not cuda:
        print("error: this step needs a GPU", file=sys.stderr)
        return 2
    os.environ["MLFLOW_TRACKING_URI"] = resolve_tracking_uri()
    work = args.work_dir.expanduser().resolve()
    if args.step == "pick":
        run_id = pick(args.inputs, work, yaml.safe_load(SETTINGS.read_text()))
    else:
        try:
            run_id = train(args.inputs, args.strategy, args.seed, args.weights_dir, work, args.settings, args.epochs, args.model)
        finally:  # the picture cache alone has 2.8 MB for each picture of 1280 x 720, and the next training needs the disk
            for folder in ("runs", "yolo", "bdd100k"):
                shutil.rmtree(work / folder, ignore_errors=True)
    print(json.dumps({"run_id": run_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
