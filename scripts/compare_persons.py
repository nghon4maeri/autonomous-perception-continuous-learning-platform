"""Compare two camera models on the persons they find, and apply the rule of experiments/zod-pictures/spec.yaml.

    python scripts/compare_persons.py score --weights <last.pt> --data <folder> --out <folder>   # on the CPU, both val sets
    python scripts/compare_persons.py compare --data <folder> --base '<folder>/{}' --new '<folder>/{}' --json <file>

``--data`` holds kitti/ and bdd100k/, each with images/val, labels/val (YOLO format) and one YAML file for Ultralytics; ``{}`` in
--base and --new stands for these two names.

A labelled person is found when a box of the class Pedestrian with confidence 0.25 or more overlaps it with IoU 0.5 or more. The boxes take
their person in the order of confidence, each person once. Every other such box is a false person, also on a cyclist, on a group without a
label or in a DontCare region of KITTI: the same for both models. Heights are those at an input of 640; a group has its lower edge
and not its upper one. mAP50 is over the three classes. Boxes are in pixels of the picture, origin in the top left corner.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets.adapters.bdd100k.keyframes import recording_of  # noqa: E402
from datasets.adapters.kitti.drives import load_object_drive_map  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.common.val_stats import ValStats, ValStatsRecorder  # noqa: E402
from src.perception.detection.data_adapter import YOLO_CLASSES  # noqa: E402

DATASETS = {"kitti": 3769, "bdd100k": 10000}  # pictures of the whole val set
PERSON, CONFIDENCE, IOU, INPUT = YOLO_CLASSES.index("Pedestrian"), 0.25, 0.5, 640
GROUPS = {"under_12": (0, 12), "12_32": (12, 32), "32_100": (32, 100), "over_100": (100, float("inf"))}
RESAMPLES = 1000


def match(boxes: np.ndarray, persons: np.ndarray) -> tuple[np.ndarray, int]:
    """``boxes`` in the order of confidence, both as x0, y0, x1, y1. -> which persons are found, number of false persons"""
    found, false = np.zeros(len(persons), bool), 0
    if not len(persons):
        return found, len(boxes)
    areas = (persons[:, 2:] - persons[:, :2]).prod(1)
    for box in boxes:
        shared = np.clip(np.minimum(box[2:], persons[:, 2:]) - np.maximum(box[:2], persons[:, :2]), 0, None).prod(1)
        overlap = shared / ((box[2:] - box[:2]).prod() + areas - shared)
        overlap[found] = 0
        best = overlap.argmax()
        if overlap[best] >= IOU:
            found[best] = True
        else:
            false += 1
    return found, false


def read_boxes(folder: Path) -> dict[str, np.ndarray]:
    """The persons in the predictions.json of Ultralytics, whose classes start at 1. -> picture -> boxes by falling confidence"""
    rows: dict[str, list] = {}
    for r in json.loads((folder / "predictions.json").read_text()):
        if r["category_id"] == PERSON + 1 and r["score"] >= CONFIDENCE:
            x, y, w, h = r["bbox"]
            rows.setdefault(Path(r["file_name"]).stem, []).append((r["score"], x, y, x + w, y + h))
    return {name: np.array(sorted(v, reverse=True))[:, 1:] for name, v in rows.items()}


def read_persons(label: Path, width: int, height: int) -> np.ndarray:
    lines = label.read_text().splitlines() if label.exists() else []
    rows = np.array([line.split() for line in lines], float).reshape(-1, 5)
    rows = rows[rows[:, 0] == PERSON][:, 1:] * [width, height, width, height]
    return np.c_[rows[:, :2] - rows[:, 2:] / 2, rows[:, :2] + rows[:, 2:] / 2]


def with_interval(new: float, base: float, resampled: list[float]) -> dict[str, float | list[float]]:
    return {"base": base, "new": new, "gain_points": (new - base) * 100, "gain_ci95": (np.percentile(resampled, [2.5, 97.5]) * 100).tolist()}


def compare(dataset: str, data: Path, base: Path, new: Path) -> dict:
    """Intervals come from resampling whole drives (KITTI) or recordings (BDD100K)."""
    if dataset == "kitti":
        mapping = resolve_dataset_root("kitti") / "devkit" / "mapping"
        source = load_object_drive_map(mapping / "train_mapping.txt", mapping / "train_rand.txt").__getitem__
    else:
        source = recording_of
    predicted = [read_boxes(folder) for folder in (base, new)]
    pictures, none = sorted((data / dataset / "images" / "val").iterdir()), np.zeros((0, 4))
    persons, false = [], []  # source, height, found by base, found by new | source, false persons of base, of new
    for picture in pictures:
        height, width = cv2.imread(str(picture)).shape[:2]
        labelled = read_persons(data / dataset / "labels" / "val" / f"{picture.stem}.txt", width, height)
        results = [match(p.get(picture.stem, none), labelled) for p in predicted]
        false.append((source(picture.stem), *(n for _, n in results)))
        scale = INPUT / max(width, height)
        persons += [(source(picture.stem), (y1 - y0) * scale, *(found[i] for found, _ in results)) for i, (_, y0, _, y1) in enumerate(labelled)]
    sources = np.unique([s for s, *_ in false])
    rng = np.random.default_rng(0)
    weights = [np.bincount(rng.integers(len(sources), size=len(sources)), minlength=len(sources)) for _ in range(RESAMPLES)]
    index, rows = np.searchsorted(sources, [s for s, *_ in persons]), np.array([r for _, *r in persons], float)
    out: dict = {"pictures": len(pictures), "sources": len(sources), "recall": {}}
    for name, (low, high) in GROUPS.items():
        inside = (rows[:, 0] >= low) & (rows[:, 0] < high)
        gain, at = rows[inside, 2] - rows[inside, 1], index[inside]
        out["recall"][name] = {"persons": int(inside.sum())} | with_interval(
            rows[inside, 2].mean(), rows[inside, 1].mean(), [np.average(gain, weights=w[at]) for w in weights if w[at].sum()])
    stats = [ValStats.load(folder / "val_stats.npz") for folder in (base, new)]
    names = [[Path(str(i)).stem for i in s.images] for s in stats]
    if names[0] != names[1] or sorted(names[0]) != [p.stem for p in pictures]:
        raise ValueError(f"{dataset}: the two models were not scored on the same {len(pictures)} pictures")
    at = np.searchsorted(sources, [source(n) for n in names[0]])
    out["map50"] = with_interval(stats[1].map50(), stats[0].map50(), [stats[1].map50(w[at]) - stats[0].map50(w[at]) for w in weights[:300]])
    out["false_persons_per_picture"] = dict(zip(("base", "new"), np.mean([n for _, *n in false], axis=0).tolist(), strict=True))
    return out


def failures(results: dict[str, dict]) -> list[str]:
    """The conditions of experiments/zod-pictures/spec.yaml that do not hold. The measured values decide, not their intervals."""
    out = []
    for dataset in DATASETS:
        r = results[dataset]
        gains = {n: r["recall"][n]["gain_points"] for n in GROUPS} | {"mAP50": r["map50"]["gain_points"]}
        for name, least in (("12_32", 3), ("32_100", -1), ("over_100", -1), ("mAP50", -1)):
            if not gains[name] >= least:
                out.append(f"{dataset}: {name} changes by {gains[name]:+.2f} points, needed {least:+d}")
        false = r["false_persons_per_picture"]
        if not false["new"] <= 1.2 * false["base"]:
            out.append(f"{dataset}: false persons per picture {false['base']:.3f} -> {false['new']:.3f}, more than 20% more")
    return out


def score(weights: Path, data: Path, out: Path) -> None:
    from ultralytics import YOLO

    from scripts.frame_selection import VAL
    from src.perception.detection.trainer import YOLOTrainer, _ultralytics_mlflow_off

    for dataset in DATASETS:
        model, recorder = YOLO(str(weights)), ValStatsRecorder()
        model.add_callback("on_val_batch_end", recorder)
        settings, = (data / dataset).glob("*.yaml")
        with _ultralytics_mlflow_off():
            results = model.val(data=str(settings), imgsz=INPUT, batch=8, workers=3, plots=False, verbose=False, device="cpu",
                                save_json=True, project=str(out), name=dataset, exist_ok=True, **VAL)
        recorder.stats.save(out / dataset / "val_stats.npz")
        metrics = YOLOTrainer._extract_metrics(results) | {
            f"AP50_{results.names[int(c)]}": float(a) for c, a in zip(results.box.ap_class_index, results.box.ap50, strict=True)}
        (out / dataset / "metrics.json").write_text(json.dumps(metrics))
        print(dataset, metrics, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = ap.add_subparsers(dest="step", required=True)
    for step, names in (("score", ("--weights", "--data", "--out")), ("compare", ("--data", "--json"))):
        p = steps.add_parser(step)
        for name in names:
            p.add_argument(name, required=True, type=Path)
    for name in ("--base", "--new"):
        p.add_argument(name, required=True, help="folder with the output of score, {} stands for the dataset")
    args = ap.parse_args(argv)
    if args.step == "score":
        score(args.weights.resolve(), args.data.resolve(), args.out.resolve())
        return 0
    results = {d: compare(d, args.data, Path(args.base.format(d)), Path(args.new.format(d))) for d in DATASETS}
    if part := {d: r["pictures"] for d, r in results.items() if r["pictures"] != DATASETS[d]}:
        raise ValueError(f"the rule needs the whole val sets {DATASETS}, found {part}")
    failed = failures(results)
    args.json.write_text(json.dumps(results | {"passed": not failed, "failed": failed}, indent=1))
    print(args.json.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
