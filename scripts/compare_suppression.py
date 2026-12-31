"""Would another suppression of overlapping boxes find more children? Rule: experiments/children-box-suppression/spec.yaml. CPU only.

    python scripts/compare_suppression.py boxes --weights <last.pt> --data <folder> --jaad <folder> --out <file.npz>    # once per model
    python scripts/compare_suppression.py compare --data <folder> --jaad <folder> --boxes seed42=<file.npz> seed43=<file.npz> --json <file>

``boxes`` saves every box of the class Pedestrian before any suppression, so the comparison needs no network. ``--data`` is that of
scripts/compare_persons.py; ``--jaad`` holds clips/ and annotations_repo/. Boxes are pixels x0, y0, x1, y1, origin in the top left corner.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compare_persons import (  # noqa: E402
    CONFIDENCE,
    DATASETS,
    INPUT,
    IOU,
    PERSON,
    RESAMPLES,
    match,
    read_persons,
)

LOWEST, EVERY, MIN_PX, SIGMA = 0.1, 10, 12, 0.5
BASE = "nms_0.45"
VARIANTS = ("nms_0.55", "nms_0.65", "nms_0.75", "nms_0.85", "soft_nms")
MIN_GAIN, MAX_FALSE = 5.0, 1.2


@dataclass(frozen=True)
class Person:
    box: tuple[float, float, float, float]
    age: str | None
    hidden: bool


def overlaps(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    shared = np.clip(np.minimum(box[2:4], others[:, 2:4]) - np.maximum(box[:2], others[:, :2]), 0, None).prod(1)
    return shared / ((box[2:4] - box[:2]).prod() + (others[:, 2:4] - others[:, :2]).prod(1) - shared)


def suppress(boxes: np.ndarray, how: str, confidence: float = CONFIDENCE) -> np.ndarray:
    """``boxes``: rows of x0, y0, x1, y1, confidence. -> the boxes that stay, by falling confidence"""
    left, kept = boxes[boxes[:, 4] >= confidence], []
    limit = None if how == "soft_nms" else float(how.removeprefix("nms_"))
    while len(left):
        best = left[:, 4].argmax()
        first = left[best]
        kept.append(first)
        left = np.delete(left, best, axis=0)
        overlap = overlaps(first, left)
        if limit is None:
            left = left.copy()
            left[:, 4] *= np.exp(-(overlap**2) / SIGMA)
            left = left[left[:, 4] >= confidence]
        else:
            left = left[overlap <= limit]
    return np.array(kept).reshape(-1, 5)


def read_jaad(annotations: Path) -> dict[str, dict[int, list[Person]]]:
    """Video -> every 10th frame with a person whose age is known -> all labelled persons in it."""
    ages = {
        p.get("id"): p.get("age")
        for f in annotations.glob("annotations_attributes/*.xml")
        for p in ET.parse(f).getroot().iter("pedestrian")
    }
    out = {}
    for f in sorted((annotations / "annotations").glob("*.xml")):
        frames: dict[int, list[Person]] = {}
        for box in ET.parse(f).getroot().iterfind("track/box"):
            frame = int(box.get("frame"))
            if frame % EVERY or box.get("outside") == "1":
                continue
            about = {a.get("name"): a.text for a in box.iter("attribute")}
            corners = tuple(float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            frames.setdefault(frame, []).append(Person(corners, ages.get(about.get("id")), about.get("occlusion") == "full"))
        if frames := {k: v for k, v in frames.items() if any(p.age for p in v)}:
            out[f.stem] = frames
    return out


def jaad_pictures(jaad: Path) -> Iterator[tuple[str, np.ndarray]]:
    clips = {p.stem: p for p in (jaad / "clips").rglob("video_*.mp4") if "__MACOSX" not in p.parts}
    for video, frames in read_jaad(jaad / "annotations_repo").items():
        capture, seen = cv2.VideoCapture(str(clips[video])), 0
        for frame in range(max(frames) + 1):
            if not capture.grab():
                break
            if frame in frames:
                seen += 1
                yield f"{video}/{frame}", capture.retrieve()[1]
        if seen != len(frames):
            raise ValueError(f"{video}: {seen} of {len(frames)} frames could be read")


def pictures(data: Path, jaad: Path) -> Iterator[tuple[str, np.ndarray]]:
    for dataset in DATASETS:
        for path in sorted((data / dataset / "images" / "val").iterdir()):
            yield f"{dataset}/{path.stem}", cv2.imread(str(path))
    yield from jaad_pictures(jaad)


def save_boxes(weights: Path, data: Path, jaad: Path, out: Path) -> None:
    from ultralytics import YOLO

    model, rows, names, sizes = YOLO(str(weights)), [], [], []
    for i, (name, picture) in enumerate(pictures(data, jaad)):
        # suppression at IoU 1 removes nothing
        r = model.predict(picture, imgsz=INPUT, conf=LOWEST, iou=1.0, max_det=30000, classes=[PERSON], device="cpu", verbose=False)[0].boxes
        rows += [np.c_[np.full(len(r), i), r.xyxy.numpy(), r.conf.numpy()]]
        names.append(name)
        sizes.append(picture.shape[:2])
        if i % 500 == 0:
            print(i, name, flush=True)
    np.savez_compressed(out, names=names, sizes=sizes, boxes=np.concatenate(rows))


def load_boxes(path: Path) -> tuple[dict[str, np.ndarray], dict[str, tuple[int, int]]]:
    """-> picture -> its boxes, picture -> (height, width)"""
    with np.load(path) as f:
        names, sizes, boxes = f["names"].tolist(), f["sizes"].tolist(), f["boxes"]
    parts = np.split(boxes[:, 1:], np.searchsorted(boxes[:, 0], range(1, len(names))))
    return dict(zip(names, parts, strict=True)), dict(zip(names, sizes, strict=True))


def false_persons(boxes: Mapping[str, np.ndarray], labelled: Mapping[str, np.ndarray], how: str, confidence: float) -> dict[str, float]:
    """Per picture, for each val set."""
    out: dict[str, list[int]] = {d: [] for d in DATASETS}
    for name, persons in labelled.items():
        out[name.split("/")[0]].append(match(suppress(boxes[name], how, confidence)[:, :4], persons)[1])
    return {d: float(np.mean(n)) for d, n in out.items()}


def children(boxes: Mapping, sizes: Mapping, truth: Mapping, how: str, confidence: float) -> tuple[np.ndarray, ...]:
    """For each time a child is seen: video, found, whether any box of the network lies on the child (it may be the box of another
    person beside the child), and whether one of them fits the child better than every other labelled person."""
    rows = []
    for v, (video, frames) in enumerate(truth.items()):
        for frame, persons in frames.items():
            name = f"{video}/{frame}"
            scale = INPUT / max(sizes[name])
            counted = [i for i, p in enumerate(persons) if p.age == "child" and not p.hidden and (p.box[3] - p.box[1]) * scale >= MIN_PX]
            if not counted:
                continue
            found, _ = match(suppress(boxes[name], how, confidence)[:, :4], np.array([p.box for p in persons]))
            raw = boxes[name][boxes[name][:, 4] >= CONFIDENCE]
            fit = np.array([overlaps(np.array(p.box), raw) for p in persons])  # persons x boxes
            for i in counted:
                on = fit[i] >= IOU
                rows.append((v, found[i], on.any(), (on & (fit.argmax(0) == i)).any()))
    return tuple(np.array(rows, int).reshape(-1, 4).T)


def compare(boxes: Mapping, sizes: Mapping, truth: Mapping, labelled: Mapping) -> dict:
    """One model: the baseline and every variant."""
    video, base, reachable, own = children(boxes, sizes, truth, BASE, CONFIDENCE)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(len(truth), size=len(truth)), minlength=len(truth))[video] for _ in range(RESAMPLES)]
    missed = base == 0
    out = {
        "child_rows": len(base),
        "child_videos": len(set(video)),
        "recall": float(base.mean()),
        "missed": int(missed.sum()),
        "missed_with_a_box": int((missed & (reachable == 1)).sum()),
        "ceiling_points": float((missed & (reachable == 1)).mean() * 100),
        "missed_with_an_own_box": int((missed & (own == 1)).sum()),  # added after the first results, not part of the rule
        "false_persons": false_persons(boxes, labelled, BASE, CONFIDENCE),
        "variants": {},
    }
    lower = [  # the baseline with less confidence, from high to low
        (c, false_persons(boxes, labelled, BASE, c), float(children(boxes, sizes, truth, BASE, c)[1].mean())) for c in np.arange(24, 9, -1) / 100
    ]
    for how in VARIANTS:
        found, false = children(boxes, sizes, truth, how, CONFIDENCE)[1], false_persons(boxes, labelled, how, CONFIDENCE)
        gains = [np.average(found - base, weights=w) * 100 for w in draws if w.sum()]
        same = [(CONFIDENCE, out["recall"])] + [(c, r) for c, f, r in lower if all(f[d] <= false[d] for d in DATASETS)]
        out["variants"][how] = {
            "recall": float(found.mean()),
            "gain_points": float((found - base).mean() * 100),
            "gain_ci95": np.percentile(gains, [2.5, 97.5]).tolist(),
            "false_persons": false,
            "baseline_with_less_confidence": {"confidence": float(same[-1][0]), "recall": same[-1][1]},
        }
    return out


def failures(result: Mapping, how: str) -> list[str]:
    """The conditions of the rule that a variant breaks for one model."""
    r, out = result["variants"][how], []
    if not (r["gain_points"] >= MIN_GAIN and r["gain_ci95"][0] > 0):
        out.append(f"children {r['gain_points']:+.1f} points, interval from {r['gain_ci95'][0]:+.1f}")
    for d in DATASETS:
        if not r["false_persons"][d] <= MAX_FALSE * result["false_persons"][d]:
            out.append(f"{d}: false persons per picture {result['false_persons'][d]:.3f} -> {r['false_persons'][d]:.3f}")
    if not r["recall"] > r["baseline_with_less_confidence"]["recall"]:
        out.append("no better than the baseline with less confidence")
    return out


def decide(results: Mapping[str, Mapping]) -> dict:
    failed = {how: {m: f for m, r in results.items() if (f := failures(r, how))} for how in VARIANTS}
    passed = [how for how in VARIANTS if not failed[how]]
    total = {how: sum(sum(r["variants"][how]["false_persons"].values()) for r in results.values()) for how in passed}
    return {
        "kept": min(passed, key=total.__getitem__, default=None),
        "hypothesis_wrong": not passed and all(r["ceiling_points"] < MIN_GAIN for r in results.values()),
        "failed": failed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = ap.add_subparsers(dest="step", required=True)
    for step, names in (("boxes", ("--weights", "--data", "--jaad", "--out")), ("compare", ("--data", "--jaad", "--json"))):
        p = steps.add_parser(step)
        for name in names:
            p.add_argument(name, required=True, type=Path)
    p.add_argument("--boxes", required=True, nargs="+", metavar="NAME=FILE")
    args = ap.parse_args(argv)
    if args.step == "boxes":
        save_boxes(args.weights, args.data, args.jaad, args.out)
        return 0
    truth, results = read_jaad(args.jaad / "annotations_repo"), {}
    for name, path in (pair.split("=", 1) for pair in args.boxes):
        boxes, sizes = load_boxes(Path(path))
        labelled = {
            n: read_persons(args.data / d / "labels" / "val" / f"{stem}.txt", w, h)
            for n, (h, w) in sizes.items() if (d := n.split("/")[0]) in DATASETS and (stem := n.split("/")[1])
        }  # fmt: skip
        counts = {d: sum(n.startswith(f"{d}/") for n in labelled) for d in DATASETS}
        if counts != DATASETS:
            raise ValueError(f"the rule needs the whole val sets {DATASETS}, found {counts}")
        results[name] = compare(boxes, sizes, truth, labelled)
    args.json.write_text(json.dumps({"models": results} | decide(results), indent=1))
    print(args.json.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
