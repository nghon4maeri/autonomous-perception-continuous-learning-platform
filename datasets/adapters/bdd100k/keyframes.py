"""The labelled pictures of BDD100K (one per video, second 10) from the official ``bdd100k_labels.zip``, in the classes of KITTI.

The archive has one JSON file per picture, ``100k/<split>/<name>.json``. Boxes are pixels x0, y0, x1, y1, origin in the top
left corner, pictures are 1280 x 720. BDD100K labels a rider and the bike below separately, KITTI draws one Cyclist around both.
So each rider is joined with the bike or motor that shares the most area with it, at least a tenth of the rider's box. With a
bike the two become one Cyclist. A rider on a motor or without a partner, a bike without a rider and every other category get no
label, as KITTI gives none to trucks and trams in this project.
"""

from __future__ import annotations

import gzip
import json
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPLITS = ("train", "val")  # the official test labels are empty
SIZE = (1280, 720)
CLASSES = {"car": "Car", "person": "Pedestrian"}
CYCLIST, RIDER, BIKE, MOTOR = "Cyclist", "rider", "bike", "motor"
MIN_SHARED = 0.1

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Keyframe:
    weather: str
    timeofday: str
    boxes: tuple[tuple[str, Box], ...]  # (class of KITTI, box)


def recording_of(name: str) -> str:
    """Pictures with the same first part of the name seem to come from the same recording."""
    return name.split("-")[0]


def _shared(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _cyclists(riders: list[Box], vehicles: list[tuple[str, Box]]) -> list[Box]:
    pairs = sorted(
        ((_shared(r, v), i, j) for i, r in enumerate(riders) for j, (_, v) in enumerate(vehicles)), reverse=True
    )
    out, used_riders, used_vehicles = [], set(), set()
    for shared, i, j in pairs:
        r, (kind, v) = riders[i], vehicles[j]
        if i in used_riders or j in used_vehicles or shared < MIN_SHARED * (r[2] - r[0]) * (r[3] - r[1]) or not shared:
            continue
        used_riders.add(i)
        used_vehicles.add(j)
        if kind == BIKE:
            out.append((min(r[0], v[0]), min(r[1], v[1]), max(r[2], v[2]), max(r[3], v[3])))
    return out


def read_keyframe(raw: Mapping[str, Any]) -> Keyframe:
    """One label file of the archive."""
    if len(raw["frames"]) != 1:
        raise ValueError(f"{raw['name']}: {len(raw['frames'])} frames, expected 1")
    found: dict[str, list[Box]] = {}
    for o in raw["frames"][0]["objects"]:
        if "box2d" not in o:  # lanes and drivable areas
            continue
        b = o["box2d"]
        x0, x1 = (min(max(float(b[k]), 0.0), SIZE[0]) for k in ("x1", "x2"))
        y0, y1 = (min(max(float(b[k]), 0.0), SIZE[1]) for k in ("y1", "y2"))
        if x0 < x1 and y0 < y1:
            found.setdefault(o["category"], []).append((x0, y0, x1, y1))
    boxes = [(ours, b) for theirs, ours in CLASSES.items() for b in found.get(theirs, [])]
    vehicles = [(kind, b) for kind in (BIKE, MOTOR) for b in found.get(kind, [])]
    boxes += [(CYCLIST, b) for b in _cyclists(found.get(RIDER, []), vehicles)]
    return Keyframe(raw["attributes"]["weather"], raw["attributes"]["timeofday"], tuple(boxes))


def _raw_labels(path: Path, splits: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    with zipfile.ZipFile(path) as z:
        for entry in z.namelist():
            parts = entry.split("/")
            if len(parts) == 3 and parts[1] in splits and entry.endswith(".json"):
                raw = json.loads(z.read(entry))
                if raw["name"] != Path(entry).stem:
                    raise ValueError(f"{entry} describes the picture {raw['name']}")
                yield parts[1], raw


def read_archive(path: Path) -> dict[str, dict[str, Keyframe]]:
    """``bdd100k_labels.zip`` -> split -> name of the picture -> its labels"""
    out: dict[str, dict[str, Keyframe]] = {s: {} for s in SPLITS}
    for split, raw in _raw_labels(path, SPLITS):
        out[split][raw["name"]] = read_keyframe(raw)
    return out


def read_attributes(path: Path, split: str) -> dict[str, dict[str, str]]:
    """``bdd100k_labels.zip`` -> name of the picture -> weather, timeofday, scene"""
    return {raw["name"]: raw["attributes"] for _, raw in _raw_labels(path, (split,))}


def save(keyframes: Mapping[str, Mapping[str, Keyframe]], path: Path) -> None:
    """One small file for the trainings on Kaggle. The same labels always give the same bytes."""
    plain = {
        split: {n: [k.weather, k.timeofday, [[c, *(round(v, 2) for v in b)] for c, b in k.boxes]] for n, k in sorted(ks.items())}
        for split, ks in keyframes.items()
    }  # fmt: skip
    path.write_bytes(gzip.compress(json.dumps(plain, separators=(",", ":")).encode(), mtime=0))


def load(path: Path) -> dict[str, dict[str, Keyframe]]:
    plain = json.loads(gzip.decompress(path.read_bytes()))
    return {
        split: {n: Keyframe(w, t, tuple((c, tuple(b)) for c, *b in boxes)) for n, (w, t, boxes) in ks.items()}
        for split, ks in plain.items()
    }  # fmt: skip
