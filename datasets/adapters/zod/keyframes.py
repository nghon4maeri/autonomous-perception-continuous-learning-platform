"""The labelled front pictures of the Zenseact Open Dataset (Frames) in the classes of KITTI, for training only.

Read from ``annotations.tar.gz``, which has ``single_frames/<id>/annotations/object_detection.json`` per picture: a list of
objects with four points on the edge of each object, in pixels of the original picture of 3848 x 2168, origin in the top left
corner. The pictures here are the copy at 1280 x 720, and the boxes are scaled to it.

A bicycle with a rider is one box around both, like the Cyclist of KITTI. Riders of anything else, two-wheelers without a rider,
trucks and buses get no label, as with BDD100K. Objects too low to learn from get none either: ZOD labels them down to a
few pixels, KITTI and BDD100K do not. ``unclear`` marks groups and objects that nobody could tell apart: they are kept
apart, because a training would take them for background. The copy says nothing about place and time of a picture, so no split
may be made of it: it is never used to measure a model.
"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets.adapters.bdd100k.keyframes import SIZE, Box, Keyframe

ORIGINAL = (3848, 2168)
MAY_BE_A_PERSON = ("Pedestrian", "VulnerableVehicle", "Inconclusive")
LEAST_PX = {"Car": 8, "Pedestrian": 12, "Cyclist": 12}  # height at 1280 x 720, about the lowest 1% of BDD100K


@dataclass(frozen=True)
class Picture:
    keyframe: Keyframe
    unclear_px: float  # height of the largest unclear object that may be a person or two-wheeler, 0 without one


def _class_of(properties: Mapping[str, Any]) -> str | None:
    kind, detail = properties["class"], properties.get("type")
    if kind == "Pedestrian":
        return "Pedestrian"
    if kind == "Vehicle" and detail in ("Car", "Van"):  # KITTI's Van counts as Car in this project
        return "Car"
    if kind == "VulnerableVehicle" and detail == "Bicycle" and str(properties.get("with_rider")) == "True":
        return "Cyclist"
    return None


def _box(points: Iterable[Iterable[float]]) -> Box:
    xs, ys = zip(*points, strict=True)
    (width, height), (w0, h0) = SIZE, ORIGINAL
    x0, x1 = (min(max(x * width / w0, 0.0), width) for x in (min(xs), max(xs)))
    y0, y1 = (min(max(y * height / h0, 0.0), height) for y in (min(ys), max(ys)))
    return x0, y0, x1, y1


def read_picture(objects: Iterable[Mapping[str, Any]]) -> Picture:
    """One label file of the archive."""
    boxes, unclear = [], 0.0
    for o in objects:
        properties, box = o["properties"], _box(o["geometry"]["coordinates"])
        high = box[3] - box[1]
        if properties["class"] == "Inconclusive" or properties["unclear"]:  # the first kind has no other field
            if properties["class"] in MAY_BE_A_PERSON:
                unclear = max(unclear, high)
        elif (name := _class_of(properties)) and high >= LEAST_PX[name] and box[0] < box[2]:
            boxes.append((name, box))
    return Picture(Keyframe("unknown", "unknown", tuple(boxes)), unclear)


def read_archive(path: Path) -> dict[str, Picture]:
    """``annotations.tar.gz`` -> id of the picture -> its labels"""
    out = {}
    with tarfile.open(path, "r|gz") as tar:
        for entry in tar:
            parts = entry.name.split("/")
            if parts[-1] == "object_detection.json":
                out[parts[-3]] = read_picture(json.load(tar.extractfile(entry)))
    return out
