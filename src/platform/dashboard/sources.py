"""What the dashboard shows, read from the datasets on disk and from MLflow. Nothing here writes or starts anything.

Every answer is plain data for JSON. 3D boxes are in the ego frame of the picture (X forward, Y left, Z up, metres), 2D boxes
are pixels x0, y0, x1, y1 from the top left corner. Texts are keys: the page has the words, in Vietnamese and English.
"""

from __future__ import annotations

import math
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from datasets.adapters.bdd100k import keyframes as kf
from datasets.adapters.kitti.adapter import KITTIDetectionAdapter, KITTITrackingAdapter
from datasets.adapters.kitti.boxes import kitti_box_to_ego
from datasets.adapters.kitti.drives import load_object_drive_map
from datasets.adapters.uri import uri_to_local_path
from src.platform.labeling.auto_label import too_weak

PROFILE = "local-gpu"  # every sequence
IGNORED = "DontCare"
SERVICES = {  # name -> (port on this machine, has a web page)
    "MLflow": (5000, True), "Object store": (9000, False), "Kafka": (9092, False), "Gateway": (8080, False),
    "Prometheus": (9090, True), "Grafana": (3000, True),
}
GATE_EXPERIMENT, FLYWHEEL_EXPERIMENT = "apcl/track-c/kitti-retraining", "apcl/track-c/kitti-flywheel"
SELECTION_EXPERIMENT, TEACHER_EXPERIMENT = "apcl/track-a/bdd100k-selection", "apcl/track-a/kitti-teacher"
MOST = 60  # pictures in one answer
SAME_OBJECT_IOU = 0.5  # the limit of mAP50

Box = Sequence[float]


class NotFound(LookupError):
    """The dashboard asked for something that does not exist here."""


class Cached:
    """Keeps the answer of a function without arguments for ``seconds``. A failure is not kept."""

    def __init__(self, make: Callable[[], Any], seconds: float) -> None:
        self._make, self._seconds, self._lock = make, seconds, threading.Lock()
        self._value, self._until = None, 0.0

    def __call__(self) -> Any:
        with self._lock:
            if time.monotonic() >= self._until:
                self._value = self._make()
                self._until = time.monotonic() + self._seconds
            return self._value


def listening(port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout):
            return True
    except OSError:
        return False


def _shared(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a: Box) -> float:
    return (a[2] - a[0]) * (a[3] - a[1])


def compare(labels: Sequence[tuple[str, Box]], found: Sequence[tuple[str, float, Box]], learned: Mapping[str, str]) -> tuple[list[bool | None], list[bool | None]]:
    """Which labelled objects the model found, and which of its boxes are right. For one picture, to look at: not a score.

    ``labels``: (class of KITTI, box), ``found``: (class of the model, confidence, box),
    ``learned``: class of KITTI -> class of the model that learned it. By falling confidence each box of the
    model takes the free label of its class that it overlaps most, if they are the same object (IoU). None means nobody can say:
    a label of a class that the model does not know, and a box that lies mostly on such a label or on a DontCare area.
    """
    known = [c in learned for c, _ in labels]
    seen: list[bool | None] = [False if k else None for k in known]
    right: list[bool | None] = [False] * len(found)
    for d in sorted(range(len(found)), key=lambda i: -found[i][1]):
        name, _, box = found[d]
        best, match = SAME_OBJECT_IOU, None
        for i, (c, b) in enumerate(labels):
            if known[i] and not seen[i] and learned[c] == name:
                both = _shared(b, box)
                iou = both / (_area(b) + _area(box) - both)
                if iou >= best:
                    best, match = iou, i
        if match is not None:
            seen[match] = right[d] = True
        elif any(not k and _shared(b, box) > 0.5 * _area(box) for k, (_, b) in zip(known, labels, strict=True)):
            right[d] = None
    return seen, right


@dataclass
class Datasets:
    """``root`` is $APCL_DATA_ROOT. ``bdd100k_labels`` is the file of scripts/frame_selection.py pack, if there is one."""

    root: Path
    bdd100k_labels: Path | None = None
    detect: Callable[[Path], Sequence[Any]] | None = None  # picture -> detections of the deployed model
    learned: Mapping[str, str] = field(default_factory=dict)  # class of KITTI -> class of that model, without the ones it never learned
    _sequences: Callable[[str], list] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._sequences = lru_cache(maxsize=4)(self._read_sequence)  # a sequence has up to 1200 frames

    # --- frames of KITTI tracking ---

    def _adapter(self, split: str) -> KITTITrackingAdapter:
        return KITTITrackingAdapter(root=self.root / "kitti" / "tracking", split=split, profile=PROFILE)

    @cached_property
    def sequences(self) -> dict[str, str]:
        """Sequence -> split"""
        if not (self.root / "kitti" / "tracking").is_dir():
            return {}
        return {s: split for split in ("train", "val") for s in self._adapter(split).list_sequences()}

    def _read_sequence(self, sequence: str) -> list:
        return list(self._adapter(self.sequences[sequence]).iter_frames(sequence))

    def _frame(self, sequence: str, index: int) -> Any:
        if sequence not in self.sequences:
            raise NotFound(f"no sequence {sequence}")
        frames = self._sequences(sequence)
        if not 0 <= index < len(frames):
            raise NotFound(f"sequence {sequence} has the frames 0 to {len(frames) - 1}")
        return frames[index]

    def tracks(self, sequence: str) -> dict[str, Any]:
        """Every labelled object of a sequence: the frames where it is seen, and its distance from the ego vehicle in metres."""
        if sequence not in self.sequences:
            raise NotFound(f"no sequence {sequence}")
        frames, calib = self._sequences(sequence), self._adapter(self.sequences[sequence]).get_calibration(sequence)
        found: dict[str, dict[str, Any]] = {}
        for i, frame in enumerate(frames):
            for a in frame.annotations:
                if a.class_name == IGNORED or a.bbox_2d is None:
                    continue
                track = found.setdefault(a.tracking_id, {"track_id": a.tracking_id, "class": a.class_name, "frames": [], "distance": []})
                e = a.bbox_3d and kitti_box_to_ego(a.bbox_3d, calib)
                track["frames"].append(i)
                track["distance"].append(round(math.hypot(e.center_x, e.center_y), 1) if e else None)
        return {"sequence": sequence, "split": self.sequences[sequence], "count": len(frames), "tracks": list(found.values())}

    def frame(self, sequence: str, index: int, model: bool = False) -> dict[str, Any]:
        """``model``: also run the model on the picture, if the server has one."""
        frame, count = self._frame(sequence, index), len(self._sequences(sequence))
        calib, camera = self._adapter(self.sequences[sequence]).get_calibration(sequence), frame.cameras["cam2"]
        objects = []
        for a in frame.annotations:
            if a.class_name == IGNORED or a.bbox_2d is None:
                continue
            b, box3d = a.bbox_2d, None
            if a.bbox_3d is not None:
                e = kitti_box_to_ego(a.bbox_3d, calib)
                box3d = {"x": e.center_x, "y": e.center_y, "z": e.center_z, "length": e.length, "width": e.width, "height": e.height,
                         "yaw": e.yaw, "coordinate_frame": str(e.coordinate_frame)}
            objects.append({"track_id": a.tracking_id, "class": a.class_name, "box": [b.x_min, b.y_min, b.x_max, b.y_max], "box3d": box3d})
        detections = None
        if model and self.detect:
            found = [(d.class_name, d.confidence, list(d.bbox)) for d in self.detect(self.tracking_picture(sequence, index))]
            labels = [(o["class"], o["box"]) for o in objects]
            ignored = [a.bbox_2d for a in frame.annotations if a.class_name == IGNORED and a.bbox_2d is not None]
            seen, right = compare(labels + [(IGNORED, [b.x_min, b.y_min, b.x_max, b.y_max]) for b in ignored], found, self.learned)
            for o, s in zip(objects, seen, strict=False):  # the areas to ignore stand at the end
                o["found"] = s
            detections = [{"class": c, "confidence": p, "box": b, "right": ok} for (c, p, b), ok in zip(found, right, strict=True)]
        return {"sequence": sequence, "split": self.sequences[sequence], "index": index, "frame": frame.frame_id, "count": count,
                "width": camera.width, "height": camera.height, "focal": camera.intrinsic_matrix and camera.intrinsic_matrix[0][0],
                "objects": objects, "detections": detections}

    def sequence_list(self) -> list[dict[str, Any]]:
        return [{"name": s, "split": split, "frames": self._adapter(split).num_frames(s)} for s, split in self.sequences.items()]

    # --- pictures: a name is only used after it was found in a list, never to build a path from the request ---

    def tracking_picture(self, sequence: str, index: int) -> Path:
        return uri_to_local_path(self._frame(sequence, index).cameras["cam2"].image_uri)

    def bdd100k_picture(self, name: str) -> Path:
        if name not in self.keyframes.get("train", {}):
            raise NotFound(f"no BDD100K picture {name}")
        path = self.root / "bdd100k" / "images" / "train" / f"{name}.jpg"
        if not path.is_file():
            raise NotFound(f"the picture {name} is not unpacked on this machine")
        return path

    @cached_property
    def keyframes(self) -> dict[str, dict[str, kf.Keyframe]]:
        return kf.load(self.bdd100k_labels) if self.bdd100k_labels else {}

    # --- splits ---

    @cached_property
    def splits(self) -> list[dict[str, Any]]:
        """Only of the data sets that are on this machine."""
        kitti = self.root / "kitti"
        out = [make() for name, make in (("object", self._object_split), ("tracking", self._tracking_split)) if (kitti / name).is_dir()]
        return out + ([self._bdd100k_split()] if self.keyframes else [])

    def _object_split(self) -> dict[str, Any]:
        root = self.root / "kitti" / "object"
        ids = {s: KITTIDetectionAdapter(root=root, split=s, profile=PROFILE) for s in ("train", "val")}
        mapping = root / "devkit" / "mapping"
        drive_of = load_object_drive_map(mapping / "train_mapping.txt", mapping / "train_rand.txt")
        drives = {s: {drive_of[i] for i in a.list_sequences()} for s, a in ids.items()}
        return {
            "id": "kitti_object",
            "splits": [{"name": s, "pictures": len(a.list_sequences()), "groups": len(drives[s]), "hash": a.compute_split_hash()} for s, a in ids.items()],
            "shared": len(drives["train"] & drives["val"]),
        }

    def _tracking_split(self) -> dict[str, Any]:
        rows = []
        for split in ("train", "val"):
            a = self._adapter(split)
            names = a.list_sequences()
            rows.append({"name": split, "pictures": sum(a.num_frames(s) for s in names), "groups": len(names), "hash": a.compute_split_hash()})
        train, val = (set(self._adapter(s).list_sequences()) for s in ("train", "val"))
        return {"id": "kitti_tracking", "splits": rows, "shared": len(train & val)}

    def _bdd100k_split(self) -> dict[str, Any]:
        groups = {s: {kf.recording_of(n) for n in names} for s, names in self.keyframes.items()}
        return {
            "id": "bdd100k",
            "splits": [{"name": s, "pictures": len(names), "groups": len(groups[s]), "hash": None,
                        "night": sum(k.timeofday == "night" for k in names.values())} for s, names in self.keyframes.items()],
            "shared": len(groups["train"] & groups["val"]),
        }  # fmt: skip


# facet of a picture -> its values
FACETS: dict[str, Callable[[kf.Keyframe], set[str]]] = {
    "timeofday": lambda k: {k.timeofday}, "weather": lambda k: {k.weather}, "has": lambda k: {c for c, _ in k.boxes},
}


def _facets(pictures: Sequence[kf.Keyframe]) -> dict[str, dict[str, int]]:
    """facet -> value -> number of pictures, the most frequent value first"""
    return {name: dict(Counter(v for k in pictures for v in sorted(values(k))).most_common()) for name, values in FACETS.items()}


class Experiments:
    """The results in MLflow. The login stays on this side; the browser only gets the numbers."""

    def __init__(self, client: Any, load_dict: Callable[[str, str], Any], load_arrays: Callable[[str, str], Mapping[str, Any]],
                 teacher_limits: Mapping[str, float]) -> None:
        """``load_dict`` and ``load_arrays``: (run id, name of the artifact) -> content. ``teacher_limits``: configs/training/teacher.yaml"""
        self._limits = {k: teacher_limits[k] for k in ("min_precision", "min_covered")}
        self._client, self._load_dict = client, lru_cache(maxsize=64)(load_dict)  # artifacts of a finished run do not change
        self._load_arrays = lru_cache(maxsize=2)(load_arrays)

    def runs(self, experiment: str, step: str, limit: int = 20) -> list[Any]:
        """Finished runs of one step, newest first, without archived ones."""
        found = self._client.get_experiment_by_name(experiment)
        if found is None:
            return []
        runs = self._client.search_runs(
            [found.experiment_id], filter_string=f"tags.step = '{step}' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"], max_results=100,
        )  # fmt: skip
        return [r for r in runs if r.data.tags.get("archived") != "true" and r.data.tags.get("source") == "real"][:limit]

    def gates(self) -> list[dict[str, Any]]:
        return [{"run": r.info.run_id, "time": r.info.start_time, **self._load_dict(r.info.run_id, "gate.json")}
                for r in self.runs(GATE_EXPERIMENT, "gate")]

    def teachers(self) -> list[dict[str, Any]]:
        out = []
        for r in self.runs(TEACHER_EXPERIMENT, "teacher"):
            report = self._load_dict(r.info.run_id, "teacher.json")
            if all("covered" in q for q in report["quality"].values()):  # measured by the present rule
                out.append({"run": r.info.run_id, "time": r.info.start_time, "model": report["model"], "quality": report["quality"],
                            "limits": self._limits, "usable": not too_weak(report["quality"], **self._limits)})
        return out

    def comparison(self) -> dict[str, Any] | None:
        runs = self.runs(SELECTION_EXPERIMENT, "compare", 1)
        return {"run": runs[0].info.run_id, **self._load_dict(runs[0].info.run_id, "comparison.json")} if runs else None

    def queues(self) -> list[dict[str, Any]]:
        """The sets of pictures that were picked for learning, without the pictures."""
        out = []
        for r in self.runs(SELECTION_EXPERIMENT, "select", 1):
            for name, content in self._load_dict(r.info.run_id, "content.json").items():
                out.append({"id": f"bdd100k/{name}", "run": r.info.run_id, "time": r.info.start_time, "dataset": "BDD100K", "strategy": name,
                            "count": content["pictures"], "content": content})
        for r in self.runs(FLYWHEEL_EXPERIMENT, "select", 1):
            frames = self._log_frames(r.info.run_id)
            out.append({"id": "kitti_tracking/log", "run": r.info.run_id, "time": r.info.start_time, "dataset": "KITTI tracking", "strategy": "log",
                        "count": len(frames), "content": {"pictures": len(frames), "sequences": len({f["ref"].split("/")[2] for f in frames})}})
        return out

    def _log_frames(self, run_id: str) -> list[dict[str, Any]]:
        """Hardest first; the manifest itself is in the order of the log."""
        return sorted(self._load_dict(run_id, "flywheel_manifest.json")["frames"], key=lambda f: (-f["score"], f["ref"]))

    def queue(self, name: str, start: int, limit: int, keyframes: Mapping[str, kf.Keyframe], only: Mapping[str, str] | None = None) -> dict[str, Any]:
        """``limit`` pictures of a set from number ``start`` on. ``only``: facet -> value that a picture must have; a set without labels has no facets."""
        queue = next((q for q in self.queues() if q["id"] == name), None)
        if queue is None:
            raise NotFound(f"no queue {name}")
        if queue["strategy"] == "log":
            frames = self._log_frames(queue["run"])
            matching, facets = len(frames), {}
            items = []
            for f in frames[start : start + limit]:
                _, _, s, n = f["ref"].split("/")
                items.append({"name": f"{s}/{n}", "picture": f"/api/pictures/kitti_tracking/{s}/{int(n)}", "sequence": s, "index": int(n), "score": f["score"],
                              "signals": f.get("signals") or {}})  # sets from before 29/12/2026 have none
        else:
            names = self._load_dict(queue["run"], "picks.json")[queue["strategy"]]
            facets = _facets([keyframes[n] for n in names if n in keyframes])
            wanted = {k: v for k, v in (only or {}).items() if v}
            if wanted:
                names = [n for n in names if n in keyframes and all(v in FACETS[k](keyframes[n]) for k, v in wanted.items())]
            matching = len(names)
            arrays = self._load_arrays(queue["run"], "scores.npz")
            row = {n: i for i, n in enumerate(arrays["names"].tolist())} if "row" not in arrays else arrays["row"]
            items = [self._picked(n, arrays, row[n], keyframes.get(n)) for n in names[start : start + limit]]
        return {**queue, "start": start, "matching": matching, "facets": facets, "items": items}

    @staticmethod
    def _picked(name: str, arrays: Mapping[str, Any], i: int, labels: kf.Keyframe | None) -> dict[str, Any]:
        def number(key: str) -> float | None:
            value = float(arrays[key][i])
            return None if value != value else round(value, 3)

        return {"name": name, "picture": f"/api/pictures/bdd100k/{name}", "instability": number("instability"), "novelty": number("novelty"),
                "brightness": number("brightness"), "weather": labels and labels.weather, "timeofday": labels and labels.timeofday,
                "size": kf.SIZE, "boxes": [{"class": c, "box": b} for c, b in labels.boxes] if labels else None}


def overview(experiments: Experiments) -> dict[str, Any]:
    """The newest result of every step of the learning loop, and which services answer."""
    services = [{"name": n, "port": port, "up": listening(port), "page": f"http://localhost:{port}" if page else None} for n, (port, page) in SERVICES.items()]
    return {"services": services, "gate": next(iter(experiments.gates()), None), "teachers": experiments.teachers(),
            "queues": experiments.queues(), "comparison": experiments.comparison()}
