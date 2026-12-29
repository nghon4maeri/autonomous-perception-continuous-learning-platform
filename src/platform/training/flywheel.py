"""Turn selected hard frames into a training manifest, with every leakage check on the way.

The manifest is the only thing a training accepts as extra data (``train_detection.py --flywheel-run``). A frame from a
val drive, a frame of unknown origin or a label nobody reviewed stops the build. The training repeats the checks against
its own copy of the dataset (``verify_manifest``), so a manifest from elsewhere gets no further.

Supports frames of the KITTI tracking benchmark (replayed as "production" traffic). They come from the same raw drives
as the KITTI object images, so the check works on drives, not on file names.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from datasets.adapters.kitti.drives import (
    DriveLeakageError,
    FrameRef,
    assert_disjoint_splits,
    check_flywheel_frames,
    derive_tracking_drives,
    load_object_raw_frames,
    protected_drives,
)
from src.platform.training.hard_cases import HardFrame, usable

if TYPE_CHECKING:
    import pandas as pd

MANIFEST_VERSION = 1
HIDDEN_VERSION = 2  # has places to paint over: code that does not know them must refuse the manifest
MANIFEST_ARTIFACT = "flywheel_manifest.json"  # names in the MLflow run of the selection
MATCHES_ARTIFACT = "kitti_tracking_object_overlap.json"
# Between neighbours, 90% of them. Measured with 10, 30 and 100 pictures in a row of the 21 drives: at most 0.0011 for the right
# pictures (brightness x0.85, x0.5, x0.3), at least 0.0029 for those of another drive (420 pairs each).
MAX_BRIGHTNESS_CHANGE = 0.002
LABEL_SOURCES = ("auto", "human", "teacher", "dataset_gt")
TRAINABLE = ("human", "teacher", "dataset_gt")
OWN_BOXES = ("human", "teacher")  # their manifest carries the boxes, drawn by a person or by a teacher model


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class GuardData:
    """What is known about the origin of the KITTI frames."""

    object_drives: Mapping[str, str]
    tracking_drives: Mapping[str, str]
    val_ids: frozenset[str]
    train_ids: frozenset[str]
    same_picture: Mapping[tuple[str, str], str]  # (tracking sequence, frame) -> object frame with equal pixels
    sources: Mapping[str, str]  # file name -> sha256

    @classmethod
    def load(cls, object_root: Path, matches_path: Path) -> GuardData:
        """``matches_path``: result of ``scripts/kitti_drive_overlap.py``. A missing file is an error, never a skip."""
        mapping, rand = (object_root / "devkit" / "mapping" / f"train_{n}.txt" for n in ("mapping", "rand"))
        val_file, train_file = (object_root / "ImageSets" / f"{n}.txt" for n in ("val", "train"))
        raw = load_object_raw_frames(mapping, rand)
        object_drives = {k: v.drive for k, v in raw.items()}
        val_ids, train_ids = val_file.read_text().split(), train_file.read_text().split()
        assert_disjoint_splits(object_drives, val_ids, train_ids)
        matches = [(seq, frame, obj) for seq, frame, obj in json.loads(matches_path.read_text())["matches"]]
        return cls(
            object_drives=object_drives,
            tracking_drives=derive_tracking_drives(matches, raw),
            val_ids=frozenset(val_ids),
            train_ids=frozenset(train_ids),
            same_picture={(seq, frame): obj for seq, frame, obj in matches},
            sources={p.name: sha256_file(p) for p in (mapping, rand, val_file, train_file)}
            | {MATCHES_ARTIFACT: sha256_file(matches_path)},  # the file may have any name on the selecting machine
        )


def check_label_source(label_source: str, allow_dataset_gt: bool) -> None:
    """What a selection may claim. ``auto``: the frames wait for their labels, no training accepts them."""
    if label_source not in LABEL_SOURCES:
        raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {label_source!r}")
    if label_source == "human":
        raise ValueError("label_source=human is only given by a review (scripts/label_queue.py import)")
    if label_source == "teacher":
        raise ValueError("label_source=teacher is only given by a checked teacher (scripts/auto_label.py)")
    if label_source == "dataset_gt" and not allow_dataset_gt:
        raise ValueError("label_source=dataset_gt is for demonstrations only; it needs allow_dataset_gt=true")


def check_frames(refs: Collection[FrameRef], guard: GuardData) -> tuple[list[str], set[FrameRef]]:
    """-> (drives of the frames, frames whose picture is in the training set already). Raises for val data."""
    report = check_flywheel_frames(
        refs,
        object_drives=guard.object_drives,
        tracking_drives=guard.tracking_drives,
        protected=protected_drives(guard.object_drives, sorted(guard.val_ids)),
    )
    # Second line of defence, on the pictures themselves.
    twins = {ref: guard.same_picture.get((ref.sequence or "", ref.frame)) for ref in refs}
    in_val = sorted(str(ref) for ref, obj in twins.items() if obj in guard.val_ids)
    if in_val:
        raise DriveLeakageError(f"{len(in_val)} frame(s) are val images, e.g. {in_val[:3]}", overlapping={}, unknown=[])
    return sorted(report.drives), {ref for ref, obj in twins.items() if obj in guard.train_ids}


def of_training_drives(logs: pd.DataFrame, guard: GuardData) -> pd.DataFrame:
    """The rows of drives that a training may use. A stream also carries val drives, and drives that no label exists for."""
    protected = protected_drives(guard.object_drives, sorted(guard.val_ids))
    allowed = {seq for seq, drive in guard.tracking_drives.items() if drive not in protected}
    return logs[logs["sequence_id"].isin(allowed) & logs["frame_id"].astype(str).str.fullmatch(r"[0-9]{6}")]


class NothingNew(ValueError):
    """The logs are fine, but hold no frame that a training could learn from. No fault: the next day may have some."""


def check_replayed_frames(logs: pd.DataFrame, tracking_root: Path, sample: int = 30) -> None:
    """The logs name a sequence and a frame, but not the benchmark split they were replayed from.

    The testing split uses the same numbers for other pictures. When the logs belong to the training pictures, a replay
    has changed the brightness of neighbours by the same factor; with other pictures the factor always moves a little.
    Every drive is checked with ``sample`` pictures. The light may change during the day: that makes a few jumps, which the
    limit on 90% of the changes allows. A drive with fewer than 3 pictures is too short for a hard episode and is not checked.
    """
    logs = usable(logs)  # a failed request has no brightness, a repeated pass has no file of its own
    if logs.empty:
        raise ValueError("no successful request in the logs")
    checked = 0
    for sequence_id, drive in logs.groupby("sequence_id"):
        if len(drive) < 3:
            continue
        rows = drive.sort_values("timestamp" if "timestamp" in drive else "frame_id")
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, sample).astype(int))]
        ratios = np.array([r.brightness / _brightness(tracking_root, str(r.sequence_id), r.frame_id) for r in rows.itertuples()])
        change = float(np.quantile(np.abs(np.diff(ratios)) / ratios[:-1], 0.9))
        if not change <= MAX_BRIGHTNESS_CHANGE:
            raise ValueError(f"the logs of {sequence_id} do not belong to the KITTI tracking training images "
                             f"(brightness changes by {change:.4f})")
        checked += 1
    if not checked:
        raise ValueError("too few logs to tell whether they belong to the KITTI tracking training images")


def _brightness(tracking_root: Path, sequence_id: str, frame_id: str) -> float:
    import cv2

    from src.common.image import image_stats

    path = tracking_root / "training" / "image_02" / sequence_id / f"{frame_id}.png"
    try:
        data = path.read_bytes()  # cv2.imread would not tell a missing file from an unreadable one
    except FileNotFoundError:
        raise ValueError(f"logged frame {sequence_id}/{frame_id} is not a KITTI tracking training image") from None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a picture")
    return image_stats(image)["brightness"]


def build_manifest(
    frames: Sequence[HardFrame], guard: GuardData, *, label_source: str, allow_dataset_gt: bool = False
) -> dict[str, Any]:
    """Raises ``DriveLeakageError`` for val data and ``ValueError`` for unusable input."""
    check_label_source(label_source, allow_dataset_gt)
    refs = {FrameRef("tracking", "training", f.sequence_id, f.frame_id): f for f in frames}
    if len(refs) != len(frames):
        raise ValueError("a frame is listed twice")
    drives, known = check_frames(refs, guard)
    kept = {ref: f for ref, f in refs.items() if ref not in known}  # a known picture would count twice
    if not kept:
        raise NothingNew("every selected frame is in the training set already")
    return {
        "version": MANIFEST_VERSION,
        "label_source": label_source,
        "frames": [
            {"ref": str(ref), "score": round(f.score, 6), "request_id": f.request_id, "signals": {k: round(v, 6) for k, v in f.signals.items()}}
            for ref, f in sorted(kept.items(), key=lambda kv: str(kv[0]))
        ],
        "already_in_train": len(refs) - len(kept),
        "drives": drives,
        "sources": dict(sorted(guard.sources.items())),
    }


def build_reviewed_manifest(
    queue: Mapping[str, Any], queue_sha256: str, reviewed: Mapping[str, Sequence[Mapping[str, Any]]],
    sizes: Mapping[str, tuple[int, int]], guard: GuardData, *, teacher: Mapping[str, Any] | None = None,
    hidden: Mapping[str, Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """The labelled frames of a queue with their boxes (label and pixel corners).

    ``teacher`` describes the model that has made the boxes. Without it they are those of a person.
    ``hidden``: places (pixel corners) that the training paints over, because the teacher is not sure what is there.
    """
    if queue["label_source"] != "auto":
        raise ValueError(f"these frames do not wait for labels (label_source={queue['label_source']})")
    frames = [
        {**f, "size": list(sizes[f["ref"]]), "boxes": [dict(b) for b in reviewed[f["ref"]]],
         **({"hidden": [list(h) for h in hidden[f["ref"]]]} if hidden else {})}
        for f in queue["frames"] if f["ref"] in reviewed
    ]  # fmt: skip
    if not frames:
        raise ValueError("no frame has been reviewed")
    manifest = {
        **queue, "label_source": "teacher" if teacher else "human", "frames": frames, "queue_sha256": queue_sha256,
        "not_reviewed": len(queue["frames"]) - len(frames),
    }  # fmt: skip
    if teacher:
        manifest["teacher"] = dict(teacher)
    if hidden:
        manifest["version"] = HIDDEN_VERSION
    manifest["drives"], _ = check_frames(verify_manifest(manifest, guard), guard)
    return manifest


def _check_boxes(frame: Mapping[str, Any]) -> None:
    """Boxes are pixels inside the picture. The training would silently cut or drop any other box."""
    try:
        width, height = frame["size"]
        corners = [[b[k] for k in ("x_min", "y_min", "x_max", "y_max")] for b in frame["boxes"]] + list(frame.get("hidden", []))
        numbers = [width, height, *(n for box in corners for n in box)]
        ok = all(not isinstance(n, bool) and math.isfinite(n) for n in numbers) and all(
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height for x0, y0, x1, y1 in corners
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{frame['ref']}: unusable boxes ({type(e).__name__} {e})") from None
    if not ok:
        raise ValueError(f"{frame['ref']}: a box is empty or outside the picture of {width}x{height}")


def verify_manifest(manifest: Mapping[str, Any], guard: GuardData) -> list[FrameRef]:
    """The frames of a manifest, after checking them against the dataset copy that will be trained on."""
    if manifest["sources"] != dict(guard.sources):
        changed = sorted(k for k in guard.sources if manifest["sources"].get(k) != guard.sources[k])
        raise ValueError(f"the manifest was made with other dataset files: {', '.join(changed) or 'extra entries'}")
    own_boxes = manifest["label_source"] in OWN_BOXES
    if ("teacher" in manifest) != (manifest["label_source"] == "teacher"):
        raise ValueError("a manifest names its teacher exactly when a teacher has made the boxes")
    for f in manifest["frames"]:
        if {"boxes" in f, "size" in f} != {own_boxes}:
            raise ValueError("frames labelled by a person or a teacher, and only they, bring their own boxes")
        if ("hidden" in f) != (manifest["version"] == HIDDEN_VERSION) or ("hidden" in f and "teacher" not in manifest):
            raise ValueError("places to paint over need a teacher and a manifest of version 2")
        if own_boxes:
            _check_boxes(f)
    refs = [FrameRef.parse(f["ref"]) for f in manifest["frames"]]
    if len(set(refs)) != len(refs):
        raise ValueError("the manifest lists a frame twice")
    if any(r.benchmark != "tracking" or r.split != "training" for r in refs):
        raise ValueError("the manifest may only hold KITTI tracking training frames")
    _, known = check_frames(refs, guard)
    if known:
        raise ValueError(f"{len(known)} frame(s) of the manifest are in the training set already")
    return refs


def fetch_manifest(run_id: str, sha256: str, folder: Path) -> tuple[dict[str, Any], Path]:
    """-> (manifest that a selection or review has logged, path of the matches file next to it)

    ``sha256`` makes sure that it is the manifest that was checked. Uses the current MLflow tracking URI.
    """
    import mlflow

    run = mlflow.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("archived") == "true":
        raise ValueError(f"run {run_id} is archived or did not finish")
    manifest, matches = (
        Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=str(folder)))
        for name in (MANIFEST_ARTIFACT, MATCHES_ARTIFACT)
    )
    return load_manifest(manifest, sha256), matches


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def load_manifest(path: Path, sha256: str | None = None) -> dict[str, Any]:
    """Read a manifest and, when the hash is given, make sure it is the expected one."""
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path}: not the expected manifest (sha256 differs)")
    manifest = json.loads(data)
    if manifest.get("version") not in (MANIFEST_VERSION, HIDDEN_VERSION):
        raise ValueError(f"{path}: manifest version {manifest.get('version')}, expected {MANIFEST_VERSION} or {HIDDEN_VERSION}")
    if not manifest["frames"]:
        raise ValueError(f"{path}: no frames")
    return manifest
