"""KITTI-tracking plumbing for the ByteTrack vs OC-SORT comparison.

  - ``SeqmapKITTITrackingAdapter``: KITTITrackingAdapter whose per-split sequence list is read
    from the ``evaluate_tracking.seqmap.<split>`` file shipped with the data, instead of the
    adapter's hardcoded 0-16 / 17-20 lists. Still sequence-level only.
  - detections cache: one JSON file holding every sequence's detections, so the SAME
    detections feed every tracker (detections are computed once).
  - ``run_tracker_on_split``: runs one tracker over a split and writes TrackEval result files.

Splits (TrackEval Kitti2DBox layout, all read from ``<root>/training``): ``training``,
``val``, ``training_minus_val`` and ``val_clean``. ``test`` is rejected (no GT, lives in ``testing/``).
IMPORTANT: in TrackEval's layout ``val`` is a SUBSET of ``training``. The split to pair with
``val`` for training is ``training_minus_val``; pairing it with ``training`` leaks val.
``check_split_integrity`` / ``assert_disjoint`` enforce this at sequence level.

``val_clean`` (S3 decision C4) is a user-written subset of ``val`` holding only the sequences
whose frames never reached the detector's training set (0019/0020: the object-train split
contains frames of drives 0017/0018). It pairs with ``training_minus_val`` like ``val`` and
must be a subset of ``val`` when that seqmap exists.

KITTI ships NO official tracking val split. ``val`` must be a sequence-level seqmap that the
user writes (``evaluate_tracking.seqmap.val``, rows ``<seq> empty 000000 <num_frames>``).
The legacy 17-20 hardcoded in ``KITTITrackingAdapter`` is only a precedent, not an official split.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from datasets.adapters.kitti.adapter import KITTITrackingAdapter
from datasets.adapters.uri import uri_to_local_path
from src.common.types import Detection, TrackedObject
from src.perception.tracking.evaluation import write_kitti_tracking_results
from src.perception.tracking.tracker_factory import TrackerFactory

logger = logging.getLogger(__name__)

DetectionsBySeq = dict[str, dict[int, list[Detection]]]


def seqmap_path(root: Path, split: str) -> Path:
    return Path(root) / "training" / f"evaluate_tracking.seqmap.{split}"


def read_seqmap(path: str | Path) -> list[tuple[str, int]]:
    """Parse a KITTI seqmap (``<seq> empty <first> <num_frames>`` per line)."""
    rows: list[tuple[str, int]] = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            rows.append((parts[0], int(parts[3])))
    return rows


ALLOWED_SPLITS = ("training", "val", "training_minus_val", "val_clean")
VAL_SPLITS = ("val", "val_clean")


class SeqmapKITTITrackingAdapter(KITTITrackingAdapter):
    """KITTITrackingAdapter with the split taken from a seqmap file under ``<root>/training``.

    ``eval_split`` is the TrackEval split name (``training`` | ``val`` | ``training_minus_val`` |
    ``val_clean``).
    All of them have ground truth and read images from ``training/``; the base class is given
    ``train``/``val`` (never ``test``) so its ``iter_frames`` picks the ``training`` directory.
    """

    def __init__(self, root: Path, split: str = "val", profile: str = "local-dev"):
        if split not in ALLOWED_SPLITS:
            raise ValueError(
                f"split '{split}' not allowed; use one of {ALLOWED_SPLITS} "
                "('test' has no ground truth and lives in testing/)"
            )
        self.eval_split = split
        super().__init__(root, split="val" if split in VAL_SPLITS else "train", profile=profile)

    def list_sequences(self) -> list[str]:
        return list(self.sequence_lengths())

    def sequence_lengths(self) -> dict[str, int]:
        """Declared number of frames per sequence, from the seqmap."""
        path = seqmap_path(self.root, self.eval_split)
        if not path.is_file():
            raise FileNotFoundError(
                f"seqmap file not found: {path}. KITTI tracking has no official val split; "
                "supply evaluate_tracking.seqmap.<split> next to label_02/."
            )
        return dict(read_seqmap(path))

    def compute_split_hash(self) -> str:
        payload = {
            "dataset_id": self.dataset_id,
            "version": self.dataset_version,
            "split": self.eval_split,
            "sequences": sorted(self.list_sequences()),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def assert_disjoint(train_split: Iterable[str], eval_split: Iterable[str]) -> None:
    """Raise ValueError naming every sequence that appears in both splits."""
    shared = sorted(set(train_split) & set(eval_split))
    if shared:
        raise ValueError(
            f"train and eval splits share {len(shared)} sequence(s) (leakage): {', '.join(shared)}"
        )


def check_split_integrity(root: str | Path, eval_split: str, train_split: str | None = None) -> None:
    """Sequence-level leakage check against sibling seqmaps that exist on disk.

    ``val`` is paired with ``training_minus_val`` automatically (and vice versa) when that
    seqmap exists; an explicit ``train_split`` is always checked (``training`` with ``val``
    therefore raises, since val is a subset of training). Evaluating ``training`` warns that
    it contains val.
    """
    eval_seqs = [s for s, _ in read_seqmap(seqmap_path(Path(root), eval_split))]
    if train_split is None:
        sibling = {
            "val": "training_minus_val", "val_clean": "training_minus_val",
            "training_minus_val": "val",
        }.get(eval_split)
        if sibling and seqmap_path(Path(root), sibling).is_file():
            train_split = sibling
    if train_split is not None:
        if train_split == eval_split:
            raise ValueError(f"train split and eval split are both '{eval_split}'")
        train_path = seqmap_path(Path(root), train_split)
        if not train_path.is_file():
            raise FileNotFoundError(f"train seqmap not found: {train_path}")
        assert_disjoint([s for s, _ in read_seqmap(train_path)], eval_seqs)
    if eval_split == "val_clean" and not seqmap_path(Path(root), "val").is_file():
        logger.warning("val seqmap missing; the val_clean subset-of-val check is skipped")
    elif eval_split == "val_clean":
        val_lengths = dict(read_seqmap(seqmap_path(Path(root), "val")))
        clean_lengths = dict(read_seqmap(seqmap_path(Path(root), eval_split)))
        extra = sorted(set(clean_lengths) - set(val_lengths))
        if extra:
            raise ValueError(f"val_clean must be a subset of val; not in val: {', '.join(extra)}")
        resized = sorted(s for s, n in clean_lengths.items() if n != val_lengths[s])
        if resized:  # whole sequences only: a truncated sequence would be a frame-level split
            raise ValueError(
                f"val_clean must keep whole val sequences; frame count differs for: {', '.join(resized)}"
            )
    if eval_split == "training" and seqmap_path(Path(root), "val").is_file():
        logger.warning(
            "Evaluating split 'training', which contains the 'val' sequences; "
            "use 'training_minus_val' for training-side numbers."
        )


# --------------------------------------------------------------------------- detections cache


@dataclass(frozen=True)
class DetectionsCache:
    detector_id: str
    class_names: list[str]
    detections: DetectionsBySeq
    split: str | None = None
    split_hash: str | None = None


def write_detections_cache(
    path: str | Path,
    detector_id: str,
    class_names: list[str],
    detections: DetectionsBySeq,
    split: str | None = None,
    split_hash: str | None = None,
) -> Path:
    payload = {
        "detector_id": detector_id,
        "class_names": list(class_names),
        "split": split,
        "split_hash": split_hash,
        "sequences": {
            seq: {
                str(f): [[*d.bbox, d.confidence, d.class_id] for d in dets]
                for f, dets in sorted(frames.items())
            }
            for seq, frames in sorted(detections.items())
        },
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, sort_keys=True))
    return out


def load_detections_cache(path: str | Path) -> DetectionsCache:
    data = json.loads(Path(path).read_text())
    names = data["class_names"]

    def name_of(i: int) -> str:
        return names[i] if 0 <= i < len(names) else f"cls{i}"

    dets: DetectionsBySeq = {}
    for seq, frames in data["sequences"].items():
        dets[seq] = {
            int(f): [
                Detection(int(r[5]), name_of(int(r[5])), float(r[4]), tuple(map(float, r[:4])))
                for r in rows
            ]
            for f, rows in frames.items()
        }
    return DetectionsCache(
        data["detector_id"], names, dets, data.get("split"), data.get("split_hash")
    )


def validate_cache_for(cache: DetectionsCache, adapter: SeqmapKITTITrackingAdapter) -> None:
    """Raise ValueError unless the cache was computed for exactly this adapter's split."""
    if cache.split is None or cache.split_hash is None:
        raise ValueError("detections cache has no split/split_hash metadata; recompute it")
    if cache.split != adapter.eval_split:
        raise ValueError(f"cache split '{cache.split}' != requested split '{adapter.eval_split}'")
    if cache.split_hash != adapter.compute_split_hash():
        raise ValueError(
            f"cache split_hash {cache.split_hash} != adapter split_hash "
            f"{adapter.compute_split_hash()} (the split's sequence list changed)"
        )
    if set(cache.detections) != set(adapter.list_sequences()):
        raise ValueError(
            f"cache sequences {sorted(cache.detections)} != split sequences "
            f"{sorted(adapter.list_sequences())}"
        )
    if list(cache.class_names) != list(adapter.class_names()):
        raise ValueError("cache class_names differ from adapter.class_names()")


def subset_detections_cache(
    source: DetectionsCache, adapter: SeqmapKITTITrackingAdapter
) -> DetectionsCache:
    """Restrict ``source`` to ``adapter``'s sequences (same per-frame detections, no recompute).

    ``source`` is validated here against its own split (``validate_cache_for``), so a stale or
    unlabelled cache can never be re-stamped with ``adapter``'s split. Raises if a sequence of the
    adapter's split is missing from ``source``, declares a different frame count there, or the
    class sets differ.
    """
    if source.split not in ALLOWED_SPLITS:
        raise ValueError(f"source cache split {source.split!r} not in {ALLOWED_SPLITS}")
    source_adapter = SeqmapKITTITrackingAdapter(adapter.root, split=source.split, profile=adapter.profile)
    validate_cache_for(source, source_adapter)
    wanted = set(adapter.list_sequences())
    missing = sorted(wanted - set(source.detections))
    if missing:
        raise ValueError(f"source detections cache lacks sequence(s): {', '.join(missing)}")
    src_len, dst_len = source_adapter.sequence_lengths(), adapter.sequence_lengths()
    resized = sorted(seq for seq in wanted if src_len[seq] != dst_len[seq])
    if resized:
        raise ValueError(f"frame count differs between source and target split for: {', '.join(resized)}")
    if list(source.class_names) != list(adapter.class_names()):
        raise ValueError("source cache class_names differ from adapter.class_names()")
    return DetectionsCache(
        detector_id=source.detector_id,
        class_names=list(source.class_names),
        detections={seq: source.detections[seq] for seq in sorted(wanted)},
        split=adapter.eval_split,
        split_hash=adapter.compute_split_hash(),
    )


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_image(frame) -> np.ndarray:
    path = uri_to_local_path(frame.cameras["cam2"].image_uri)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img


def compute_detections_cache(
    adapter: SeqmapKITTITrackingAdapter,
    detect_fn: Callable[[np.ndarray], list[Detection]],
    detector_id: str,
) -> DetectionsCache:
    """Run ``detect_fn(bgr_image)`` once over every frame of the adapter's split."""
    dets: DetectionsBySeq = {}
    for seq in adapter.list_sequences():
        dets[seq] = {}
        for frame in adapter.iter_frames(seq):
            dets[seq][int(frame.frame_id)] = detect_fn(_read_image(frame))
    return DetectionsCache(
        detector_id, list(adapter.class_names()), dets,
        adapter.eval_split, adapter.compute_split_hash(),
    )


def yolo_detect_fn(weights: str | Path, class_names: list[str], device: str = "cpu"):
    """Build a ``detect_fn`` around a local Ultralytics YOLO weights file (never downloads).

    Model classes are mapped to ``class_names`` by case-insensitive name; others are dropped.
    """
    from ultralytics import YOLO

    if not Path(weights).is_file():
        raise FileNotFoundError(f"detector weights not found: {weights}")
    model = YOLO(str(weights))
    lookup = {n.lower(): i for i, n in enumerate(class_names)}

    def detect(img: np.ndarray) -> list[Detection]:
        out: list[Detection] = []
        res = model.predict(img, device=device, verbose=False)[0]
        for box, conf, cls in zip(
            res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist(), strict=True
        ):
            idx = lookup.get(str(res.names[int(cls)]).lower())
            if idx is not None:
                out.append(Detection(idx, class_names[idx], float(conf), tuple(box)))
        return out

    return detect


# --------------------------------------------------------------------------- tracking


def run_tracker_on_split(
    tracker_name: str,
    adapter: SeqmapKITTITrackingAdapter,
    cache: DetectionsCache,
    trackers_root: str | Path,
    config_path: str | Path | None = None,
    seq_lengths: Mapping[str, int] | None = None,
) -> Path:
    """Track every sequence of the split with cached detections; write TrackEval result files.

    The cache must match the adapter's split (``validate_cache_for``). ``seq_lengths`` defaults
    to the seqmap's declared frame counts; a sequence with more images than declared raises
    ValueError (TrackEval would otherwise reject the result file or score the wrong frames).
    A fresh tracker per sequence guarantees ids never bleed across sequences. Returns
    ``<trackers_root>/<tracker_name>/data``.
    """
    validate_cache_for(cache, adapter)
    lengths = dict(seq_lengths) if seq_lengths is not None else adapter.sequence_lengths()
    data_dir = Path(trackers_root) / tracker_name / "data"
    class_names = list(adapter.class_names())
    for seq in adapter.list_sequences():
        declared = lengths[seq]
        tracker = TrackerFactory.create(tracker_name, class_names, config_path=config_path)
        tracks_by_frame: dict[int, list[TrackedObject]] = {}
        n_images = 0
        for frame in adapter.iter_frames(seq):
            f = int(frame.frame_id)
            n_images += 1
            if f >= declared or n_images > declared:
                raise ValueError(
                    f"sequence {seq}: image/frame {f} exceeds the {declared} frames declared "
                    "in the seqmap"
                )
            tracks = tracker.update(cache.detections.get(seq, {}).get(f, []), _read_image(frame))
            tracks = [t for t in tracks if t.class_name != "DontCare"]
            if tracks:
                tracks_by_frame[f] = tracks
        write_kitti_tracking_results(tracks_by_frame, data_dir / f"{seq}.txt", num_frames=declared)
        logger.info("%s: %s tracked (%d/%d frames)", tracker_name, seq, n_images, declared)
    return data_dir
