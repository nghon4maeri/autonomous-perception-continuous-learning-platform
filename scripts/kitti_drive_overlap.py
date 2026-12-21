"""Find KITTI tracking frames that are pixel-identical to object training frames (ADR-021).

A pixel-identical pair is the same raw frame, so the tracking sequence and the object frame
come from the same raw drive. The summary tells which tracking sequences share frames with
the object val split (3DOP) — the flywheel must never add those to train — and gives the
(seq, tracking frame, object frame) triples that ``datasets.adapters.kitti.drives.
derive_tracking_drives`` turns into drive names once the object devkit mapping exists.

This is a lower bound on overlap: a sequence with no identical frame may still share a drive.

    python scripts/kitti_drive_overlap.py --kitti-root ~/datasets/kitti \\
        --out datasets/metadata/kitti_tracking_object_overlap.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np


def pixel_digest(img: np.ndarray) -> str:
    """sha256 of the decoded pixels and shape (PNG encoding differences do not matter)."""
    h = hashlib.sha256(f"{img.shape}|{img.dtype}".encode())
    h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest()


def _digest_file(path: str) -> tuple[str, str | None]:
    import cv2  # imported in the worker process; keeps the pure helpers importable without cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return path, None if img is None else pixel_digest(img)


def find_matches(
    object_digests: Mapping[str, str], tracking_digests: Mapping[tuple[str, str], str]
) -> list[tuple[str, str, str]]:
    """Sorted (seq, tracking frame, object frame) triples with identical pixels.

    A digest shared by several object frames (blank or duplicated image) is ambiguous and is
    not used as evidence.
    """
    by_digest: dict[str, list[str]] = {}
    for obj, d in object_digests.items():
        by_digest.setdefault(d, []).append(obj)
    by_digest = {d: objs for d, objs in by_digest.items() if len(objs) == 1}
    out = [
        (seq, fr, obj) for (seq, fr), d in tracking_digests.items() for obj in by_digest.get(d, [])
    ]
    return sorted(out)


def ambiguous_digest_frames(object_digests: Mapping[str, str]) -> int:
    """Number of object frames whose digest is shared with another object frame (not evidence)."""
    counts: dict[str, int] = {}
    for d in object_digests.values():
        counts[d] = counts.get(d, 0) + 1
    return sum(c for c in counts.values() if c > 1)


def summarise(
    matches: Iterable[tuple[str, str, str]],
    *,
    val_ids: set[str],
    train_ids: set[str],
    sequences: Iterable[str],
) -> dict[str, Any]:
    """Per tracking sequence: how many matches land on object val, train or neither."""
    per: dict[str, dict[str, int]] = {}
    for seq, _fr, obj in matches:
        c = per.setdefault(seq, {"val": 0, "train": 0, "other": 0})
        c["val" if obj in val_ids else "train" if obj in train_ids else "other"] += 1
    return {
        "per_sequence": dict(sorted(per.items())),
        # any val overlap protects the sequence
        "val_sequences": sorted(s for s, c in per.items() if c["val"]),
        "train_only_sequences": sorted(
            s for s, c in per.items() if c["train"] and not c["val"] and not c["other"]
        ),
        "mixed_sequences": sorted(s for s, c in per.items() if c["val"] and c["train"]),
        "other_sequences": sorted(s for s, c in per.items() if c["other"]),
        "unmatched_sequences": sorted(set(sequences) - set(per)),
    }


def check_imagesets(val_ids: set[str], train_ids: set[str], object_ids: set[str]) -> list[str]:
    """Problems with the object ImageSets: val/train must be disjoint and name existing frames."""
    problems = []
    if not val_ids or not train_ids:
        problems.append("val or train id list is empty")
    if object_ids - (val_ids | train_ids):
        problems.append(f"{len(object_ids - (val_ids | train_ids))} object frames in neither split")
    if val_ids & train_ids:
        problems.append(f"{len(val_ids & train_ids)} ids in both val and train")
    missing = (val_ids | train_ids) - object_ids
    if missing:
        problems.append(
            f"{len(missing)} ImageSets ids without an image, e.g. {sorted(missing)[:3]}"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--kitti-root", type=Path, default=Path.home() / "datasets/kitti")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    root = args.kitti_root.expanduser()
    sets = root / "object/ImageSets"
    obj_files = sorted((root / "object/training/image_2").glob("*.png"))
    trk_files = sorted((root / "tracking/training/image_02").glob("*/*.png"))
    if not obj_files or not trk_files:
        print(f"error: no object or tracking images under {root}", file=sys.stderr)
        return 2
    if not (sets / "val.txt").is_file() or not (sets / "train.txt").is_file():
        print(f"error: {sets}/val.txt or train.txt missing", file=sys.stderr)
        return 2
    try:
        with ProcessPoolExecutor(args.workers) as ex:
            od = dict(ex.map(_digest_file, map(str, obj_files), chunksize=64))
            td = dict(ex.map(_digest_file, map(str, trk_files), chunksize=64))
    except BrokenProcessPool as e:
        print(
            f"error: an image worker died ({e}); rerun with --workers 1 to see the file",
            file=sys.stderr,
        )
        return 2
    unreadable = [k for k, v in {**od, **td}.items() if v is None]
    if unreadable:
        print(f"error: {len(unreadable)} unreadable images, e.g. {unreadable[:3]}", file=sys.stderr)
        return 2
    obj = {Path(k).stem: v for k, v in od.items()}
    trk = {(Path(k).parent.name, Path(k).stem): v for k, v in td.items()}
    val_ids = set((sets / "val.txt").read_text(encoding="utf-8").split())
    train_ids = set((sets / "train.txt").read_text(encoding="utf-8").split())
    problems = check_imagesets(val_ids, train_ids, set(obj))
    if problems:
        print("error: " + "; ".join(problems), file=sys.stderr)
        return 2
    matches = find_matches(obj, trk)
    summary = summarise(
        matches, val_ids=val_ids, train_ids=train_ids, sequences=sorted({s for s, _ in trk})
    )
    report = {
        "n_object_frames": len(obj),
        "n_val_ids": len(val_ids),
        "n_train_ids": len(train_ids),
        "n_tracking_frames": len(trk),
        "n_matches": len(matches),
        "n_ambiguous_object_frames": ambiguous_digest_frames(obj),
        **summary,
        "matches": matches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
    tmp.replace(args.out)  # atomic on the same filesystem
    print(json.dumps({k: v for k, v in report.items() if k not in ("matches", "per_sequence")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
