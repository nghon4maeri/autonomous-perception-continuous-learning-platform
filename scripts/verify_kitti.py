#!/usr/bin/env python3
"""Read-only check that downloaded KITTI data is usable by APCL (blocker B2).

Object detection root (``$APCL_DATA_ROOT/kitti/object`` or ``--object-root``):
  - training/{image_2,label_2,calib} exist and hold the same frame indices
  - ImageSets/{train,val}.txt exist, are disjoint, and every listed index has image+label+calib
  - a few val frames load through KITTIDetectionAdapter with validate_sensor_frame() == []
  - calibration has P2, R0_rect, Tr_velo_to_cam (needed for intrinsics/extrinsics)

Tracking root (``$APCL_DATA_ROOT/kitti/tracking`` or ``--tracking-root``):
  - training/{image_02/<seq>/, label_02/<seq>.txt, calib/<seq>.txt} consistent per sequence
  - seqmaps for ``val`` (and ``training_minus_val`` if present) exist, are disjoint, and the
    declared frame counts match the images on disk
  - a few frames load through the seqmap adapter with validate_sensor_frame() == [] and the
    parsed calibration has R0_rect + Tr_velo_to_cam (confirms the tracking calib text format)

Prints compute_split_hash() for every split checked. Exit 0 only if all checks pass.
Never writes, downloads or modifies anything.

Usage:  python scripts/verify_kitti.py [--object-root DIR] [--tracking-root DIR]
                                       [--only object|tracking] [--samples N]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from datasets.adapters.validation import validate_sensor_frame  # noqa: E402

REQUIRED_CALIB_KEYS = ("P2", "R0_rect", "Tr_velo_to_cam")


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def check(self, ok: bool, msg: str) -> bool:
        (self.passed if ok else self.failed).append(msg)
        return ok


def _stems(directory: Path, suffix: str) -> set[str]:
    return {p.stem for p in directory.glob(f"*{suffix}")} if directory.is_dir() else set()


def _sample(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def verify_object(root: Path, samples: int, rep: Report) -> None:
    from datasets.adapters.kitti.adapter import KITTIDetectionAdapter

    tr = root / "training"
    imgs, labels, calibs = (_stems(tr / "image_2", ".png"), _stems(tr / "label_2", ".txt"),
                            _stems(tr / "calib", ".txt"))
    if not rep.check(bool(imgs), f"object: training/image_2 has PNGs ({len(imgs)})"):
        return
    rep.check(imgs == labels == calibs,
              f"object: image_2/label_2/calib hold the same indices "
              f"({len(imgs)}/{len(labels)}/{len(calibs)})")

    splits: dict[str, list[str]] = {}
    for split in ("train", "val"):
        try:
            splits[split] = KITTIDetectionAdapter(root, split=split, profile="local-gpu").list_sequences()
        except (FileNotFoundError, ValueError) as exc:  # missing or overlapping ImageSets
            rep.check(False, f"object: ImageSets/{split}.txt — {exc}")
            return
        missing = sorted(set(splits[split]) - (imgs & labels & calibs))
        rep.check(not missing, f"object: every {split} index has image+label+calib"
                  + (f" (missing e.g. {missing[:5]})" if missing else f" ({len(splits[split])})"))
    rep.check(not set(splits["train"]) & set(splits["val"]), "object: train ∩ val = ∅")

    for split in ("train", "val"):
        adapter = KITTIDetectionAdapter(root, split=split, profile="local-gpu")
        rep.info.append(f"object split_hash[{split}] = {adapter.compute_split_hash()}")

    adapter = KITTIDetectionAdapter(root, split="val", profile="local-gpu")
    for idx in _sample(splits["val"], samples):
        calib = adapter.get_calibration(idx)
        missing_keys = [k for k in REQUIRED_CALIB_KEYS if k not in calib]
        rep.check(not missing_keys, f"object: calib {idx} has {REQUIRED_CALIB_KEYS}"
                  + (f" (missing {missing_keys})" if missing_keys else ""))
        for frame in adapter.iter_frames(idx):
            issues = validate_sensor_frame(frame)
            rep.check(not issues, f"object: frame {idx} validates" + (f": {issues[:3]}" if issues else ""))


def verify_tracking(root: Path, samples: int, rep: Report) -> None:
    from src.perception.tracking.kitti_pipeline import (
        SeqmapKITTITrackingAdapter,
        assert_disjoint,
        seqmap_path,
    )

    tr = root / "training"
    img_root = tr / "image_02"
    seq_dirs = sorted(p.name for p in img_root.iterdir() if p.is_dir()) if img_root.is_dir() else []
    if not rep.check(bool(seq_dirs), f"tracking: training/image_02 has sequences ({len(seq_dirs)})"):
        return
    for seq in seq_dirs:
        ok = (tr / "label_02" / f"{seq}.txt").is_file() and (tr / "calib" / f"{seq}.txt").is_file()
        rep.check(ok, f"tracking: sequence {seq} has label_02 + calib")

    present = [s for s in ("val", "training_minus_val", "training") if seqmap_path(root, s).is_file()]
    if not rep.check("val" in present, f"tracking: seqmap val exists ({seqmap_path(root, 'val')})"):
        return
    seqs: dict[str, list[str]] = {}
    for split in present:
        adapter = SeqmapKITTITrackingAdapter(root, split=split, profile="local-gpu")
        lengths = adapter.sequence_lengths()
        seqs[split] = list(lengths)
        rep.info.append(f"tracking split_hash[{split}] = {adapter.compute_split_hash()} "
                        f"(sequences {', '.join(lengths)})")
        for seq, declared in lengths.items():
            on_disk = len(list((img_root / seq).glob("*.png")))
            rep.check(on_disk == declared,
                      f"tracking: {split} seq {seq} seqmap frames={declared} vs images={on_disk}")
    if "training_minus_val" in seqs:
        try:
            assert_disjoint(seqs["training_minus_val"], seqs["val"])
            rep.check(True, "tracking: training_minus_val ∩ val = ∅")
        except ValueError as exc:
            rep.check(False, f"tracking: {exc}")

    adapter = SeqmapKITTITrackingAdapter(root, split="val", profile="local-gpu")
    for seq in seqs["val"]:
        calib = adapter.get_calibration(seq)
        missing_keys = [k for k in REQUIRED_CALIB_KEYS if k not in calib]
        rep.check(not missing_keys, f"tracking: calib {seq} parsed with {REQUIRED_CALIB_KEYS}"
                  + (f" (missing {missing_keys} — check the calib text format)" if missing_keys else ""))
        frames = list(adapter.iter_frames(seq))
        for frame in _sample(frames, samples):
            issues = validate_sensor_frame(frame)
            rep.check(not issues, f"tracking: {seq}/{frame.frame_id} validates"
                      + (f": {issues[:3]}" if issues else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--object-root", type=Path, help="KITTI object root (default $APCL_DATA_ROOT/kitti/object)")
    ap.add_argument("--tracking-root", type=Path, help="KITTI tracking root (default $APCL_DATA_ROOT/kitti/tracking)")
    ap.add_argument("--only", choices=("object", "tracking"))
    ap.add_argument("--samples", type=int, default=5, help="frames to load and validate per split")
    args = ap.parse_args(argv)

    rep = Report()
    targets = [("object", args.object_root, "kitti", verify_object),
               ("tracking", args.tracking_root, "kitti_tracking", verify_tracking)]
    for name, explicit, dataset_id, fn in targets:
        if args.only and args.only != name:
            continue
        try:
            root = resolve_dataset_root(dataset_id, explicit)
        except FileNotFoundError as exc:
            rep.check(False, f"{name}: {exc}")
            continue
        if rep.check(root.is_dir(), f"{name}: root exists ({root})"):
            fn(root, args.samples, rep)

    for msg in rep.passed:
        print(f"[PASS] {msg}")
    for msg in rep.failed:
        print(f"[FAIL] {msg}")
    for msg in rep.info:
        print(f"[INFO] {msg}")
    ok = not rep.failed
    print(f"KITTI {'READY' if ok else 'NOT READY'}: {len(rep.passed)} passed, {len(rep.failed)} failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
