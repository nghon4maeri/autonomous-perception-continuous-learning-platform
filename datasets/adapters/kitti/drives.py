"""KITTI raw-drive identity and the flywheel drive-leakage guard (ADR-021).

The S3 flywheel picks hard cases from the KITTI *tracking* replay and adds them to train,
while the promotion gate evaluates on the KITTI *object* val split (3DOP). Both benchmarks
are sampled from the same raw drives, so a frame from a val drive in train makes the gate
meaningless. Rule: every frame the flywheel adds must come from a drive that is disjoint
from the drives of object val. Unknown drives are rejected (fail-closed).

Sources of drive identity
-------------------------
* Object frames: the object devkit files ``mapping/train_mapping.txt`` (one line per raw
  frame: ``<date> <drive> <raw frame>``) and ``mapping/train_rand.txt`` (one comma-separated
  line; entry ``i`` is taken as the 1-based line of ``train_mapping.txt`` for object frame
  ``i``). The devkit needs a KITTI login, so the owner downloads it. The index convention is
  not trusted on structure alone: ``verify_tracking_offsets`` must pass on the real files
  (``derive_tracking_drives`` always runs it).
* Tracking sequences: no official mapping file was found. ``derive_tracking_drives``
  derives each sequence's drive from pixel-identical (tracking frame, object frame) pairs.
  Assumption: a tracking sequence is one contiguous segment of one raw drive, so its
  unmatched frames share the drive of its matched ones. ``verify_tracking_offsets`` checks
  this on the matched frames: raw frame - tracking frame must be one constant per sequence.
  A wrong ``train_rand`` convention also breaks that constant.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

N_OBJECT_TRAINING_FRAMES = 7481
_DRIVE_RE = re.compile(r"([0-9]{4}_[0-9]{2}_[0-9]{2})_drive_[0-9]{4}_sync")
_SEQ_RE = re.compile(r"[0-9]{4}")
_FRAME_RE = re.compile(r"[0-9]{6}")
_INT_RE = re.compile(r"[0-9]+")

Benchmark = Literal["object", "tracking"]
Split = Literal["training", "testing"]


class DriveLeakageError(Exception):
    """Flywheel frames overlap the protected (val) drives or have no known drive.

    Not a ``ValueError`` on purpose: configuration errors raise ``ValueError``, and a caller's
    ``except ValueError`` must not swallow a leak.
    """

    def __init__(self, message: str, *, overlapping: dict[str, int], unknown: list[str]):
        super().__init__(message)
        self.overlapping = overlapping
        self.unknown = unknown


@dataclass(frozen=True)
class FrameRef:
    """A KITTI frame: ``object/<split>/<6-digit id>`` or ``tracking/<split>/<seq>/<frame>``.

    ``split`` is ``training`` or ``testing``. Testing ids reuse training ids but come from other
    drives, and no drive mapping exists for them, so testing frames always resolve to unknown.
    """

    benchmark: Benchmark
    split: Split
    sequence: str | None
    frame: str

    def __post_init__(self) -> None:
        ok_frame = _FRAME_RE.fullmatch(self.frame) is not None and self.split in (
            "training",
            "testing",
        )
        if self.benchmark == "object":
            ok = ok_frame and self.sequence is None
        elif self.benchmark == "tracking":
            ok = ok_frame and self.sequence is not None and _SEQ_RE.fullmatch(self.sequence)
        else:
            ok = False
        if not ok:
            raise ValueError(f"invalid KITTI frame ref: {self!r}")

    @classmethod
    def parse(cls, ref: str) -> FrameRef:
        """Parse ``object/<split>/NNNNNN`` or ``tracking/<split>/NNNN/NNNNNN``."""
        parts = ref.split("/")
        if parts[0] == "object" and len(parts) == 3:
            return cls("object", parts[1], None, parts[2])  # type: ignore[arg-type]
        if parts[0] == "tracking" and len(parts) == 4:
            return cls("tracking", parts[1], parts[2], parts[3])  # type: ignore[arg-type]
        raise ValueError(
            f"not a KITTI frame ref: {ref!r} (object/<split>/NNNNNN or tracking/<split>/NNNN/NNNNNN)"
        )

    def __str__(self) -> str:
        if self.benchmark == "object":
            return f"object/{self.split}/{self.frame}"
        return f"tracking/{self.split}/{self.sequence}/{self.frame}"


@dataclass(frozen=True)
class GuardReport:
    """Result of a passing ``check_flywheel_frames``: frame count and the drives they use."""

    n_frames: int
    drives: frozenset[str]
    protected: frozenset[str] = field(repr=False)


@dataclass(frozen=True)
class RawFrame:
    """Position of an object training frame in the raw data."""

    drive: str
    raw_frame: int


def _check_drive(name: str, where: str) -> str:
    if not _DRIVE_RE.fullmatch(name):
        raise ValueError(f"{where}: not a raw drive name: {name!r}")
    return name


def _check_match(seq: str, frame: str, obj: str) -> None:
    if not (_SEQ_RE.fullmatch(seq) and _FRAME_RE.fullmatch(frame) and _FRAME_RE.fullmatch(obj)):
        raise ValueError(f"malformed match (seq NNNN, frames NNNNNN): {(seq, frame, obj)!r}")


def _content_lines(path: Path) -> list[str]:
    """Lines without trailing blank lines; an interior blank line would shift 1-based indexes."""
    lines = path.read_text(encoding="utf-8").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            raise ValueError(f"{path} line {i}: blank line inside the file")
    return lines


def load_object_raw_frames(
    mapping_path: Path, rand_path: Path, *, n_frames: int = N_OBJECT_TRAINING_FRAMES
) -> dict[str, RawFrame]:
    """Object training frame id (``000123``) -> raw drive and raw frame, from the devkit."""
    rows: list[RawFrame] = []
    for i, ln in enumerate(_content_lines(mapping_path), 1):
        cols = ln.split()
        where = f"{mapping_path} line {i}"
        if len(cols) != 3 or not _INT_RE.fullmatch(cols[2]):
            raise ValueError(f"{where}: expected '<date> <drive> <raw frame>'")
        drive = _check_drive(cols[1], where)
        if not drive.startswith(cols[0] + "_drive_"):
            raise ValueError(f"{where}: date {cols[0]} does not match drive {drive}")
        rows.append(RawFrame(drive, int(cols[2])))
    text = rand_path.read_text(encoding="utf-8").replace("\r", "")
    # one or more lines of comma-separated integers; a comma at a line end is allowed
    lines = [ln.strip() for ln in text.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if any(not ln for ln in lines):
        raise ValueError(f"{rand_path}: blank line inside the file")
    lines = [ln.removesuffix(",") for ln in lines]
    fields_list = [x.strip() for x in ",".join(lines).split(",")]
    if any(not _INT_RE.fullmatch(x) for x in fields_list):
        raise ValueError(f"{rand_path}: empty or non-integer entry (expected 'n1,n2,...')")
    rand = [int(x) for x in fields_list]
    if len(rand) != n_frames or len(rows) != n_frames:
        raise ValueError(
            f"{rand_path}: {len(rand)} entries and {mapping_path}: {len(rows)} lines, "
            f"expected {n_frames} each"
        )
    if sorted(rand) != list(range(1, n_frames + 1)):
        raise ValueError(f"{rand_path}: not a permutation of 1..{n_frames}")
    return {f"{i:06d}": rows[r - 1] for i, r in enumerate(rand)}


def load_object_drive_map(
    mapping_path: Path, rand_path: Path, *, n_frames: int = N_OBJECT_TRAINING_FRAMES
) -> dict[str, str]:
    """Object training frame id -> raw drive name."""
    raw = load_object_raw_frames(mapping_path, rand_path, n_frames=n_frames)
    return {k: v.drive for k, v in raw.items()}


def load_tracking_drive_map(path: Path) -> dict[str, str]:
    """``<seq> <drive>`` lines; the file must name its source in a ``# source:`` comment.

    This bypasses the pixel/offset verification; use only for an owner-verified list.
    """
    text = path.read_text(encoding="utf-8")
    if not re.search(r"^#\s*source:\s*\S", text, re.MULTILINE):
        raise ValueError(f"{path}: missing '# source: ...' line (where the mapping comes from)")
    out: dict[str, str] = {}
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        cols = ln.split()
        if len(cols) != 2 or not _SEQ_RE.fullmatch(cols[0]):
            raise ValueError(f"{path} line {i}: expected '<NNNN> <drive>'")
        if cols[0] in out:
            raise ValueError(f"{path} line {i}: duplicate sequence {cols[0]}")
        out[cols[0]] = _check_drive(cols[1], f"{path} line {i}")
    return out


def _tracking_drives_from_matches(
    matches: Iterable[tuple[str, str, str]], object_drives: Mapping[str, str]
) -> dict[str, str]:
    """Tracking sequence -> drive from pixel-identical (seq, tracking frame, object frame) triples.

    Every match of a sequence must point at the same drive; otherwise the derivation is refused.
    """
    seen: dict[str, set[str]] = {}
    for seq, _frame, obj in matches:
        _check_match(seq, _frame, obj)
        if obj not in object_drives:
            raise ValueError(f"object frame {obj} (matched by tracking {seq}) has no drive mapping")
        seen.setdefault(seq, set()).add(object_drives[obj])
    out = {}
    for seq, drives in sorted(seen.items()):
        if len(drives) != 1:
            raise ValueError(f"tracking sequence {seq} matches several drives: {sorted(drives)}")
        out[seq] = next(iter(drives))
    return out


def verify_tracking_offsets(
    matches: Iterable[tuple[str, str, str]], object_raw: Mapping[str, RawFrame]
) -> dict[str, int]:
    """Per sequence, raw frame - tracking frame must be one constant (sequence = one segment).

    Returns the offset per sequence. Fails on a sequence spanning drives or on a wrong
    ``train_rand`` convention (which scatters matches over unrelated raw frames).

    Limit: only matched frames are checked. Unmatched frames of a sequence are trusted to be
    in the same raw segment (KITTI tracking sequences are cut from one drive). Measured on the
    local data (scripts/kitti_drive_overlap.py, 2026-12-21): 10-321 matches per sequence, but
    sequence 0000 is matched only in frames 109-151 and the largest unmatched run is 145 frames
    (0009); the guard does not prove the assumption for unmatched frames.
    """
    matches = list(matches)
    if not matches:
        raise ValueError("no pixel matches to verify")
    offsets: dict[str, set[int]] = {}
    drives: dict[str, set[str]] = {}
    frames: dict[str, set[str]] = {}
    for seq, frame, obj in matches:
        _check_match(seq, frame, obj)
        if obj not in object_raw:
            raise ValueError(f"object frame {obj} (matched by tracking {seq}) has no raw mapping")
        r = object_raw[obj]
        offsets.setdefault(seq, set()).add(r.raw_frame - int(frame))
        drives.setdefault(seq, set()).add(r.drive)
        frames.setdefault(seq, set()).add(frame)
    few = sorted(s for s, f in frames.items() if len(f) < 2)
    if few:
        raise ValueError(f"tracking sequences with < 2 matched frames cannot be verified: {few}")
    bad = {
        s: {"offsets": sorted(o)[:5], "drives": sorted(drives[s])}
        for s, o in offsets.items()
        if len(o) != 1 or len(drives[s]) != 1 or min(o) < 0
    }
    if bad:
        raise ValueError(f"tracking sequences not one contiguous raw segment: {bad}")
    return {s: next(iter(o)) for s, o in sorted(offsets.items())}


def derive_tracking_drives(
    matches: Iterable[tuple[str, str, str]], object_raw: Mapping[str, RawFrame]
) -> dict[str, str]:
    """The only supported way to get tracking drives: verify offsets, then derive drive names."""
    matches = list(matches)
    verify_tracking_offsets(matches, object_raw)
    return _tracking_drives_from_matches(matches, {k: v.drive for k, v in object_raw.items()})


def protected_drives(object_drives: Mapping[str, str], val_ids: Sequence[str]) -> frozenset[str]:
    """Drives of the object val split; every val id must be mapped."""
    val_ids = list(val_ids)
    if not val_ids:
        raise ValueError("val id list is empty")
    missing = [v for v in val_ids if v not in object_drives]
    if missing:
        raise ValueError(
            f"val frames without a drive mapping: {missing[:5]} ({len(missing)} total)"
        )
    return frozenset(object_drives[v] for v in val_ids)


def assert_disjoint_splits(
    object_drives: Mapping[str, str], val_ids: Sequence[str], train_ids: Sequence[str]
) -> None:
    """The object train and val splits must not share a drive (3DOP is assumed drive-level)."""
    val_ids, train_ids = list(val_ids), list(train_ids)
    if not train_ids:
        raise ValueError("train id list is empty")
    missing = [t for t in train_ids if t not in object_drives]
    if missing:
        raise ValueError(
            f"train frames without a drive mapping: {missing[:5]} ({len(missing)} total)"
        )
    shared = protected_drives(object_drives, val_ids) & {object_drives[t] for t in train_ids}
    if shared:
        raise ValueError(f"object train and val share drives: {sorted(shared)}")


def _drive_of(f: FrameRef, object_drives: Mapping[str, str], tracking_drives: Mapping[str, str]):
    if f.split != "training":
        return None  # no drive mapping exists for testing frames
    if f.benchmark == "object":
        return object_drives.get(f.frame)
    return tracking_drives.get(f.sequence or "")


def check_flywheel_frames(
    frames: Iterable[FrameRef],
    *,
    object_drives: Mapping[str, str],
    tracking_drives: Mapping[str, str],
    protected: frozenset[str],
) -> GuardReport:
    """Raise ``DriveLeakageError`` unless every frame has a known drive outside ``protected``."""
    if not protected:
        raise ValueError("protected drive set is empty: load the object val drive mapping first")
    for d in protected:
        _check_drive(d, "protected drive set")
    frames = list(frames)
    if not frames:
        raise ValueError("no flywheel frames to check")
    overlap: Counter[str] = Counter()
    unknown: list[str] = []
    drives: set[str] = set()
    for f in frames:
        d = _drive_of(f, object_drives, tracking_drives)
        if d is not None:
            _check_drive(d, f"drive of {f}")
        if d is None:
            unknown.append(str(f))
        elif d in protected:
            overlap[d] += 1
        else:
            drives.add(d)
    if overlap or unknown:
        parts = []
        if overlap:
            parts.append(f"{sum(overlap.values())} frame(s) from val drives {sorted(overlap)}")
        if unknown:
            parts.append(f"{len(unknown)} frame(s) with unknown drive, e.g. {unknown[:3]}")
        raise DriveLeakageError(
            "flywheel frames rejected: " + "; ".join(parts),
            overlapping=dict(overlap),
            unknown=unknown,
        )
    return GuardReport(n_frames=len(frames), drives=frozenset(drives), protected=protected)
