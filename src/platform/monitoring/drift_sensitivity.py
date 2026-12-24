"""Offline drift-sensitivity study for the unpaired drift mode (decision C8).

The live ``drift_monitor`` service alerts on a sliding window; it cannot produce a threshold:
it logs to MLflow only on state changes and its window depends on the wall clock. This module
evaluates a fixed PLAN instead. Rules (ecc:mle-reviewer on 0666ab5, then ecc:mle-reviewer,
ecc:code-reviewer on the first T-9 draft):

- current rows are selected by EXACT replay run id (no prefix match, no time window); a run is
  the current window of at most one replicate, and the runs of one replicate share no frame;
- window geometry matches the live ``--unpaired`` monitor by default (``sampling="contiguous"``):
  the full deduplicated reference against ONE contiguous block of ``n`` current rows in replay
  order (the live monitor compares ``tail(window_rows)``, i.e. one or two sequences at a time).
  ``sampling="random"`` (equal seeded subsample of both windows) is a secondary option;
- ``n`` is fixed for the whole study (set it to the live ``--window-rows``); scores depend on n;
- the block position / subsample uses a per-REPLICATE seed derived from ``seed`` and the
  replicate number, so replicate k of every group sees the same positions (paired across levels)
  while different replicates differ;
- reference and current must share no frame, sequence or raw KITTI drive, and must not use a
  protected sequence (drives of the object-val promotion gate). Checked on the deduplicated
  windows BEFORE sampling;
- study checks (``check_study``): no unknown replicate; within a group, replicates use pairwise
  disjoint current drives (otherwise they are copies and the control max is a single draw);
- ``summarize`` proposes a threshold only when every group has >= ``min_replicates`` replicates,
  every injected group uses the same (reference, current) sequence sets as the control per
  replicate number, detection is monotonic in the injected strength and some group separates.
  Otherwise ``proposed_threshold`` is None and the status says why. Never forced.

The brightness factor of a replicate is DECLARED by the plan (the replay applied it); the module
logs the observed mean-brightness ratio so a mislabelled group is visible.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.platform.monitoring.drift import (
    DEFAULT_LOG_COLUMNS,
    MIN_ROWS,
    P_VALUE_METHODS,
    ColumnDrift,
    compute_drift,
)
from src.platform.monitoring.drift_monitor import _safe_key, run_of

SENSITIVITY_EXPERIMENT = "apcl/track-c/kitti-drift-sensitivity"
CONTROL_GROUP = "control"
PERTURBED_COLUMN = "brightness"  # the only column the injected groups change
DEFAULT_MARGIN = 1.5
DEFAULT_MIN_REPLICATES = 3
SAMPLING_MODES = ("contiguous", "random")
MAX_PARAM_CHARS = 500
_RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_GROUP_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
_GROUP_FACTOR_RE = re.compile(r"brightness-(\d+(?:\.\d+)?)")
REQUIRED_COLUMNS = ("request_id", "timestamp")


class DisjointnessError(Exception):
    """Reference and current windows share frames, sequences or raw drives, or use a protected
    sequence. Not a ValueError, so a broad ``except ValueError`` cannot swallow a leak."""


# --------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class Replicate:
    group: str  # "control" or e.g. "brightness-0.70"
    replicate: int
    brightness_factor: float  # 1.0 only for the control group
    current_run_ids: tuple[str, ...]
    reference_run_id: str


@dataclass(frozen=True)
class Plan:
    replicates: tuple[Replicate, ...]

    @property
    def reference_run_ids(self) -> list[str]:
        return sorted({r.reference_run_id for r in self.replicates})


def _check_run_id(value, where: str) -> str:
    if not isinstance(value, str) or not _RUN_ID_RE.fullmatch(value):
        raise ValueError(f"{where} must match {_RUN_ID_RE.pattern}, got {value!r}")
    return value


def parse_plan(data) -> Plan:
    """Validate a plan: ``reference_run_id`` (default) + ``replicates`` list; a replicate may
    override ``reference_run_id`` (rotated folds)."""
    if not isinstance(data, Mapping):
        raise ValueError("the plan must be a mapping with reference_run_id and replicates")
    default_ref = data.get("reference_run_id")
    if default_ref is not None:
        _check_run_id(default_ref, "reference_run_id")
    raw = data.get("replicates")
    if not isinstance(raw, list) or not raw:
        raise ValueError("replicates must be a non-empty list")
    reps: list[Replicate] = []
    current_owner: dict[str, tuple[str, int]] = {}
    seen_keys: set[tuple[str, int]] = set()
    for i, r in enumerate(raw):
        where = f"replicates[{i}]"
        if not isinstance(r, Mapping):
            raise ValueError(f"{where}: must be a mapping")
        group, num = r.get("group"), r.get("replicate")
        if not isinstance(group, str) or not _GROUP_RE.fullmatch(group):
            raise ValueError(f"{where}: group must match {_GROUP_RE.pattern}, got {group!r}")
        if not isinstance(num, int) or isinstance(num, bool) or num < 1:
            raise ValueError(f"{where}: replicate must be an integer >= 1")
        factor = r.get("brightness_factor")
        if not isinstance(factor, (int, float)) or isinstance(factor, bool) or not 0 < factor <= 2:
            raise ValueError(f"{where}: brightness_factor must be a number in (0, 2]")
        factor = float(factor)
        if group == CONTROL_GROUP and factor != 1.0:
            raise ValueError(f"{where}: the control group must have brightness_factor 1.0")
        if group != CONTROL_GROUP and factor == 1.0:
            raise ValueError(f"{where}: an injected group cannot have brightness_factor 1.0")
        named = _GROUP_FACTOR_RE.fullmatch(group)
        if named and not math.isclose(float(named.group(1)), factor):
            raise ValueError(f"{where}: group {group} does not match brightness_factor {factor}")
        ref = r.get("reference_run_id", default_ref)
        _check_run_id(ref, f"{where}: reference_run_id")
        ids = r.get("current_run_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{where}: current_run_ids must be a non-empty list of run ids")
        for x in ids:
            _check_run_id(x, f"{where}: current_run_ids entry")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{where}: duplicate run id in current_run_ids")
        if ref in ids:
            raise ValueError(f"{where}: the reference run cannot be a current run")
        if (group, num) in seen_keys:
            raise ValueError(f"{where}: duplicate (group, replicate) = ({group}, {num})")
        seen_keys.add((group, num))
        for x in ids:
            if x in current_owner:
                raise ValueError(f"{where}: run {x} already used by replicate {current_owner[x]}")
            current_owner[x] = (group, num)
        reps.append(Replicate(group, num, factor, tuple(ids), ref))
    injected_runs = {x for r in reps if r.group != CONTROL_GROUP for x in r.current_run_ids}
    bad_refs = sorted({r.reference_run_id for r in reps} & injected_runs)
    if bad_refs:
        raise ValueError(f"injected run(s) used as a reference: {', '.join(bad_refs)}")
    factors: dict[str, set[float]] = {}
    for rep in reps:
        factors.setdefault(rep.group, set()).add(rep.brightness_factor)
    mixed = sorted(g for g, f in factors.items() if len(f) > 1)
    if mixed:
        raise ValueError(f"group(s) with more than one brightness_factor: {', '.join(mixed)}")
    by_factor: dict[float, list[str]] = {}
    for g, f in factors.items():
        by_factor.setdefault(next(iter(f)), []).append(g)
    dup = sorted(g for gs in by_factor.values() if len(gs) > 1 for g in gs)
    if dup:
        raise ValueError(f"groups sharing a brightness_factor: {', '.join(dup)}")
    if CONTROL_GROUP not in factors:
        raise ValueError("the plan has no control group")
    return Plan(tuple(reps))


def load_plan(path: str | Path) -> tuple[Plan, str]:
    """Plan from a YAML/JSON file and the file's sha256."""
    import yaml

    raw = Path(path).read_bytes()
    return parse_plan(yaml.safe_load(raw)), hashlib.sha256(raw).hexdigest()


# --------------------------------------------------------------------------- drives


@dataclass(frozen=True)
class DriveInfo:
    drive_map: dict[str, str]  # KITTI tracking training sequence -> raw drive
    protected_sequences: frozenset[str]  # sequences on drives of the object-val promotion gate
    provenance: dict[str, str]  # sha256 of the overlap report and devkit files


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracking_drives_from_devkit(overlap_json: str | Path, devkit_dir: str | Path) -> DriveInfo:
    """Sequence -> drive via the verified derivation in ``drives.py``, plus protected sequences.

    ``overlap_json`` is the LOCAL (gitignored) report written by ``scripts/kitti_drive_overlap.py``
    (``matches``, ``val_sequences``); ``devkit_dir`` holds ``mapping/train_mapping.txt`` and
    ``mapping/train_rand.txt``. Valid only for KITTI tracking TRAINING sequences: tracking
    ``testing`` reuses the ids 0000..0028 for other drives.
    """
    from datasets.adapters.kitti.drives import derive_tracking_drives, load_object_raw_frames

    overlap_json = Path(overlap_json).expanduser()
    mapping = Path(devkit_dir).expanduser() / "mapping"
    report = json.loads(overlap_json.read_text())
    matches = [tuple(m) for m in report["matches"]]
    raw = load_object_raw_frames(mapping / "train_mapping.txt", mapping / "train_rand.txt")
    drive_map = derive_tracking_drives(matches, raw)
    val_drives = {drive_map[s] for s in report["val_sequences"]}
    if not val_drives:
        raise ValueError("overlap report has no val_sequences; refusing an empty protected set")
    protected = frozenset(s for s, d in drive_map.items() if d in val_drives)
    return DriveInfo(
        drive_map=drive_map,
        protected_sequences=protected,
        provenance={
            "overlap_json_sha256": _sha(overlap_json),
            "devkit_mapping_sha256": _sha(mapping / "train_mapping.txt"),
            "devkit_rand_sha256": _sha(mapping / "train_rand.txt"),
        },
    )


# --------------------------------------------------------------------------- windows


def effective_seed(seed: int, replicate: int) -> int:
    """Per-replicate seed: replicate k of every group shares it (same positions across levels)."""
    return int(hashlib.sha256(f"{seed}:{replicate}".encode()).hexdigest()[:8], 16)


@dataclass
class Windows:
    reference: object  # pandas DataFrame
    current: object
    sampling: str
    n_requested: int
    n_reference_available: int
    n_current_available: int
    rows_per_run: dict[str, int]
    dropped: dict[str, int]  # not_ok / bad_request_id / missing_value rows of the plan's runs
    reference_sequences: list[str]
    current_sequences: list[str]
    reference_drives: list[str] | None
    current_drives: list[str] | None
    overlap_frames: int
    overlap_sequences: list[str]
    overlap_drives: list[str] | None  # None when no drive map was given
    protected_used: list[str]  # protected sequences found in either window
    sampled_current_sequences: list[str]  # sequences inside the sampled current block
    reference_request_ids_sha256: str
    current_request_ids_sha256: str


def _ids_sha(df) -> str:
    return hashlib.sha256("\n".join(sorted(df["request_id"])).encode()).hexdigest()


def build_windows(
    df,
    reference_run_id: str,
    current_run_ids: Sequence[str],
    *,
    n: int,
    seed: int,
    sampling: str = "contiguous",
    columns: Sequence[ColumnDrift] = DEFAULT_LOG_COLUMNS,
    drive_info: DriveInfo | None = None,
) -> Windows:
    """Fixed windows for one replicate (see the module docstring for the geometry).

    Raises ``ValueError`` for missing columns, a planned run without usable rows, runs of one
    replicate sharing a frame, or ``n`` larger than a window.
    """
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"sampling must be one of {SAMPLING_MODES}, got {sampling!r}")
    monitored = [c.column for c in columns]
    missing = [c for c in (*REQUIRED_COLUMNS, *monitored) if c not in df.columns]
    if missing:
        raise ValueError(f"Silver rows lack column(s) {missing} (no rows for these dates?)")
    planned = {reference_run_id, *current_run_ids}
    rows = df.assign(_run=df["request_id"].map(lambda r: run_of(r) if isinstance(r, str) else None))
    rows = rows[rows["_run"].isin(planned)]
    dropped = {"not_ok": 0, "bad_request_id": 0, "missing_value": 0}
    if "status" in rows.columns:
        dropped["not_ok"] = int((rows["status"] != "ok").sum())
        rows = rows[rows["status"] == "ok"]
    rows = rows.assign(_key=rows["request_id"].map(_safe_key))
    dropped["bad_request_id"] = int(rows["_key"].isna().sum())
    rows = rows[rows["_key"].notna()]
    before = len(rows)
    rows = rows.dropna(subset=monitored)
    dropped["missing_value"] = before - len(rows)
    rows = rows.sort_values(["timestamp", "request_id"], kind="stable")

    ref = rows[rows["_run"] == reference_run_id].drop_duplicates("_key", keep="first")
    cur = rows[rows["_run"].isin(set(current_run_ids))].drop_duplicates(["_run", "_key"])
    rows_per_run = {rid: int((cur["_run"] == rid).sum()) for rid in current_run_ids}
    rows_per_run[reference_run_id] = len(ref)
    empty = sorted(rid for rid, k in rows_per_run.items() if k == 0)
    if empty:
        raise ValueError(f"planned run(s) without usable rows: {', '.join(empty)}")
    shared = cur["_key"].duplicated(keep=False)
    if shared.any():
        raise ValueError(
            f"runs of one replicate share {int(shared.sum())} frame row(s); "
            "a replicate's current runs must replay different frames"
        )

    ref_keys, cur_keys = set(ref["_key"]), set(cur["_key"])
    ref_seqs, cur_seqs = {k[0] for k in ref_keys}, {k[0] for k in cur_keys}
    ref_drives = cur_drives = overlap_drives = None
    protected_used: list[str] = []
    if drive_info is not None:
        unknown = sorted((ref_seqs | cur_seqs) - set(drive_info.drive_map))
        if unknown:
            raise DisjointnessError(f"no raw drive known for sequence(s): {', '.join(unknown)}")
        ref_drives = sorted({drive_info.drive_map[s] for s in ref_seqs})
        cur_drives = sorted({drive_info.drive_map[s] for s in cur_seqs})
        overlap_drives = sorted(set(ref_drives) & set(cur_drives))
        protected_used = sorted((ref_seqs | cur_seqs) & drive_info.protected_sequences)

    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if n > len(cur) or (sampling == "random" and n > len(ref)):
        raise ValueError(f"n={n} exceeds the windows (reference {len(ref)}, current {len(cur)})")
    if sampling == "contiguous":
        import numpy as np

        start = int(np.random.default_rng(seed).integers(0, len(cur) - n + 1))
        ref_s, cur_s = ref, cur.iloc[start : start + n]
    else:
        ref_s = ref.sample(n=n, random_state=seed) if n < len(ref) else ref
        cur_s = cur.sample(n=n, random_state=seed + 1) if n < len(cur) else cur
    ref_s, cur_s = (w.drop(columns=["_key", "_run"]) for w in (ref_s, cur_s))
    return Windows(
        reference=ref_s,
        current=cur_s,
        sampling=sampling,
        n_requested=n,
        n_reference_available=len(ref),
        n_current_available=len(cur),
        rows_per_run=rows_per_run,
        dropped=dropped,
        reference_sequences=sorted(ref_seqs),
        current_sequences=sorted(cur_seqs),
        reference_drives=ref_drives,
        current_drives=cur_drives,
        overlap_frames=len(ref_keys & cur_keys),
        overlap_sequences=sorted(ref_seqs & cur_seqs),
        overlap_drives=overlap_drives,
        protected_used=protected_used,
        sampled_current_sequences=sorted({r.split("/")[1] for r in cur_s["request_id"]}),
        reference_request_ids_sha256=_ids_sha(ref_s),
        current_request_ids_sha256=_ids_sha(cur_s),
    )


def assert_disjoint(w: Windows) -> None:
    """Raise ``DisjointnessError`` unless frames, sequences and drives are disjoint and no
    protected sequence is used."""
    if w.overlap_drives is None:
        raise DisjointnessError("a raw-drive map is required to check drive disjointness")
    problems = []
    if w.overlap_frames:
        problems.append(f"{w.overlap_frames} frame(s)")
    if w.overlap_sequences:
        problems.append(f"sequence(s) {', '.join(w.overlap_sequences)}")
    if w.overlap_drives:
        problems.append(f"drive(s) {', '.join(w.overlap_drives)}")
    if problems:
        raise DisjointnessError("reference and current share " + "; ".join(problems))
    if w.protected_used:
        raise DisjointnessError(
            "protected sequence(s) (drives of the object-val gate): " + ", ".join(w.protected_used)
        )


# --------------------------------------------------------------------------- evaluation


@dataclass
class ReplicateResult:
    group: str
    replicate: int
    brightness_factor: float
    current_run_ids: list[str]
    reference_run_id: str
    state: str  # unknown | no_drift | drift
    n_reference: int
    n_current: int
    seed: int = 0  # effective (per-replicate) seed
    scores: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    methods: dict[str, str] = field(default_factory=dict)
    drifted: dict[str, bool] = field(default_factory=dict)
    size_mismatch: bool = False
    brightness_mean_ratio: float | None = None  # mean(current) / mean(reference)
    windows: Windows | None = None

    @property
    def drifted_any(self) -> bool:
        return any(self.drifted.values())


def evaluate_replicate(
    df,
    rep: Replicate,
    *,
    n: int,
    seed: int = 42,
    sampling: str = "contiguous",
    min_rows: int = MIN_ROWS,
    columns: Sequence[ColumnDrift] = DEFAULT_LOG_COLUMNS,
    drive_info: DriveInfo | None = None,
    require_disjoint: bool = True,
) -> ReplicateResult:
    """One replicate: fixed windows, disjointness check, then ``compute_drift``."""
    eff = effective_seed(seed, rep.replicate)
    w = build_windows(
        df, rep.reference_run_id, rep.current_run_ids, n=n, seed=eff, sampling=sampling,
        columns=columns, drive_info=drive_info,
    )
    if require_disjoint:
        assert_disjoint(w)
    ratio = None
    if PERTURBED_COLUMN in w.current.columns and len(w.reference) and len(w.current):
        ref_mean = float(w.reference[PERTURBED_COLUMN].mean())
        ratio = float(w.current[PERTURBED_COLUMN].mean()) / ref_mean if ref_mean else None
    base = {
        "group": rep.group,
        "replicate": rep.replicate,
        "brightness_factor": rep.brightness_factor,
        "current_run_ids": list(rep.current_run_ids),
        "reference_run_id": rep.reference_run_id,
        "n_reference": len(w.reference),
        "n_current": len(w.current),
        "seed": eff,
        "brightness_mean_ratio": ratio,
        "windows": w,
    }
    if len(w.reference) < min_rows or len(w.current) < min_rows:
        return ReplicateResult(state="unknown", **base)
    report = compute_drift(w.reference, w.current, columns, min_rows=min_rows)
    return ReplicateResult(
        state="drift" if any(c.drifted for c in report.columns) else "no_drift",
        scores={c.column: c.score for c in report.columns},
        thresholds={c.column: c.threshold for c in report.columns},
        methods={c.column: c.method for c in report.columns},
        drifted={c.column: c.drifted for c in report.columns},
        size_mismatch=report.size_mismatch,
        **base,
    )


def check_study(results: Sequence[ReplicateResult]) -> None:
    """Study-level guards (raise ``ValueError``): no unknown replicate; within each group the
    replicates use pairwise disjoint current drives (else they are pseudo-replicates)."""
    unknown = [f"{r.group}#{r.replicate}" for r in results if r.state == "unknown"]
    if unknown:
        raise ValueError(f"replicate(s) below min_rows: {', '.join(unknown)}")
    groups: dict[str, list[ReplicateResult]] = {}
    for r in results:
        groups.setdefault(r.group, []).append(r)
    for g, rs in groups.items():
        for i, a in enumerate(rs):
            for b in rs[i + 1 :]:
                wa, wb = a.windows, b.windows
                if wa is None or wb is None or wa.current_drives is None:
                    continue
                common = sorted(set(wa.current_drives) & set(wb.current_drives or []))
                if common:
                    raise ValueError(
                        f"group {g}: replicates {a.replicate} and {b.replicate} share current "
                        f"drive(s) {', '.join(common)} (pseudo-replicates)"
                    )


def replicate_params(res: ReplicateResult, *, study_seed: int) -> dict:
    """MLflow params of one replicate run. Raises ``ValueError`` if a value exceeds MLflow's
    500-character limit (exact provenance must not be truncated silently)."""
    w = res.windows
    p: dict = {
        "reference_run_id": res.reference_run_id,
        "current_run_ids": ",".join(res.current_run_ids),
        "group": res.group,
        "replicate": res.replicate,
        "brightness_factor": res.brightness_factor,
        "seed": study_seed,
        "effective_seed": res.seed,
        "n_ref": res.n_reference,
        "n_cur": res.n_current,
        "comparison_mode": "unpaired",
        "size_mismatch": res.size_mismatch,
    }
    if w is not None:
        p.update({
            "sampling": w.sampling,
            "n_requested": w.n_requested,
            "n_ref_available": w.n_reference_available,
            "n_cur_available": w.n_current_available,
            "rows_per_run": json.dumps(w.rows_per_run, sort_keys=True),
            "dropped_rows": json.dumps(w.dropped, sort_keys=True),
            "reference_sequences": ",".join(w.reference_sequences),
            "current_sequences": ",".join(w.current_sequences),
            "reference_drives": ",".join(w.reference_drives or []) or "unchecked",
            "current_drives": ",".join(w.current_drives or []) or "unchecked",
            "overlap_frames": w.overlap_frames,
            "overlap_sequences": ",".join(w.overlap_sequences) or "none",
            "overlap_drives": "unchecked"
            if w.overlap_drives is None
            else (",".join(w.overlap_drives) or "none"),
            "reference_request_ids_sha256": w.reference_request_ids_sha256,
            "current_request_ids_sha256": w.current_request_ids_sha256,
        })
    for col, thr in res.thresholds.items():
        p[f"threshold.{col}"] = thr
        p[f"method.{col}"] = res.methods[col]
    long = sorted(k for k, v in p.items() if len(str(v)) > MAX_PARAM_CHARS)
    if long:
        raise ValueError(f"param(s) over {MAX_PARAM_CHARS} chars: {', '.join(long)}")
    return p


def replicate_metrics(res: ReplicateResult) -> dict[str, float]:
    m = {f"score.{c}": float(s) for c, s in res.scores.items()}
    m.update({f"drifted.{c}": float(d) for c, d in res.drifted.items()})
    if res.state != "unknown":
        m["drifted_any"] = float(res.drifted_any)
    if res.brightness_mean_ratio is not None:
        m["brightness_mean_ratio"] = res.brightness_mean_ratio
    return m


# --------------------------------------------------------------------------- summary


def _matched(groups: Mapping[str, list[ReplicateResult]]) -> list[str]:
    """Injected groups whose (reference, current) sequence sets differ from the control's for
    some replicate number."""
    def layout(rs):
        if any(r.windows is None for r in rs):
            return None  # unknown layout never counts as matched
        return {
            r.replicate: (
                r.reference_run_id,
                tuple(r.windows.reference_sequences),
                tuple(r.windows.current_sequences),
                tuple(r.windows.sampled_current_sequences),
            )
            for r in rs
        }

    control = layout(groups[CONTROL_GROUP])
    return sorted(
        g for g, rs in groups.items()
        if g != CONTROL_GROUP and (control is None or layout(rs) != control)
    )


def summarize(
    results: Sequence[ReplicateResult],
    *,
    margin: float = DEFAULT_MARGIN,
    min_replicates: int = DEFAULT_MIN_REPLICATES,
) -> dict:
    """Per-group statistics and, per column, ``control_max``, ``candidate_threshold`` (control max
    x margin) and ``proposed_threshold`` (set ONLY when ``status == "ok"``).

    Detection is evaluated on ``PERTURBED_COLUMN`` only (the groups inject brightness); other
    columns report the control statistics with status ``not_applicable``. ``drifted_rate`` uses
    Evidently's default thresholds, not the candidate.
    """
    if not math.isfinite(margin) or margin < 1.0:
        raise ValueError(f"margin must be a finite number >= 1.0, got {margin}")
    groups: dict[str, list[ReplicateResult]] = {}
    for r in results:
        groups.setdefault(r.group, []).append(r)
    out: dict = {
        "margin": margin, "min_replicates": min_replicates, "groups": {}, "proposal": {},
        "warnings": [],
        "note": (
            "provisional: control max over few drive-disjoint folds and one reference rotation; "
            "valid only for this n and these sequences; re-run when more drives exist"
        ),
    }
    for g, rs in sorted(groups.items()):
        scored = [r for r in rs if r.state != "unknown"]
        cols = sorted({c for r in scored for c in r.scores})
        ratios = [r.brightness_mean_ratio for r in rs if r.brightness_mean_ratio is not None]
        out["groups"][g] = {
            "brightness_factor": rs[0].brightness_factor,
            "replicates": len(rs),
            "unknown": len(rs) - len(scored),
            "default_threshold_drifted_rate": {
                c: sum(r.drifted[c] for r in scored) / len(scored) for c in cols if scored
            },
            "score_median": {c: statistics.median(r.scores[c] for r in scored) for c in cols},
            "score_max": {c: max(r.scores[c] for r in scored) for c in cols},
            "brightness_mean_ratio_median": statistics.median(ratios) if ratios else None,
        }
    control_all = groups.get(CONTROL_GROUP, [])
    _ratio_checks(groups, out)
    for col, rate in out["groups"].get(CONTROL_GROUP, {}).get(
        "default_threshold_drifted_rate", {}
    ).items():
        if col != PERTURBED_COLUMN and rate > 0:
            out["warnings"].append(
                f"control already drifts on {col} at Evidently's default threshold (rate {rate:.2f});"
                " the live alert fires on any column, so a brightness threshold alone will not stop"
                " false alarms"
            )
    if not control_all or any(r.state == "unknown" for r in control_all):
        out["proposal"] = {"status": "control missing or not fully scored; no threshold proposed"}
        return out
    short = sorted(g for g, rs in groups.items() if len(rs) < min_replicates)
    unmatched = _matched(groups)
    injected = {g: rs for g, rs in groups.items() if g != CONTROL_GROUP}
    for col in sorted(control_all[0].scores):
        method = control_all[0].methods[col]
        control_max = max(r.scores[col] for r in control_all)
        prop = {
            "method": method,
            "control_max": control_max,
            "control_min": min(r.scores[col] for r in control_all),
            "n_control": len(control_all),
            "candidate_threshold": control_max * margin,
            "proposed_threshold": None,
            "smallest_detected_group": None,
        }
        out["proposal"][col] = prop
        if method in P_VALUE_METHODS:
            prop.update(candidate_threshold=None, status="p-value method: not proposed")
            continue
        if col != PERTURBED_COLUMN:
            prop["status"] = f"not_applicable (groups perturb {PERTURBED_COLUMN} only)"
            continue
        if control_max <= 0:
            prop["status"] = "degenerate: control max score is 0"
            continue
        thr = control_max * margin
        strength = {g: abs(1.0 - rs[0].brightness_factor) for g, rs in injected.items()}
        detected = {
            g for g, rs in injected.items()
            if all(r.state != "unknown" and r.scores[col] > thr for r in rs)
        }
        weakest = min(detected, key=lambda g: (strength[g], g)) if detected else None
        non_monotonic = weakest is not None and any(
            g not in detected and strength[g] > strength[weakest] for g in injected
        )
        prop["smallest_detected_group"] = weakest
        prop["non_monotonic"] = non_monotonic
        if short:
            prop["status"] = f"insufficient_replicates (< {min_replicates}): {', '.join(short)}"
        elif unmatched:
            prop["status"] = "unmatched: groups not on the control's sequences: " + ", ".join(
                unmatched
            )
        elif not detected:
            prop["status"] = "no injected group separable from the control"
        elif non_monotonic:
            prop["status"] = "non_monotonic: a stronger level is missed while a weaker one is caught"
        else:
            prop["status"] = "ok"
            prop["proposed_threshold"] = thr
    return out


RATIO_TOLERANCE = 0.1


def _ratio_checks(groups: Mapping[str, list[ReplicateResult]], out: dict) -> None:
    """Observed injection per replicate k: ratio(injected k) / ratio(control k), where ratio is
    mean(current)/mean(reference) brightness on the same sequences. A group whose median observed
    factor is off the declared one by more than ``RATIO_TOLERANCE`` is flagged (warning only:
    clipping at 255 also bends the ratio)."""
    control = {r.replicate: r.brightness_mean_ratio for r in groups.get(CONTROL_GROUP, [])}
    for g, rs in groups.items():
        if g == CONTROL_GROUP:
            continue
        observed = [
            r.brightness_mean_ratio / control[r.replicate]
            for r in rs
            if r.brightness_mean_ratio is not None and control.get(r.replicate)
        ]
        if not observed:
            continue
        median = statistics.median(observed)
        out["groups"][g]["observed_factor_median"] = median
        if abs(median - rs[0].brightness_factor) > RATIO_TOLERANCE:
            out["warnings"].append(
                f"group {g}: observed brightness factor {median:.3f} vs declared "
                f"{rs[0].brightness_factor} (mislabelled run or clipping?)"
            )
