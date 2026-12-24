"""C8 drift-sensitivity study: plan validation, fixed windows, disjointness,
study guards, threshold proposal and the CLI. Synthetic rows only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently")

from src.platform.monitoring import drift_sensitivity as ds  # noqa: E402
from src.platform.monitoring.drift import MIN_ROWS  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "drift_sensitivity.py"
# 0003 shares drv_a with 0000; 0009 is protected (a drive of the object-val gate)
DRIVE_MAP = {f"{i:04d}": f"drv_{c}" for i, c in enumerate("abcadefghp")}
DRIVES = ds.DriveInfo(DRIVE_MAP, frozenset({"0009"}), {"overlap_json_sha256": "x" * 64})
PER = MIN_ROWS // 2 + 50  # rows per sequence; two sequences make one >= MIN_ROWS window


def _rows(run, seqs, per_seq, *, brightness=120.0, seed=0, t0=0.0, frame0=0):
    rng = np.random.default_rng(seed)
    out, t = [], t0
    for seq in seqs:
        for f in range(frame0, frame0 + per_seq):
            out.append({
                "request_id": f"{run}/{seq}/{f:06d}/cam2",
                "timestamp": t,
                "status": "ok",
                "brightness": rng.normal(brightness, 10.0),
                "blur_score": rng.normal(300.0, 30.0),
            })
            t += 1.0
    return out


def _df(*parts):
    return pd.DataFrame([r for p in parts for r in p])


def _rep(group, num, factor, cur, ref="REF"):
    return {"group": group, "replicate": num, "brightness_factor": factor,
            "current_run_ids": cur, "reference_run_id": ref}


def _plan(replicates=None, **over):
    data = {"reference_run_id": "REF", "replicates": replicates or [
        _rep("control", 1, 1.0, ["C1"]), _rep("brightness-0.5", 1, 0.5, ["B1"])]}
    data.update(over)
    return data


# --------------------------------------------------------------------------- plan


def test_parse_plan_accepts_valid_plan_and_per_replicate_reference():
    plan = ds.parse_plan(_plan([_rep("control", 1, 1.0, ["C1"]),
                                _rep("control", 2, 1.0, ["C2"], ref="REF2")]))
    assert [r.reference_run_id for r in plan.replicates] == ["REF", "REF2"]
    assert plan.reference_run_ids == ["REF", "REF2"]


@pytest.mark.parametrize(
    "replicates, match",
    [
        ([_rep("control", 1, 0.9, ["C1"])], "control group must"),
        ([_rep("control", 1, 1.0, ["REF"])], "reference run"),
        ([_rep("control", 1, 1.0, ["C1"]), _rep("control", 2, 1.0, ["C1"])], "already used"),
        ([_rep("control", 1, 1.0, ["C1"]), _rep("control", 1, 1.0, ["C2"])], "duplicate \\(group"),
        ([_rep("control", 1, 1.0, ["C1"]), _rep("b", 1, 0.5, ["X1"]), _rep("b", 2, 0.7, ["X2"])],
         "more than one brightness_factor"),
        ([_rep("control", 0, 1.0, ["C1"])], "replicate must be"),
        ([_rep("brightness-0.5", 1, 0.5, ["B1"])], "no control group"),
        ([_rep("control", 1, 1.0, ["C1"]), _rep("b", 1, 1.0, ["B1"])], "injected group cannot"),
        ([_rep("control", 1, 1.0, ["C1"]), _rep("brightness-0.85", 1, 0.5, ["B1"])],
         "does not match brightness_factor"),
    ],
)
def test_parse_plan_rejects(replicates, match):
    with pytest.raises(ValueError, match=match):
        ds.parse_plan(_plan(replicates))


def test_injected_run_cannot_be_a_reference():
    with pytest.raises(ValueError, match="injected run\\(s\\) used as a reference: B1"):
        ds.parse_plan(_plan([_rep("control", 1, 1.0, ["C1"]), _rep("brightness-0.5", 1, 0.5, ["B1"]),
                             _rep("control", 2, 1.0, ["C2"], ref="B1")]))
    # an uninjected control run may serve as the reference of another fold
    ds.parse_plan(_plan([_rep("control", 1, 1.0, ["C1"]), _rep("control", 2, 1.0, ["C2"], ref="C1")]))


def test_groups_cannot_share_a_factor():
    with pytest.raises(ValueError, match="sharing a brightness_factor"):
        ds.parse_plan(_plan([_rep("control", 1, 1.0, ["C1"]), _rep("a", 1, 0.5, ["A1"]),
                             _rep("b", 1, 0.5, ["B1"])]))


@pytest.mark.parametrize("data", [[1, 2], "hello", None])
def test_parse_plan_rejects_non_mapping(data):
    with pytest.raises(ValueError, match="mapping"):
        ds.parse_plan(data)


def test_load_plan_returns_file_sha(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text("reference_run_id: REF\nreplicates:\n  - {group: control, replicate: 1, "
                 "brightness_factor: 1.0, current_run_ids: [C1]}\n")
    plan, sha = ds.load_plan(p)
    assert plan.replicates[0].current_run_ids == ("C1",) and len(sha) == 64


# --------------------------------------------------------------------------- windows


def test_current_rows_match_run_ids_exactly_not_by_prefix():
    df = _df(_rows("REF", ["0000"], 50), _rows("CUR", ["0001"], 30), _rows("CURX", ["0002"], 40))
    w = ds.build_windows(df, "REF", ["CUR"], n=30, seed=0)
    assert set(w.current["request_id"].str.split("/").str[0]) == {"CUR"}
    assert w.current_sequences == ["0001"] and w.n_current_available == 30


def test_runs_of_one_replicate_must_not_share_frames():
    df = _df(_rows("REF", ["0000"], 50), _rows("C1", ["0001"], 20), _rows("C2", ["0001"], 20))
    with pytest.raises(ValueError, match="share 40 frame"):
        ds.build_windows(df, "REF", ["C1", "C2"], n=20, seed=0)


def test_repeated_rows_of_one_run_count_once():
    dup = _rows("C1", ["0001"], 20)
    w = ds.build_windows(_df(_rows("REF", ["0000"], 50), dup, dup), "REF", ["C1"], n=20, seed=0)
    assert w.n_current_available == 20


def test_planned_run_without_rows_is_an_error():
    df = _df(_rows("REF", ["0000"], 50), _rows("C1", ["0001"], 20))
    with pytest.raises(ValueError, match="without usable rows: C9"):
        ds.build_windows(df, "REF", ["C1", "C9"], n=10, seed=0)
    with pytest.raises(ValueError, match="without usable rows: NOREF"):
        ds.build_windows(df, "NOREF", ["C1"], n=10, seed=0)


def test_missing_columns_raise_value_error_not_key_error():
    empty = pd.DataFrame(columns=["request_id", "timestamp", "status"])
    with pytest.raises(ValueError, match="lack column"):
        ds.build_windows(empty, "REF", ["C1"], n=10, seed=0)


def test_dropped_rows_are_counted():
    rows = _rows("C1", ["0001"], 10)
    rows[0]["status"] = "error"
    rows[1]["brightness"] = None
    rows[2]["request_id"] = "C1/bad"
    w = ds.build_windows(_df(_rows("REF", ["0000"], 20), rows), "REF", ["C1"], n=7, seed=0)
    assert w.n_current_available == 7
    assert w.dropped == {"not_ok": 1, "bad_request_id": 1, "missing_value": 1}


def test_contiguous_sampling_takes_one_block_and_keeps_full_reference():
    df = _df(_rows("REF", ["0000"], 80), _rows("C1", ["0001", "0002"], 50))
    w = ds.build_windows(df, "REF", ["C1"], n=30, seed=5)
    ts = w.current["timestamp"].to_numpy()
    assert len(ts) == 30 and np.all(np.diff(ts) == 1.0)  # consecutive replay rows
    assert len(w.reference) == 80 and w.sampling == "contiguous"
    again = ds.build_windows(df, "REF", ["C1"], n=30, seed=5)
    assert again.current_request_ids_sha256 == w.current_request_ids_sha256


def test_random_sampling_equal_n_and_seeded_on_both_windows():
    df = _df(_rows("REF", ["0000"], 80), _rows("C1", ["0001"], 60))
    a = ds.build_windows(df, "REF", ["C1"], n=50, seed=7, sampling="random")
    b = ds.build_windows(df, "REF", ["C1"], n=50, seed=7, sampling="random")
    c = ds.build_windows(df, "REF", ["C1"], n=50, seed=8, sampling="random")
    assert len(a.reference) == len(a.current) == 50
    assert (a.reference_request_ids_sha256, a.current_request_ids_sha256) == (
        b.reference_request_ids_sha256, b.current_request_ids_sha256)
    assert a.current_request_ids_sha256 != c.current_request_ids_sha256
    with pytest.raises(ValueError, match="exceeds"):
        ds.build_windows(df, "REF", ["C1"], n=61, seed=0)


def test_effective_seed_is_per_replicate_not_per_group():
    assert ds.effective_seed(42, 1) == ds.effective_seed(42, 1)
    assert ds.effective_seed(42, 1) != ds.effective_seed(42, 2)


# --------------------------------------------------------------------------- disjointness


def test_disjoint_windows_pass_and_record_drives():
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0001", "0002"], 10))
    w = ds.build_windows(df, "REF", ["C1"], n=20, seed=0, drive_info=DRIVES)
    ds.assert_disjoint(w)
    assert (w.overlap_frames, w.overlap_sequences, w.overlap_drives) == (0, [], [])
    assert w.reference_drives == ["drv_a"] and w.current_drives == ["drv_b", "drv_c"]


def test_shared_frame_and_sequence_rejected():
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0000"], 10, frame0=5))
    w = ds.build_windows(df, "REF", ["C1"], n=10, seed=0, drive_info=DRIVES)
    with pytest.raises(ds.DisjointnessError, match="10 frame.*sequence\\(s\\) 0000.*drv_a"):
        ds.assert_disjoint(w)


def test_shared_drive_of_different_sequences_rejected():
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0003"], 20))  # both on drv_a
    w = ds.build_windows(df, "REF", ["C1"], n=20, seed=0, drive_info=DRIVES)
    assert w.overlap_frames == 0 and w.overlap_sequences == []
    with pytest.raises(ds.DisjointnessError, match="drive\\(s\\) drv_a"):
        ds.assert_disjoint(w)


def test_overlap_is_measured_before_sampling():
    # the shared frames sit outside every possible 10-row block of the 30-row current window
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0001"], 25), _rows("C1", ["0000"], 5,
             t0=1000.0, frame0=0))
    w = ds.build_windows(df, "REF", ["C1"], n=10, seed=0, drive_info=DRIVES)
    assert w.overlap_frames == 5
    with pytest.raises(ds.DisjointnessError):
        ds.assert_disjoint(w)


def test_protected_sequence_rejected():
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0009"], 20))
    w = ds.build_windows(df, "REF", ["C1"], n=20, seed=0, drive_info=DRIVES)
    with pytest.raises(ds.DisjointnessError, match="protected.*0009"):
        ds.assert_disjoint(w)


def test_disjointness_needs_a_drive_map_and_known_sequences():
    df = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0001"], 20))
    with pytest.raises(ds.DisjointnessError, match="drive map"):
        ds.assert_disjoint(ds.build_windows(df, "REF", ["C1"], n=20, seed=0))
    df2 = _df(_rows("REF", ["0000"], 20), _rows("C1", ["0099"], 20))
    with pytest.raises(ds.DisjointnessError, match="no raw drive.*0099"):
        ds.build_windows(df2, "REF", ["C1"], n=20, seed=0, drive_info=DRIVES)


def test_disjointness_error_is_not_a_value_error():
    assert not issubclass(ds.DisjointnessError, ValueError)


# --------------------------------------------------------------------------- evaluation


def _study_df(factor_brightness=60.0, weak=None):
    parts = [_rows("REF", ["0000", "0001"], PER, seed=1),
             _rows("C1", ["0002", "0004"], PER, seed=2),
             _rows("B1", ["0002", "0004"], PER, brightness=factor_brightness, seed=2)]
    if weak is not None:
        parts.append(_rows("W1", ["0002", "0004"], PER, brightness=weak, seed=2))
    return _df(*parts)


def _replicate(group, factor, cur, num=1, ref="REF"):
    return ds.Replicate(group, num, factor, (cur,), ref)


def test_control_does_not_drift_and_strong_shift_does():
    df = _study_df()
    ctl = ds.evaluate_replicate(df, _replicate("control", 1.0, "C1"), n=MIN_ROWS, drive_info=DRIVES)
    b05 = ds.evaluate_replicate(df, _replicate("brightness-0.5", 0.5, "B1"), n=MIN_ROWS,
                                drive_info=DRIVES)
    assert ctl.state == "no_drift" and b05.state == "drift" and b05.drifted["brightness"]
    assert ctl.n_current == MIN_ROWS and ctl.n_reference == 2 * PER  # full reference
    assert ctl.seed == b05.seed  # replicate 1 of both groups: same block positions
    assert b05.brightness_mean_ratio == pytest.approx(0.5, abs=0.03)
    params = ds.replicate_params(b05, study_seed=42)
    assert params["overlap_drives"] == "none" and params["current_drives"] == "drv_c,drv_d"
    assert params["threshold.brightness"] == b05.thresholds["brightness"]
    assert set(ds.replicate_metrics(b05)) >= {"score.brightness", "drifted_any",
                                              "brightness_mean_ratio"}


def test_weak_shift_085_scores_between_control_and_strong_shift():
    df = _study_df(weak=120.0 * 0.85)
    kw = {"n": MIN_ROWS, "drive_info": DRIVES}
    ctl = ds.evaluate_replicate(df, _replicate("control", 1.0, "C1"), **kw)
    weak = ds.evaluate_replicate(df, _replicate("brightness-0.85", 0.85, "W1"), **kw)
    strong = ds.evaluate_replicate(df, _replicate("brightness-0.5", 0.5, "B1"), **kw)
    assert ctl.scores["brightness"] < weak.scores["brightness"] < strong.scores["brightness"]


def test_small_reference_is_unknown_and_study_check_rejects_it():
    df = _df(_rows("REF", ["0000"], 300), _rows("C1", ["0001", "0002"], PER))
    res = ds.evaluate_replicate(df, _replicate("control", 1.0, "C1"), n=MIN_ROWS, drive_info=DRIVES)
    assert res.state == "unknown" and res.scores == {}
    with pytest.raises(ValueError, match="below min_rows: control#1"):
        ds.check_study([res])


def test_params_over_500_chars_are_rejected():
    res = ds.ReplicateResult("control", 1, 1.0, ["R" * 64] * 9, "REF", "no_drift", 1000, 1000)
    with pytest.raises(ValueError, match="current_run_ids"):
        ds.replicate_params(res, study_seed=1)


# --------------------------------------------------------------------------- study + summary


def _windows(ref_seqs, cur_seqs, cur_drives):
    return ds.Windows(
        reference=pd.DataFrame(), current=pd.DataFrame(), sampling="contiguous", n_requested=1000,
        n_reference_available=1000, n_current_available=1000, rows_per_run={}, dropped={},
        reference_sequences=list(ref_seqs), current_sequences=list(cur_seqs),
        reference_drives=[], current_drives=list(cur_drives), overlap_frames=0,
        overlap_sequences=[], overlap_drives=[], protected_used=[],
        sampled_current_sequences=list(cur_seqs),
        reference_request_ids_sha256="", current_request_ids_sha256="",
    )


FOLDS = {1: (["0000"], ["0001"], ["drv_b"]), 2: (["0001"], ["0002"], ["drv_c"]),
         3: (["0002"], ["0004"], ["drv_d"])}


def _res(group, factor, score, i=1, state=None, fold=None):
    unknown = state == "unknown"
    return ds.ReplicateResult(
        group=group, replicate=i, brightness_factor=factor, current_run_ids=[f"{group}{i}"],
        reference_run_id="REF", state=state or ("drift" if score > 0.1 else "no_drift"),
        n_reference=1000, n_current=1000,
        scores={} if unknown else {"brightness": score, "blur_score": 0.01},
        thresholds={} if unknown else {"brightness": 0.1, "blur_score": 0.1},
        methods={} if unknown else {"brightness": "wasserstein", "blur_score": "wasserstein"},
        drifted={} if unknown else {"brightness": score > 0.1, "blur_score": False},
        windows=_windows(*FOLDS[fold or i]),
    )


def _study(scores):
    return [_res(g, f, s, i) for g, f, ss in scores for i, s in enumerate(ss, 1)]


def test_check_study_rejects_pseudo_replicates():
    a, b = _res("control", 1.0, 0.02, 1), _res("control", 1.0, 0.03, 2, fold=1)
    with pytest.raises(ValueError, match="share current drive.*drv_b"):
        ds.check_study([a, b])
    ds.check_study([a, _res("control", 1.0, 0.03, 2)])


def test_summarize_proposes_control_max_times_margin():
    s = ds.summarize(_study([
        ("control", 1.0, [0.02, 0.04, 0.03]),
        ("brightness-0.85", 0.85, [0.07, 0.05, 0.08]),  # 0.05 < 0.06: not detected
        ("brightness-0.7", 0.7, [0.30, 0.25, 0.28]),
        ("brightness-0.5", 0.5, [0.90, 0.80, 0.85]),
    ]))
    prop = s["proposal"]["brightness"]
    assert prop["control_max"] == pytest.approx(0.04) and prop["n_control"] == 3
    assert prop["proposed_threshold"] == pytest.approx(0.06) and prop["status"] == "ok"
    assert prop["smallest_detected_group"] == "brightness-0.7" and not prop["non_monotonic"]
    assert s["proposal"]["blur_score"]["status"].startswith("not_applicable")
    assert s["proposal"]["blur_score"]["proposed_threshold"] is None
    assert s["groups"]["control"]["default_threshold_drifted_rate"]["brightness"] == 0


@pytest.mark.parametrize(
    "scores, status",
    [
        ([("control", 1.0, [0.5, 0.5, 0.5]), ("brightness-0.5", 0.5, [0.6, 0.6, 0.6])],
         "no injected group separable"),
        ([("control", 1.0, [0.02, 0.02]), ("brightness-0.5", 0.5, [0.9, 0.9])],
         "insufficient_replicates"),
        ([("control", 1.0, [0.02, 0.02, 0.02]), ("brightness-0.85", 0.85, [0.5, 0.5, 0.5]),
          ("brightness-0.5", 0.5, [0.01, 0.01, 0.01])], "non_monotonic"),
        ([("control", 1.0, [0.0, 0.0, 0.0]), ("brightness-0.5", 0.5, [0.9, 0.9, 0.9])],
         "degenerate"),
    ],
)
def test_summarize_refuses_to_force_a_threshold(scores, status):
    prop = ds.summarize(_study(scores))["proposal"]["brightness"]
    assert prop["status"].startswith(status) and prop["proposed_threshold"] is None


def test_summarize_requires_injected_groups_on_the_control_sequences():
    results = _study([("control", 1.0, [0.02, 0.02, 0.02]), ("brightness-0.5", 0.5, [0.9, 0.9])])
    results.append(_res("brightness-0.5", 0.5, 0.9, 3, fold=1))  # replicate 3 on fold 1
    prop = ds.summarize(results)["proposal"]["brightness"]
    assert prop["status"].startswith("unmatched") and prop["proposed_threshold"] is None


def test_summarize_with_unknown_control_proposes_nothing():
    results = _study([("control", 1.0, [0.02, 0.02])]) + [_res("control", 1.0, 0, 3, "unknown")]
    assert "not fully scored" in ds.summarize(results)["proposal"]["status"]


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), 0.5])
def test_summarize_rejects_bad_margin(margin):
    with pytest.raises(ValueError, match="margin"):
        ds.summarize(_study([("control", 1.0, [0.02])]), margin=margin)


def test_tracking_drives_from_devkit_maps_and_protects(tmp_path, monkeypatch):
    import datasets.adapters.kitti.drives as drives

    report = tmp_path / "overlap.json"
    report.write_text(json.dumps({"matches": [["0000", "000001", "000000"]],
                                  "val_sequences": ["0001"]}))
    mapping = tmp_path / "devkit" / "mapping"
    mapping.mkdir(parents=True)
    (mapping / "train_mapping.txt").write_text("m")
    (mapping / "train_rand.txt").write_text("r")
    monkeypatch.setattr(drives, "load_object_raw_frames", lambda *a, **k: {})
    monkeypatch.setattr(drives, "derive_tracking_drives",
                        lambda m, r: {"0000": "d1", "0001": "d2", "0002": "d2"})
    info = ds.tracking_drives_from_devkit(report, tmp_path / "devkit")
    assert info.drive_map["0000"] == "d1"
    assert info.protected_sequences == frozenset({"0001", "0002"})  # 0002 shares val drive d2
    assert set(info.provenance) == {"overlap_json_sha256", "devkit_mapping_sha256",
                                    "devkit_rand_sha256"}


# --------------------------------------------------------------------------- CLI


def _cli_module(tag):
    spec = importlib.util.spec_from_file_location(f"drift_sensitivity_{tag}", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_plan(tmp_path, data=None):
    import yaml

    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump(data or _plan()))
    return p


def _patch(monkeypatch, mod, df, tmp_path):
    monkeypatch.setattr(mod, "_load_rows", lambda store, dts: df)
    monkeypatch.setattr(mod, "tracking_drives_from_devkit", lambda *a: DRIVES)
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)  # restored after the test (no env leak)
    return uri


SMOKE = "apcl/track-c/smoke-drift-sensitivity"  # --min-replicates 1 is refused for the real one


def _argv(tmp_path, *extra, plan=None):
    return ["--plan", str(plan or _write_plan(tmp_path)), "--dt", "2026-12-24",
            "--store", "local:x", "--min-replicates", "1", "--experiment", SMOKE, *extra]


def test_cli_logs_one_run_per_replicate_plus_summary(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("ok")
    uri = _patch(monkeypatch, mod, _study_df(), tmp_path)
    assert mod.main(_argv(tmp_path)) == 0
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name(SMOKE).experiment_id
    runs = client.search_runs([exp])
    assert len(runs) == 3
    summary = [r for r in runs if r.data.tags.get("summary") == "true"]
    reps = [r for r in runs if r.data.tags.get("summary") != "true"]
    assert len(summary) == 1 and {r.data.params["group"] for r in reps} == {"control", "brightness-0.5"}
    assert len({r.data.tags["study_id"] for r in runs}) == 1
    assert all(r.data.tags["disjoint_checked"] == "true" for r in runs)
    assert all(r.data.params["overlap_drives"] == "none" for r in reps)
    assert summary[0].data.params["proposal_status.brightness"] == "ok"
    assert "proposed_threshold.brightness" in summary[0].data.metrics
    arts = {a.path for a in client.list_artifacts(summary[0].info.run_id)}
    assert {"summary.json", "plan"} <= arts
    # same plan + same arguments: refused unless --force
    capsys.readouterr()
    assert mod.main(_argv(tmp_path)) == 2
    assert "already exists" in capsys.readouterr().err
    assert len(client.search_runs([exp])) == 3
    # same plan, other seed: a different study
    assert mod.main(_argv(tmp_path, "--seed", "7")) == 0
    assert mod.main(_argv(tmp_path, "--force")) == 0
    assert len(client.search_runs([exp])) == 9


def test_cli_does_not_log_threshold_when_status_is_not_ok(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("noprop")
    uri = _patch(monkeypatch, mod, _study_df(factor_brightness=120.0), tmp_path)  # no real shift
    assert mod.main(_argv(tmp_path)) == 0
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name(SMOKE).experiment_id
    summary = [r for r in client.search_runs([exp]) if r.data.tags.get("summary") == "true"][0]
    assert summary.data.params["proposal_status.brightness"] != "ok"
    assert "proposed_threshold.brightness" not in summary.data.metrics


def test_cli_overlap_in_a_later_replicate_aborts_before_logging(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("overlap")
    df = _df(_rows("REF", ["0000", "0001"], PER), _rows("C1", ["0002", "0004"], PER),
             _rows("B1", ["0003", "0004"], PER, brightness=60.0, t0=1e5))  # 0003 shares drv_a
    uri = _patch(monkeypatch, mod, df, tmp_path)
    assert mod.main(_argv(tmp_path)) == 2  # control #1 is clean; brightness-0.5 #1 overlaps
    assert "drv_a" in capsys.readouterr().err
    assert mlflow.MlflowClient(uri).get_experiment_by_name(SMOKE) is None


def test_cli_empty_store_and_bad_plan_exit_2(tmp_path, monkeypatch, capsys):
    mod = _cli_module("empty")
    _patch(monkeypatch, mod, pd.DataFrame(columns=["request_id", "timestamp", "status"]), tmp_path)
    assert mod.main(_argv(tmp_path)) == 2
    assert "no Silver rows" in capsys.readouterr().err
    bad = tmp_path / "bad.yaml"
    bad.write_text("[1, 2]")
    assert mod.main(_argv(tmp_path, plan=bad)) == 2
    assert "mapping" in capsys.readouterr().err


def test_cli_logging_failure_tags_incomplete_and_exits_3(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("fail")
    uri = _patch(monkeypatch, mod, _study_df(), tmp_path)
    real = mlflow.log_artifact

    def boom(*a, **k):
        raise OSError("artifact store down")

    monkeypatch.setattr(mlflow, "log_artifact", boom)
    assert mod.main(_argv(tmp_path)) == 3
    monkeypatch.setattr(mlflow, "log_artifact", real)
    assert "incomplete=true" in capsys.readouterr().err
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name(SMOKE).experiment_id
    runs = client.search_runs([exp])
    assert len(runs) == 3 and all(r.data.tags.get("incomplete") == "true" for r in runs)


@pytest.mark.parametrize("extra", [
    ["--margin", "nan"], ["--split", "test"], ["--dataset", "kitti"], ["--n", "10"],
    ["--experiment", ds.SENSITIVITY_EXPERIMENT],  # min-replicates 1 on the real experiment
    ["--experiment", ds.SENSITIVITY_EXPERIMENT, "--min-replicates", "3", "--allow-overlap"],
])
def test_cli_argument_guards(tmp_path, extra):
    with pytest.raises(SystemExit) as e:
        _cli_module("guard").main(_argv(tmp_path, *extra))
    assert e.value.code == 2


def test_cli_allow_overlap_in_smoke_experiment_logs_unchecked(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("smoke")
    uri = _patch(monkeypatch, mod, _study_df(), tmp_path)
    exp_name = SMOKE
    assert mod.main(_argv(tmp_path, "--allow-overlap", "--source", "fixture")) == 0
    client = mlflow.MlflowClient(uri)
    runs = client.search_runs([client.get_experiment_by_name(exp_name).experiment_id])
    assert runs and all(r.data.tags["disjoint_checked"] == "false" for r in runs)


def test_cli_dry_run_logs_nothing(tmp_path, monkeypatch, capsys):
    mod = _cli_module("dry")
    _patch(monkeypatch, mod, _study_df(), tmp_path)
    assert mod.main(_argv(tmp_path, "--dry-run")) == 0
    assert "nothing logged" in capsys.readouterr().out
    assert not (tmp_path / "m.db").exists()


def test_tracking_drives_fail_closed_on_empty_val_sequences(tmp_path, monkeypatch):
    import datasets.adapters.kitti.drives as drives

    report = tmp_path / "overlap.json"
    report.write_text(json.dumps({"matches": [], "val_sequences": []}))
    (tmp_path / "d" / "mapping").mkdir(parents=True)
    for f in ("train_mapping.txt", "train_rand.txt"):
        (tmp_path / "d" / "mapping" / f).write_text("x")
    monkeypatch.setattr(drives, "load_object_raw_frames", lambda *a, **k: {})
    monkeypatch.setattr(drives, "derive_tracking_drives", lambda m, r: {"0000": "d1"})
    with pytest.raises(ValueError, match="no val_sequences"):
        ds.tracking_drives_from_devkit(report, tmp_path / "d")


def test_summarize_p_value_method_is_not_proposed():
    results = _study([("control", 1.0, [0.02, 0.02, 0.02]), ("brightness-0.5", 0.5, [0.9, 0.9, 0.9])])
    for r in results:
        r.methods["brightness"] = "ks"
    prop = ds.summarize(results)["proposal"]["brightness"]
    assert prop["status"].startswith("p-value") and prop["proposed_threshold"] is None


def test_summarize_unmatched_when_reference_run_differs():
    results = _study([("control", 1.0, [0.02, 0.02, 0.02]), ("brightness-0.5", 0.5, [0.9, 0.9, 0.9])])
    results[-1].reference_run_id = "OTHER"
    assert ds.summarize(results)["proposal"]["brightness"]["status"].startswith("unmatched")


def test_summarize_warns_on_mislabelled_factor_and_blur_drift():
    results = _study([("control", 1.0, [0.02, 0.02, 0.02]), ("brightness-0.5", 0.5, [0.9, 0.9, 0.9])])
    for r in results:
        r.brightness_mean_ratio = 1.0 if r.group == "control" else 0.8  # declared 0.5
        if r.group == "control":
            r.drifted["blur_score"] = True
    s = ds.summarize(results)
    assert s["groups"]["brightness-0.5"]["observed_factor_median"] == pytest.approx(0.8)
    assert any("observed brightness factor 0.800" in w for w in s["warnings"])
    assert any("blur_score" in w for w in s["warnings"])
    assert s["note"].startswith("provisional")
    assert s["proposal"]["brightness"]["control_min"] == pytest.approx(0.02)


def test_cli_failure_in_first_run_still_tags_it_incomplete(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    mod = _cli_module("fail_first")
    uri = _patch(monkeypatch, mod, _study_df(), tmp_path)

    def boom(*a, **k):
        raise OSError("param store down")

    monkeypatch.setattr(mlflow, "log_params", boom)
    assert mod.main(_argv(tmp_path)) == 3
    client = mlflow.MlflowClient(uri)
    runs = client.search_runs([client.get_experiment_by_name(SMOKE).experiment_id])
    assert len(runs) == 1 and runs[0].data.tags.get("incomplete") == "true"
    assert runs[0].info.run_id in capsys.readouterr().err


def test_cli_dry_run_checks_param_length(tmp_path, monkeypatch, capsys):
    mod = _cli_module("dry_long")
    _patch(monkeypatch, mod, _study_df(), tmp_path)
    monkeypatch.setattr("src.platform.tracking.mlflow_helpers._hardware_string", lambda: "h" * 600)
    assert mod.main(_argv(tmp_path, "--dry-run")) == 2
    assert "over 500 chars: hardware" in capsys.readouterr().err


# --------------------------------------------------------------------------- blur studies


def _blur_rep(group, num, sigma, cur):
    return {"group": group, "replicate": num, "blur_sigma": sigma, "current_run_ids": cur}


def test_parse_blur_plan():
    plan = ds.parse_plan(_plan([_blur_rep("control", 1, 0.0, ["C1"]),
                                _blur_rep("blur-0.5", 1, 0.5, ["B1"])], perturbation="blur"))
    assert plan.perturbation == "blur"
    assert [(r.blur_sigma, r.brightness_factor) for r in plan.replicates] == [(0.0, 1.0), (0.5, 1.0)]


@pytest.mark.parametrize(
    "replicates, match",
    [
        ([_blur_rep("control", 1, 0.5, ["C1"])], "control group must have blur_sigma 0.0"),
        ([_blur_rep("control", 1, 0.0, ["C1"]), _blur_rep("b", 1, 0, ["B1"])],
         "injected group cannot"),
        ([_blur_rep("control", 1, 0.0, ["C1"]), _blur_rep("blur-0.5", 1, 1.0, ["B1"])],
         "does not match blur_sigma"),
        ([_blur_rep("control", 1, 0.0, ["C1"]), _blur_rep("b", 1, 99, ["B1"])], "in \\(0, 20\\]"),
        ([_rep("control", 1, 1.0, ["C1"])], "brightness_factor not allowed in a blur plan"),
        ([{"group": "control", "replicate": 1, "current_run_ids": ["C1"]}], "blur_sigma must be"),
    ],
)
def test_parse_blur_plan_rejects(replicates, match):
    with pytest.raises(ValueError, match=match):
        ds.parse_plan(_plan(replicates, perturbation="blur"))


def test_plan_rejects_unknown_perturbation_and_blur_level_in_a_brightness_plan():
    with pytest.raises(ValueError, match="perturbation must be one of"):
        ds.parse_plan(_plan(perturbation="noise"))
    with pytest.raises(ValueError, match="blur_sigma not allowed in a brightness plan"):
        ds.parse_plan(_plan([{**_rep("control", 1, 1.0, ["C1"]), "blur_sigma": 1.0}]))


def _blur_study(groups):
    """groups: (name, sigma, blur_score ratio to the reference, scores)."""
    out = []
    for name, sigma, ratio, scores in groups:
        for i, score in enumerate(scores, 1):
            r = _res(name, 1.0, score, i)
            r.perturbation, r.blur_sigma = "blur", sigma
            r.scores = {"brightness": 0.5, "blur_score": score}
            r.brightness_mean_ratio, r.blur_mean_ratio = 1.0, ratio
            out.append(r)
    return out


def test_blur_study_proposes_a_blur_threshold_only():
    s = ds.summarize(_blur_study([
        ("control", 0.0, 1.0, [0.3, 0.7, 0.5]),
        ("blur-0.4", 0.4, 0.8, [0.6, 0.9, 1.2]),  # not detected in every replicate
        ("blur-1.0", 1.0, 0.1, [2.0, 2.5, 3.0]),
    ]))
    prop = s["proposal"]["blur_score"]
    assert prop["status"] == "ok" and prop["proposed_threshold"] == pytest.approx(0.7 * 1.5)
    assert prop["smallest_detected_group"] == "blur-1.0"
    assert s["proposal"]["brightness"]["proposed_threshold"] is None
    assert s["perturbation"] == "blur" and s["groups"]["blur-1.0"]["blur_sigma"] == 1.0


def test_blur_study_is_non_monotonic_when_a_larger_sigma_is_missed():
    s = ds.summarize(_blur_study([
        ("control", 0.0, 1.0, [0.3, 0.7, 0.5]),
        ("blur-0.4", 0.4, 0.8, [2.0, 2.0, 2.0]),
        ("blur-1.0", 1.0, 0.1, [0.6, 2.5, 3.0]),
    ]))
    assert s["proposal"]["blur_score"]["status"].startswith("non_monotonic")
    assert s["proposal"]["blur_score"]["proposed_threshold"] is None


def test_blur_study_warns_on_mislabelled_levels():
    def warnings(weak, strong):
        s = ds.summarize(_blur_study([
            ("control", 0.0, 1.0, [0.3, 0.7, 0.5]),
            ("blur-0.4", 0.4, weak, [2.0, 2.0, 2.0]),
            ("blur-1.0", 1.0, strong, [3.0, 3.0, 3.0]),
        ]))
        found = [w for w in s["warnings"] if "observed blur_score factor" in w]
        prop = s["proposal"]["blur_score"]
        # a suspect injection blocks the proposal, it is not only a warning
        assert prop["status"].startswith("suspect_injection" if found else "ok")
        assert (prop["proposed_threshold"] is None) == bool(found)
        return found

    assert warnings(0.8, 0.1) == []
    assert "blur-0.4" in warnings(1.0, 0.1)[0]  # nothing was injected
    assert "blur-1.0" in warnings(0.1, 0.8)[0]  # levels swapped


def test_a_darkened_run_labelled_as_blur_blocks_the_proposal():
    study = _blur_study([("control", 0.0, 1.0, [0.3, 0.7, 0.5]),
                         ("blur-1.0", 1.0, 0.25, [2.0, 2.5, 3.0])])
    for r in study:
        if r.group != "control":
            r.brightness_mean_ratio = 0.5
    prop = ds.summarize(study)["proposal"]["blur_score"]
    assert prop["status"].startswith("suspect_injection") and prop["proposed_threshold"] is None


def test_one_mislabelled_replicate_blocks_a_blur_proposal():
    """The median of [1.0, 0.5, 1.0] looks fine; replicate 2 was darkened, not blurred."""
    study = _blur_study([("control", 0.0, 1.0, [0.3, 0.7, 0.5]),
                         ("blur-1.0", 1.0, 0.1, [2.0, 2.5, 3.0])])
    bad = next(r for r in study if r.group == "blur-1.0" and r.replicate == 2)
    bad.brightness_mean_ratio, bad.blur_mean_ratio = 0.5, 0.25
    s = ds.summarize(study)
    assert s["proposal"]["blur_score"]["status"].startswith("suspect_injection")
    assert any("brightness factor 0.500" in w for w in s["warnings"])


def test_too_few_replicates_take_precedence_over_a_suspect_injection():
    study = _blur_study([("control", 0.0, 1.0, [0.3, 0.7]), ("blur-1.0", 1.0, 1.0, [2.0, 2.5])])
    s = ds.summarize(study)
    assert s["proposal"]["blur_score"]["status"].startswith("insufficient_replicates")
    assert any("observed blur_score factor" in w for w in s["warnings"])  # still reported


def test_a_study_cannot_mix_perturbations():
    mixed = _blur_study([("control", 0.0, 1.0, [0.3])]) + [_res("brightness-0.5", 0.5, 2.0)]
    with pytest.raises(ValueError, match="one perturbation"):
        ds.summarize(mixed)


def test_blur_replicate_end_to_end_logs_level_and_ratio():
    df = _df(_rows("REF", ["0000", "0001"], PER), _rows("B1", ["0002", "0004"], PER, seed=3))
    df.loc[df["request_id"].str.startswith("B1/"), "blur_score"] *= 0.5
    plan = ds.parse_plan(_plan([_blur_rep("control", 1, 0.0, ["C1"]),
                                _blur_rep("blur-0.5", 1, 0.5, ["B1"])], perturbation="blur"))
    res = ds.evaluate_replicate(df, plan.replicates[1], n=MIN_ROWS, drive_info=DRIVES)
    params, metrics = ds.replicate_params(res, study_seed=42), ds.replicate_metrics(res)
    assert (params["perturbation"], params["blur_sigma"], params["brightness_factor"]) == (
        "blur", 0.5, 1.0)
    assert metrics["blur_mean_ratio"] == pytest.approx(0.5, abs=0.02) and res.drifted["blur_score"]
