"""scripts/select_hard_cases.py with synthetic logs and drives (no S3, no real data)."""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from datasets.adapters.kitti.drives import DriveLeakageError
from scripts import select_hard_cases as sel
from scripts import smoke_train_detection as smoke
from src.platform.training import flywheel
from tests.platform.test_flywheel import GUARD


def _rows(run, brightness, seq="0000", n=10):
    return [
        {"request_id": f"{run}-f1/{seq}/{i:06d}/cam2", "sequence_id": seq, "frame_id": f"{i:06d}", "status": "ok",
         "brightness": brightness, "blur_score": 600.0, "vlm_hazard": None, "vlm_ood": None}
        for i in range(n)
    ]


checked = []


@pytest.fixture
def env(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(sel.EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())
    smoke.make_fixture(tmp_path / "kitti", n_train=6, n_val=3)
    monkeypatch.setattr(flywheel.GuardData, "load", lambda *a: GUARD)
    monkeypatch.setattr(flywheel, "check_replayed_frames", lambda logs, root: checked.append((logs, root)))
    checked.clear()
    (tmp_path / "matches.json").write_text('{"matches": []}')
    return tmp_path


def _select(env, logs, *extra, reference=None):
    args = sel.parse_args([
        "--dt", "2026-12-24", "--reference-run", "ref", "--current-run", "cur", "--matches", str(env / "matches.json"), "--tracking-root", "/tracking",
        "--label-source", "dataset_gt", *extra,
    ])
    logs = pd.DataFrame(logs)
    return sel.select(args, logs, logs if reference is None else pd.DataFrame(reference), env / "kitti")


def _last_run():
    return mlflow.search_runs(experiment_names=[sel.EXPERIMENT], output_format="list")[0]


def test_logged_manifest_is_the_one_that_was_hashed(env):
    run_id, sha = _select(env, _rows("ref", 100.0) + _rows("cur", 50.0), "--allow-dataset-gt")
    run = mlflow.get_run(run_id)
    path = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=flywheel.MANIFEST_ARTIFACT))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha == run.data.params["manifest_sha256"]
    # frame 5 has the pixels of an image of the training set (see GUARD), so only frame 0 is new
    assert [f["ref"] for f in flywheel.load_manifest(path, sha)["frames"]] == ["tracking/training/0000/000000"]
    assert mlflow.artifacts.load_text(f"{run.info.artifact_uri}/{flywheel.MATCHES_ARTIFACT}") == '{"matches": []}'
    ((logs, root),) = checked  # the searched window, not the reference
    assert set(logs["brightness"]) == {50.0} and str(root) == "/tracking"
    m = run.data.metrics
    assert (m["frames_over_threshold"], m["frames_selected"], m["frames_already_in_train"]) == (10, 2, 1)
    assert run.data.tags["label_source"] == "dataset_gt"
    for name in ("split_hash", "seed", "hardware", "dataset_id", "profile", "model_config_hash"):
        assert run.data.params[name]


def test_rejected_selection_leaves_a_failed_run_with_the_reason(env):
    with pytest.raises(DriveLeakageError):
        _select(env, _rows("ref", 100.0) + _rows("cur", 50.0, seq="0001"), "--allow-dataset-gt")
    run = _last_run()
    assert run.info.status == "FAILED" and "val drives" in run.data.tags["rejected"]
    assert "manifest_sha256" not in run.data.params


def test_ground_truth_needs_the_explicit_option(env):
    with pytest.raises(ValueError, match="allow_dataset_gt"):
        _select(env, _rows("ref", 100.0) + _rows("cur", 50.0))


def test_normal_traffic_gives_no_manifest(env):
    with pytest.raises(flywheel.NothingNew, match="hard episode"):
        _select(env, _rows("ref", 100.0) + _rows("cur", 100.0), "--allow-dataset-gt")
    assert "hard episode" in _last_run().data.tags["rejected"]  # the message at the end of the pipeline reads it


def test_unknown_run_is_an_error(env):
    with pytest.raises(flywheel.NothingNew, match="no logs"):  # a quiet day
        _select(env, _rows("ref", 100.0))
    with pytest.raises(ValueError, match="no reference") as e:  # wrong settings, on every day
        _select(env, _rows("cur", 50.0))
    assert not isinstance(e.value, flywheel.NothingNew)


def test_the_stream_is_compared_with_a_reference_of_another_day(env):
    stream = [r | {"request_id": f"stream-{uuid.uuid4().hex}"} for r in _rows("x", 50.0)]
    argv = ("--allow-dataset-gt", "--current-run", "stream-", "--reference-dt", "2026-12-20", "--pipeline", "p1")
    _select(env, stream, *argv, reference=_rows("ref", 100.0))
    run = _last_run()
    assert run.data.metrics["frames_selected"] == 2 and run.data.metrics["reference_brightness"] == 100.0
    assert (run.data.params["dt"], run.data.params["reference_dt"]) == ("2026-12-24", "2026-12-20")
    assert run.data.tags["pipeline"] == "p1"


def test_a_stream_may_carry_drives_that_the_training_must_not_see(env):
    rows = _rows("ref", 100.0) + _rows("cur", 50.0) + _rows("cur", 50.0, seq="0001") + _rows("cur", 50.0, seq="somewhere")
    rows += [r | {"frame_id": "../x"} for r in _rows("cur", 50.0, n=1)]
    run_id, sha = _select(env, rows, "--allow-dataset-gt", "--skip-other-drives")  # 0001 is a val drive
    run = mlflow.get_run(run_id)
    assert run.data.metrics["rows_of_other_drives"] == 21 and run.data.metrics["frames_scored"] == 10
    assert set(checked[-1][0]["sequence_id"]) == {"0000"}
    with pytest.raises(flywheel.NothingNew, match="training drive"):
        _select(env, _rows("ref", 100.0) + _rows("cur", 50.0, seq="0001"), "--allow-dataset-gt", "--skip-other-drives")


def test_relative_days_are_days_in_utc():
    today = datetime.now(UTC).date()
    assert sel.day_of("yesterday") in {(today - timedelta(days=d)).isoformat() for d in (0, 1)}  # midnight may pass meanwhile
    assert sel.day_of("2026-12-24") == "2026-12-24"
    with pytest.raises(ValueError):
        sel.day_of("tomorrow")


def test_signals_of_the_day_reach_the_selection(env, monkeypatch):
    """Pictures with normal light are selected because the LiDAR sees what the camera does not."""
    from src.platform.monitoring.log_monitor_service import LocalObjectStore
    from src.platform.training import sensor_signals

    logs = pd.DataFrame([r | {"timestamp": 1000.0 * k + i} for k, run in enumerate(("ref", "cur")) for i, r in enumerate(_rows(run, 100.0))])
    store = LocalObjectStore(env / "silver")
    monkeypatch.setattr(sel, "S3ObjectStore", lambda *a: store)
    monkeypatch.setattr(sel, "get_client", lambda *a: None)
    monkeypatch.setattr(sel, "read_logs", lambda *a: logs)
    args = sel.parse_args([
        "--dt", "2026-12-24", "--reference-run", "ref", "--current-run", "cur", "--matches", str(env / "matches.json"), "--tracking-root", "/t",
        "--kitti-root", str(env / "kitti"), "--label-source", "dataset_gt", "--allow-dataset-gt",
    ])
    with pytest.raises(ValueError):  # a day that nobody collected: nothing is hard about these pictures
        sel.run(args)
    assert _last_run().data.metrics["frames_with_camera_lidar"] == 0
    current = logs[logs["request_id"].str.startswith("cur")]
    sensor_signals.store_signals(store, "2026-12-24", pd.DataFrame({
        "sequence_id": current["sequence_id"], "frame_id": current["frame_id"], "received": current["timestamp"] + 0.1,
        "confidences": [[0.9]] * 10, "broken": pd.array([None] * 10, "Int64"), "unseen": pd.array([3] * 10, "Int64")}))
    sel.run(args)
    metrics = _last_run().data.metrics
    assert metrics["frames_with_camera_lidar"] == 10 and metrics["frames_with_fragmentation"] == 0 and metrics["frames_in_manifest"] == 1


def _tagged(rows, time):
    uris = [f"s3://apcl-raw/a/{r['sequence_id']}_{r['frame_id']}.png" for r in rows]
    logs = [r | {"object_uri": u, "timestamp": float(i)} for i, (r, u) in enumerate(zip(rows, uris, strict=True))]
    return logs, pd.DataFrame({"object_uri": uris, "weather": "unknown", "timeofday": time, "scene": "highway"})


def _by_tags(env, rows, time, *extra, tagged=True):
    config = env / "rare.yaml"
    config.write_text("{rare: {timeofday: [night]}, min_consecutive: 3, frames: 4, random_share: 0.5}")
    args = sel.parse_args(["--dt", "2026-12-24", "--current-run", "cur", "--matches", str(env / "matches.json"), "--tracking-root", "/t", "--label-source", "auto",
                           "--scene-tags", "--config", str(config), *extra])
    logs, tags = _tagged(rows, time)
    tags = tags if tagged else tags.assign(object_uri="s3://apcl-raw/other.png")
    return sel.select(args, pd.DataFrame(logs), pd.DataFrame(logs), env / "kitti", tags if time else None)


def test_rare_scenes_and_a_random_group_wait_for_a_reviewer(env):
    run_id, sha = _by_tags(env, _rows("cur", 100.0), "night")
    run = mlflow.get_run(run_id)
    m = run.data.metrics
    assert (m["frames_with_tags"], m["frames_selected"]) == (10, 4) and m["frames_random"] + m["frames_rare"] == 4 - m["frames_already_in_train"]
    assert run.data.tags["by"] == "scene_tags" and run.data.tags["label_source"] == "auto" and "reference_run" not in run.data.params
    path = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=flywheel.MANIFEST_ARTIFACT))
    frames = flywheel.load_manifest(path, sha)["frames"]
    reasons = [k for f in frames for k in f["signals"]]
    assert (reasons.count("random"), reasons.count("scene_night")) == (m["frames_random"], m["frames_rare"]) and m["frames_random"] and m["frames_rare"] and checked


def test_scene_tags_keep_the_rules_against_leakage(env):
    with pytest.raises(DriveLeakageError):
        _by_tags(env, _rows("cur", 100.0, seq="0001"), "night")  # a val drive
    with pytest.raises(flywheel.NothingNew, match="rare scene"):
        _by_tags(env, _rows("cur", 100.0), "unknown")
    with pytest.raises(ValueError, match="tag_drive"):
        _by_tags(env, _rows("cur", 100.0), None)
    with pytest.raises(ValueError, match="tag_drive") as e:  # other drives of the day have tags
        _by_tags(env, _rows("cur", 100.0), "night", tagged=False)
    assert not isinstance(e.value, flywheel.NothingNew)


@pytest.mark.parametrize("wrong", [["--scene-tags", "--label-source", "dataset_gt"], ["--scene-tags", "--label-source", "auto", "--reference-run", "r"],
                                   ["--label-source", "auto"]])
def test_settings_that_do_not_fit_together(wrong, capsys):
    with pytest.raises(SystemExit):
        sel.parse_args(["--dt", "2026-12-24", "--current-run", "cur", "--matches", "m", *wrong])
    assert "error" in capsys.readouterr().err
