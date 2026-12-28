"""scripts/select_hard_cases.py with synthetic logs and drives (no S3, no real data)."""

import hashlib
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


def _select(env, logs, *extra):
    args = sel.parse_args([
        "--dt", "2026-12-24", "--reference-run", "ref", "--current-run", "cur", "--matches", str(env / "matches.json"), "--tracking-root", "/tracking",
        "--label-source", "dataset_gt", *extra,
    ])
    return sel.select(args, pd.DataFrame(logs), env / "kitti")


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
    with pytest.raises(ValueError, match="no flywheel frames"):
        _select(env, _rows("ref", 100.0) + _rows("cur", 100.0), "--allow-dataset-gt")


def test_unknown_run_is_an_error(env):
    with pytest.raises(ValueError, match="no logs"):
        _select(env, _rows("ref", 100.0))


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
