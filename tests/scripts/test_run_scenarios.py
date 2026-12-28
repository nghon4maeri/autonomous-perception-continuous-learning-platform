"""scripts/run_scenarios.py on a local MLflow store, with a detector that sees nothing."""

import json

import mlflow
import pytest

from scripts import gate_candidate, run_scenarios
from src.platform.simulation import judge as rules
from tests.platform.test_simulation import blind, record


@pytest.fixture
def model(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    for name in (run_scenarios.EXPERIMENT, "apcl/track-a/t"):
        mlflow.create_experiment(name, artifact_location=(tmp_path / "art" / name.replace("/", "_")).as_uri())
    monkeypatch.setattr(run_scenarios, "detector", lambda weights, imgsz: blind)
    (tmp_path / "best.pt").write_bytes(b"weights")
    with mlflow.start_run(experiment_id=mlflow.get_experiment_by_name("apcl/track-a/t").experiment_id) as run:
        mlflow.log_params({"model": "yolo11n", "seed": 42, "train_imgsz": 640})
        mlflow.log_artifact(str(tmp_path / "best.pt"))
    return run.info.run_id


def test_the_gate_finds_the_result(model, tmp_path, capsys):
    root = tmp_path / "carla"
    for name in rules.SCENARIOS:
        if name != "clear_highway":
            record(root, name, 5.0)
    assert run_scenarios.main(["--run", model, "--carla-root", str(root)]) == 1
    assert f"no recording {rules.RECORDING} of clear_highway" in capsys.readouterr().err
    record(root, "clear_highway")
    assert run_scenarios.main(["--run", model, "--carla-root", str(root)]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    assert [x["passed"] for x in lines] == [name == "clear_highway" for name in rules.SCENARIOS]
    assert gate_candidate.CARLA_EXPERIMENT == run_scenarios.EXPERIMENT
    run_id, passed, _ = gate_candidate.scenarios_of(model)
    assert run_id == lines[0]["judged_by"] and not passed
    run = mlflow.get_run(run_id)
    metadata = root / f"sensor_failure/{rules.RECORDING}/metadata.json"
    metadata.write_text(json.dumps(json.loads(metadata.read_text()) | {"outages": []}))
    assert run_scenarios.main(["--run", model, "--carla-root", str(root)]) == 1
    assert "other sensor outages" in capsys.readouterr().err
    assert run.data.tags["source"] == "carla" and run.data.metrics["scenarios_failed"] == len(rules.SCENARIOS) - 1


def test_runs_with_a_real_lidar_do_not_count_for_the_gate(model, tmp_path, capsys, monkeypatch):
    root = tmp_path / "carla"
    for name in rules.SCENARIOS:
        record(root, name, None if name == "clear_highway" else 5.0)
    monkeypatch.setattr(run_scenarios, "detector_3d", lambda run_id, rig: lambda points: [])
    # a perfect camera must not help the LiDAR when that is judged alone
    for arguments, camera in ((["--lidar-run", model], "true boxes"), (["--lidar-run", model, "--run", model], "model")):
        assert run_scenarios.main([*arguments, "--carla-root", str(root)]) == 0
        line = json.loads(next(x for x in capsys.readouterr().out.splitlines() if x.startswith("{")))
        params = mlflow.get_run(line["judged_by"]).data.params
        checked = camera == "model"
        assert (params["camera_check"], params["lidar_min_confidence"]) == ((str(checked), "0.1" if checked else "0.45"))
        assert params["rules"] == rules.CHAIN_RULES and params["camera"] == camera and params["lidar_run"] == model
    assert gate_candidate.scenarios_of(model) is None
    with pytest.raises(SystemExit):
        run_scenarios.main(["--carla-root", str(root)])
