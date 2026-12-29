"""Host side of the retraining pipeline. kubectl is replaced."""

import contextlib
import json
import subprocess

import pytest

import scripts.retraining_step as rs
import scripts.run_retraining as rr

ARGS = ["--image", "apcl/train:abc", "--dt", "2026-12-24", "--reference-run", "a", "--current-run", "b",
        "--teacher-run", "t1", "--baseline-runs", "r1", "r2"]


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(rr.time, "sleep", lambda s: None)
    monkeypatch.setattr(rr, "vram_mib", lambda: 100)
    monkeypatch.setattr(rr, "available_mib", lambda: 5000)
    monkeypatch.setattr(rr, "ignore_signals", lambda: None)


def _flow(phase, name="retrain-1"):
    return {"metadata": {"name": "wf", "annotations": {rr.RUN_NAME: name}}, "status": {"phase": phase}}


def _raise(error):
    raise error


def test_watch_returns_the_end_of_the_workflow(quiet, monkeypatch, tmp_path):
    flows = iter([_flow("Running"), _flow("Pending"), _flow("Succeeded")])
    monkeypatch.setattr(rr, "workflow", lambda name: next(flows))
    verdict, samples = rr.watch("r", 1024, 1e9, tmp_path)
    assert verdict == "Succeeded" and len(samples) == 3 * rr.PHASE_EVERY
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == len(samples)


def test_watch_stops_for_low_memory_without_asking_the_cluster(quiet, monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "available_mib", lambda: 900)
    monkeypatch.setattr(rr, "workflow", lambda name: pytest.fail("asked the cluster"))
    assert rr.watch("r", 1024, 1e9, tmp_path)[0] == "stopped: only 900 MiB available"


def test_watch_stops_when_the_time_is_up(quiet, monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "workflow", lambda name: _flow("Running"))
    assert rr.watch("r", 1024, -1, tmp_path)[0].startswith("stopped: not finished")


@pytest.mark.parametrize("look", [
    lambda name: _raise(subprocess.TimeoutExpired("kubectl", 5)), lambda name: None,
])
def test_watch_stops_when_the_cluster_is_silent_or_the_workflow_is_gone(quiet, monkeypatch, tmp_path, look):
    """nvidia-smi still answers, which must not count as an answer of the cluster."""
    monkeypatch.setattr(rr, "workflow", look)
    verdict, samples = rr.watch("r", 1024, 1e9, tmp_path)
    assert "calls failed in a row" in verdict and len(samples) == rr.MAX_FAILED_CALLS * rr.PHASE_EVERY


def test_watch_survives_short_outages_and_a_silent_gpu(quiet, monkeypatch, tmp_path):
    down = [subprocess.TimeoutExpired("kubectl", 5)] * (rr.MAX_FAILED_CALLS - 1)
    answers = iter([*down, _flow("Running"), *down, _flow("Failed")])

    def look(name):
        answer = next(answers)
        return answer if isinstance(answer, dict) else _raise(answer)

    monkeypatch.setattr(rr, "workflow", look)
    monkeypatch.setattr(rr, "vram_mib", lambda: _raise(subprocess.TimeoutExpired("nvidia-smi", 5)))
    assert rr.watch("r", 1024, 1e9, tmp_path)[0] == "Failed"


@pytest.fixture
def cluster(quiet, monkeypatch):
    """Two workflows; the one of retrain-1 ends when it is told to. ``refuse``: calls that time out first."""
    state, log = {"phase": "Running", "refuse": 0}, []

    def kubectl(*args, **kw):
        if state["refuse"]:
            state["refuse"] -= 1
            raise subprocess.TimeoutExpired("kubectl", 5)
        if "get" in args:
            mine = [_flow(state["phase"])] if state["phase"] else []
            return json.dumps({"items": [_flow("Running", "another run"), {"metadata": {"name": "by hand"}}, *mine]})
        assert args[2:5] == ("patch", "workflow", "wf") and json.loads(args[-1]) == {"spec": {"shutdown": "Terminate"}}
        state["phase"] = "Failed"
        log.append("terminate")
        return ""

    monkeypatch.setattr(rr, "kubectl", kubectl)
    monkeypatch.setattr(rr, "delete_trainjob", lambda name: log.append(name) or True)
    return state, log


@pytest.mark.parametrize("refuse", [0, 3])
def test_stop_ends_the_pipeline_and_deletes_its_jobs_twice(cluster, refuse):
    cluster[0]["refuse"] = refuse  # a busy API server: the request to terminate is sent again
    assert rr.stop("retrain-1", ["s42", "s43"]) is True
    # Jobs first, they use the memory; and again, because a step may have started one in the meantime.
    assert cluster[1] == ["s42", "s43", "terminate", "s42", "s43"]


@pytest.mark.parametrize("phase", ["Succeeded", None])
def test_stop_without_a_running_pipeline(cluster, phase):
    cluster[0]["phase"] = phase  # None: the submission failed, there is no workflow
    assert rr.stop("retrain-1", ["s42"]) is True
    assert cluster[1] == ["s42", "s42"]


def test_stop_reports_what_it_could_not_clean_up(cluster, capsys, monkeypatch):
    cluster[0]["refuse"] = 1000
    assert rr.stop("retrain-1", []) is False
    assert "may still run" in capsys.readouterr().err
    cluster[0]["refuse"] = 0
    monkeypatch.setattr(rr, "delete_trainjob", lambda name: False)
    assert rr.stop("retrain-1", ["s42"]) is False


@pytest.fixture
def host(monkeypatch, tmp_path, quiet):
    """main() with everything outside replaced; records what is stopped and what is written to the cluster."""
    stopped, applied = [], []
    monkeypatch.setenv("APCL_MLFLOW_TRAINER_PASSWORD", "mlflow-pw")
    monkeypatch.setenv("APCL_S3_TRAINER_SECRET_KEY", "s3-key")
    (tmp_path / "slack").write_text("slack-url\n")
    monkeypatch.setenv("APCL_SLACK_WEBHOOK_URL_FILE", str(tmp_path / "slack"))
    monkeypatch.setattr(rr, "REPO_ROOT", tmp_path)
    for name, value in {
        "exit_on_signals": lambda: None, "node": lambda cmd: "ok", "gpu_pods": lambda pods: [], "oom_kills": lambda: 0,
        "kubectl": lambda *a, **k: "{}", "dataset_mount": lambda *a: contextlib.nullcontext(),
        "apply_secret": lambda ns, name, data: applied.append((ns, name, sorted(data))),
        "apply_object": lambda obj: applied.append((obj["metadata"]["namespace"], obj["metadata"]["name"], None)),
        "stop": lambda name, jobs: stopped.append((name, jobs)) or True, "submit": lambda args, name: "id",
        "watch": lambda *a: ("Succeeded", []), "pod_log": lambda job: "epochs",
        "step_logs": lambda name: 'result: {"step": "gate", "decision": "rejected"}',
    }.items():
        monkeypatch.setattr(rr, name, value)
    matches = tmp_path / "matches.json"
    matches.write_text("{}")
    return [*ARGS, "--matches", str(matches)], stopped, applied


def test_a_rejected_candidate_is_a_successful_run(host, tmp_path, capsys):
    argv, stopped, applied = host
    assert rr.main(argv) == 0
    out = capsys.readouterr().out
    assert '"decision": "rejected"' in out and not any(s in out for s in ("mlflow-pw", "s3-key", "slack-url"))
    ((name, jobs),) = stopped
    assert jobs == [f"{name}-s42", f"{name}-s43"]
    assert (tmp_path / "runs/retraining" / name / f"{name}-s43.log").read_text() == "epochs"
    assert ("kubeflow", "s3-trainer", ["secret_key"]) in applied and ("kubeflow", "slack-webhook", ["url"]) in applied
    assert not [a for a in applied if a[0] == "apcl-training" and a[1] != "mlflow-trainer"]


@pytest.mark.parametrize("name", ["APCL_MLFLOW_TRAINER_PASSWORD", "APCL_S3_TRAINER_SECRET_KEY", "APCL_SLACK_WEBHOOK_URL_FILE"])
def test_nothing_starts_without_a_password(host, monkeypatch, capsys, name):
    argv, _, applied = host
    monkeypatch.setenv(name, "")
    assert rr.main(argv) == 2 and not applied
    assert name in capsys.readouterr().err


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_an_interrupted_submission_is_cleaned_up(host, monkeypatch, error):
    argv, stopped, _ = host
    monkeypatch.setattr(rr, "submit", lambda args, name: _raise(error()))
    with pytest.raises(error):
        rr.main(argv)
    assert len(stopped) == 1


@pytest.mark.parametrize("name, value", [
    ("watch", lambda *a: ("Failed", [])), ("stop", lambda *a: False), ("oom_kills", iter([0, 1]).__next__),
    ("step_logs", lambda name: ""),
])
def test_any_doubt_is_a_failure(host, monkeypatch, name, value):
    monkeypatch.setattr(rr, name, value)
    assert rr.main(host[0]) == 1


@pytest.mark.parametrize("script, error", [
    ("echo 'Forwarding from 127.0.0.1:41234 -> 8888'; exec sleep 60", None),
    ("exit 1", "ended"), ("exec sleep 60", "no answer"),
])
def test_port_forward_is_bounded_and_always_closed(monkeypatch, script, error):
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(rr.subprocess, "Popen",
                        lambda cmd, **kw: started.append(real(["sh", "-c", script], **kw)) or started[0])
    monkeypatch.setattr(rr, "PORT_FORWARD_S", 1)
    expected = contextlib.nullcontext() if error is None else pytest.raises(RuntimeError, match=error)
    with expected, rr.kfp_api() as host:
        assert host == "http://127.0.0.1:41234" and started[0].poll() is None
    assert started[0].poll() is not None


def test_results_are_read_from_the_mixed_logs():
    log = f"driver line\n{rs.RESULT}" + '{"step": "gate", "decision": "rejected"}\nresult: not json\n'
    assert rr.RESULT == rs.RESULT
    assert rr.results(log) == [{"step": "gate", "decision": "rejected"}]


def test_every_seed_needs_its_baseline():
    assert rr.parse_args(ARGS).seeds == [42, 43]
    for extra in (["--seeds", "42"], ["--seeds", "42", "42"]):
        with pytest.raises(SystemExit):
            rr.parse_args([*ARGS, *extra])


def test_labels_come_from_a_teacher_or_from_the_dataset_never_both_or_neither():
    without = [a for a in ARGS if a not in ("--teacher-run", "t1")]
    assert rr.parse_args(ARGS).teacher_run == "t1"
    assert rr.parse_args([*without, "--allow-dataset-gt"]).teacher_run is None
    for argv in (without, [*ARGS, "--allow-dataset-gt"], [*without, "--teacher-run", ""]):
        with pytest.raises(SystemExit):
            rr.parse_args(argv)


def test_names_match_the_pipeline_definition():
    """run_retraining.py creates the objects before the KFP SDK is loaded, so it spells the names out."""
    text = (rr.REPO_ROOT / "src/platform/training/kubeflow_pipeline.py").read_text()
    for name in ("kitti-drive-overlap", "matches.json", "mlflow-trainer", "s3-trainer", "slack-webhook"):
        assert f'"{name}"' in text
