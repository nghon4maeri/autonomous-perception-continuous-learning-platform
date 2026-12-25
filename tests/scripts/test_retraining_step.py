"""Steps of the retraining pipeline: the Kubernetes API and MLflow are replaced, the arguments are the real ones."""

import contextlib
import json
import urllib.error
from types import SimpleNamespace

import pytest

import scripts.retraining_step as rs
from scripts import auto_label, gate_candidate, select_hard_cases, train_detection
from src.platform.training.trainjob import QUEUE, QUEUE_LABEL

TRAIN = ["train", "--pipeline", "retrain-1", "--image", "apcl/train:abc", "--model", "yolo11n", "--experiment", "apcl/x",
         "--epochs", "50", "--seed", "43", "--deadline-s", "5400", "--flywheel-run", "f1", "--flywheel-sha256", "ab"]


def _job(kind):
    return {"status": {"conditions": [{"type": kind, "status": "True"}]}}


@pytest.fixture
def cluster(monkeypatch):
    """Answers of the API server, one per GET, and the calls it got."""
    calls, answers = [], []

    def api(method, path, body=None):
        calls.append((method, path, body))
        if method == "POST":
            return body
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(rs, "kube_api", api)
    monkeypatch.setattr(rs.time, "sleep", lambda s: None)
    monkeypatch.setattr(rs, "run_of", lambda name, experiment: f"run of {name} in {experiment}")
    return calls, answers


def _http(code):
    return urllib.error.HTTPError("url", code, "refused", {}, None)


def test_train_starts_a_queued_job_and_hands_on_its_run(tmp_path, cluster, capsys):
    calls, answers = cluster
    answers += [{}, urllib.error.URLError("down"), _http(503), _job("Complete")]
    out = tmp_path / "new/run_id"
    rs.main([*TRAIN, "--run-id-out", str(out)])
    assert out.read_text() == "run of retrain-1-s43 in apcl/x"
    (method, path, job), *polls = calls
    assert method == "POST" and path.endswith("/namespaces/apcl-training/trainjobs")
    assert job["metadata"]["labels"] == {QUEUE_LABEL: QUEUE} and job["spec"]["activeDeadlineSeconds"] == 5400
    assert {(m, p) for m, p, _ in polls} == {("GET", f"{path}/retrain-1-s43")}
    assert json.loads(capsys.readouterr().out.splitlines()[-1].removeprefix(rs.RESULT))["seed"] == 43

    # The training script accepts these arguments and sees the flywheel frames and the tags.
    args = train_detection.parse_args(job["spec"]["trainer"]["args"])
    assert (args.flywheel_run, args.flywheel_sha256, args.seed, args.epochs) == ("f1", "ab", 43, 50)
    assert train_detection.parse_tags(args.tag) == {
        "runtime": "trainjob", "trainjob": "retrain-1-s43", "image": "apcl/train:abc", "purpose": "candidate",
        "pipeline": "retrain-1",
    }


@pytest.mark.parametrize("answer, error", [
    (_job("Failed"), RuntimeError), (_http(404), urllib.error.HTTPError), (_http(403), urllib.error.HTTPError),
])
def test_train_without_a_completed_job_is_an_error(tmp_path, cluster, answer, error):
    cluster[1].append(answer)
    with pytest.raises(error):
        rs.main([*TRAIN, "--run-id-out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_lasting_outage_and_endless_job_are_errors(cluster, monkeypatch):
    cluster[1].extend([urllib.error.URLError("down")] * rs.MAX_FAILED_CALLS)
    with pytest.raises(urllib.error.URLError):
        rs.wait_for_trainjob("x", 1000)
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(rs.time, "monotonic", lambda: next(clock))
    cluster[1].extend([{}] * 100)
    with pytest.raises(TimeoutError):
        rs.wait_for_trainjob("x", 60)


@pytest.mark.parametrize("statuses, ok", [(["FINISHED"], True), (["FAILED"], False), ([], False),
                                          (["FINISHED", "FINISHED"], False)])
def test_run_of_a_trainjob_must_be_unique_and_finished(tmp_path, monkeypatch, statuses, ok):
    monkeypatch.setattr(rs, "resolve_tracking_uri", lambda: f"sqlite:///{tmp_path / 'm.db'}")
    rs.mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    exp = rs.mlflow.create_experiment("apcl/x", artifact_location=(tmp_path / "art").as_uri())
    for status in statuses:
        with rs.mlflow.start_run(experiment_id=exp, tags={"trainjob": "job"}) as run:
            pass
        rs.mlflow.MlflowClient().set_terminated(run.info.run_id, status)
    with rs.mlflow.start_run(experiment_id=exp, tags={"trainjob": "another job"}):
        pass
    if ok:
        assert rs.run_of("job", "apcl/x")
    else:
        with pytest.raises(RuntimeError, match="one finished run"):
            rs.run_of("job", "apcl/x")


@pytest.mark.parametrize("source", ["auto", "dataset_gt"])
def test_select_hands_on_run_and_hash(tmp_path, monkeypatch, source):
    seen, tagged, checked = [], [], []
    monkeypatch.setattr(rs, "check_baselines", lambda *a: checked.append(a))
    monkeypatch.setattr(select_hard_cases, "run", lambda args: seen.append(args) or ("r1", "cd"))
    monkeypatch.setattr(rs, "tag_pipeline", lambda *a: tagged.append(a))
    rs.main(["select", "--pipeline", "p", "--dt", "2026-12-24", "--reference-run", "a", "--current-run", "b",
             "--label-source", source, "--matches", "/matches/m.json",
             "--baseline-runs", "a,b", "--seeds", "42,43", "--model", "yolo11n", "--epochs", "50",
             "--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")])
    assert (tmp_path / "run").read_text() == "r1" and (tmp_path / "sha").read_text() == "cd"
    assert seen[0].allow_dataset_gt is (source == "dataset_gt") and seen[0].label_source == source
    assert tagged == [("r1", "p")]
    assert checked == [(["a", "b"], ["42", "43"], "yolo11n", "50")]


def test_label_hands_on_the_labelled_manifest(tmp_path, monkeypatch, capsys):
    seen, tagged = [], []
    monkeypatch.setattr(auto_label, "run", lambda args: seen.append(args) or ("r2", "ef"))
    monkeypatch.setattr(rs, "tag_pipeline", lambda *a: tagged.append(a))
    rs.main(["label", "--pipeline", "p", "--teacher-run", "t1", "--queue-run", "r1", "--queue-sha256", "cd",
             "--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")])
    assert (tmp_path / "run").read_text() == "r2" and (tmp_path / "sha").read_text() == "ef"
    assert (seen[0].run, seen[0].sha256, seen[0].teacher_run) == ("r1", "cd", "t1") and tagged == [("r2", "p")]
    assert '"step": "label"' in capsys.readouterr().out


def test_a_refused_teacher_ends_the_pipeline(tmp_path, monkeypatch):
    def refuse(args):
        raise ValueError("teacher run t1 is too weak to label")

    monkeypatch.setattr(auto_label, "run", refuse)
    with pytest.raises(ValueError, match="too weak"):
        rs.main(["label", "--pipeline", "p", "--teacher-run", "t1", "--queue-run", "r1", "--queue-sha256", "cd",
                 "--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")])
    assert not (tmp_path / "run").exists()  # so KFP starts no training


@pytest.mark.parametrize("seeds, model, epochs, word", [
    (["42", "43"], "yolo11n", "50", None), (["42", "44"], "yolo11n", "50", "seeds"),
    (["42", "43"], "yolov8n", "50", "yolov8n"), (["42", "43"], "yolo11n", "3", "3 epochs"),
])
def test_baselines_are_checked_before_the_training(monkeypatch, seeds, model, epochs, word):
    params = {r: {"seed": s, "model": "yolo11n", "train_epochs": "50"} for r, s in (("b", "43"), ("a", "42"))}
    monkeypatch.setattr(rs, "resolve_tracking_uri", lambda: "sqlite://")
    monkeypatch.setattr(gate_candidate, "load_scored", lambda run: SimpleNamespace(params=params[run]))
    with contextlib.nullcontext() if word is None else pytest.raises(ValueError, match=word):
        rs.check_baselines(["b", "a"], seeds, model, epochs)


def test_gate_hands_on_the_decision(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path))
    (tmp_path / "kitti/object").mkdir(parents=True)
    monkeypatch.setattr(rs, "tag_pipeline", lambda *a: None)
    monkeypatch.setattr(gate_candidate, "decide",
                        lambda b, c, root: {"run_id": "g", "decision": "rejected", "pairs": [b, c]})
    rs.main(["gate", "--pipeline", "p", "--baseline-runs", "a,b", "--candidate-runs", "c,d",
             "--decision-out", str(tmp_path / "decision")])
    assert (tmp_path / "decision").read_text() == "rejected"
    assert '"pairs": [["a", "b"], ["c", "d"]]' in capsys.readouterr().out
