"""Steps of the retraining pipeline: the Kubernetes API and MLflow are replaced, the arguments are the real ones."""

import contextlib
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

import scripts.retraining_step as rs
from scripts import auto_label, gate_candidate, select_hard_cases, train_detection
from src.platform.training.flywheel import NothingNew
from src.platform.training.trainjob import QUEUE, QUEUE_LABEL

UID = ["--run-uid", "0a1b2c3d-1111-2222-3333-444455556666"]
TRAIN = ["train", "--pipeline", "retrain-1", *UID, "--image", "apcl/train:abc", "--model", "yolo11n", "--experiment", "apcl/x",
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


def test_a_job_that_never_got_the_gpu_does_not_stay_in_the_queue(tmp_path, cluster, monkeypatch):
    clock = iter(range(0, 10**7, 1000))
    monkeypatch.setattr(rs.time, "monotonic", lambda: next(clock))
    cluster[1].extend([{}] * 100)
    api = rs.kube_api
    monkeypatch.setattr(rs, "kube_api", lambda m, p, body=None: cluster[0].append((m, p, body)) if m == "DELETE" else api(m, p, body))
    with pytest.raises(TimeoutError):
        rs.main([*TRAIN, "--run-id-out", str(tmp_path / "out")])
    assert cluster[0][-1][0] == "DELETE" and cluster[0][-1][1].endswith("/trainjobs/retrain-1-s43")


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
    seen, checked = [], []
    monkeypatch.setattr(rs, "check_baselines", lambda *a: checked.append(a))
    monkeypatch.setattr(select_hard_cases, "run", lambda args: seen.append(args) or ("r1", "cd"))
    rs.main(["select", "--pipeline", "p", *UID, "--dt", "2026-12-24", "--reference-run", "a", "--current-run", "b",
             "--label-source", source, "--matches", "/matches/m.json",
             "--baseline-runs", "a,b", "--seeds", "42,43", "--model", "yolo11n", "--epochs", "50",
             "--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")])
    assert (tmp_path / "run").read_text() == "r1" and (tmp_path / "sha").read_text() == "cd"
    assert seen[0].allow_dataset_gt is (source == "dataset_gt") and seen[0].label_source == source
    assert seen[0].pipeline == "p" and seen[0].reference_dt is None  # the day of the logs
    assert checked == [(["a", "b"], ["42", "43"], "yolo11n", "50")]


def test_label_hands_on_the_labelled_manifest(tmp_path, monkeypatch, capsys):
    seen, tagged = [], []
    monkeypatch.setattr(auto_label, "run", lambda args: seen.append(args) or ("r2", "ef"))
    monkeypatch.setattr(rs, "tag_pipeline", lambda *a: tagged.append(a))
    rs.main(["label", "--pipeline", "p", *UID, "--teacher-run", "t1", "--queue-run", "r1", "--queue-sha256", "cd",
             "--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")])
    assert (tmp_path / "run").read_text() == "r2" and (tmp_path / "sha").read_text() == "ef"
    assert (seen[0].run, seen[0].sha256, seen[0].teacher_run) == ("r1", "cd", "t1") and tagged == [("r2", "p")]
    assert '"step": "label"' in capsys.readouterr().out


def test_a_refused_teacher_ends_the_pipeline(tmp_path, monkeypatch):
    def refuse(args):
        raise ValueError("teacher run t1 is too weak to label")

    monkeypatch.setattr(auto_label, "run", refuse)
    with pytest.raises(ValueError, match="too weak"):
        rs.main(["label", "--pipeline", "p", *UID, "--teacher-run", "t1", "--queue-run", "r1", "--queue-sha256", "cd",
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
    rs.main(["gate", "--pipeline", "p", *UID, "--baseline-runs", "a,b", "--candidate-runs", "c,d",
             "--decision-out", str(tmp_path / "decision")])
    assert (tmp_path / "decision").read_text() == "rejected"
    assert '"pairs": [["a", "b"], ["c", "d"]]' in capsys.readouterr().out


SELECT = ["select", *UID, "--dt", "yesterday", "--reference-run", "a", "--current-run", "stream-", "--label-source", "auto",
          "--matches", "/m.json", "--baseline-runs", "a,b", "--seeds", "42,43", "--model", "yolo11n", "--epochs", "50"]


def test_a_day_without_new_pictures_ends_the_pipeline_without_an_error(tmp_path, monkeypatch):
    def nothing(args):
        raise NothingNew("no logs for run 'stream-'")

    monkeypatch.setattr(rs, "check_baselines", lambda *a: None)
    monkeypatch.setattr(select_hard_cases, "run", nothing)
    out = ["--run-id-out", str(tmp_path / "run"), "--sha256-out", str(tmp_path / "sha")]
    rs.main([*SELECT, "--pipeline", "p", "--reference-dt", "2026-12-20", *out])
    assert (tmp_path / "run").read_text() == rs.NOTHING

    def broken(args):
        raise ValueError("no reference")

    monkeypatch.setattr(select_hard_cases, "run", broken)
    with pytest.raises(ValueError):
        rs.main([*SELECT, "--pipeline", "p", *out])


def test_a_run_without_a_name_gets_one_from_its_id():
    out = ["--run-id-out", "r", "--sha256-out", "s"]
    assert rs.parse_args([*SELECT, "--pipeline", "", *out]).pipeline == "retrain-0a1b2c3d-1111"
    for bad in ("a' or tags.x = 'b", "Upper", "x" * 36, "-a"):
        with pytest.raises(SystemExit):
            rs.parse_args([*SELECT, "--pipeline", bad, *out])


GATE = {"decision": "rejected", "reasons": ["seed 42: mAP50 gain +0.10 pp, needs +0.5 pp"],
        "pairs": [{"seed": "42", "baseline_map50": 0.61, "candidate_map50": 0.611, "gain_pp": 0.1}]}


def _run(step, tags=None, params=None, metrics=None):
    return SimpleNamespace(info=SimpleNamespace(run_id=f"id-{step}", artifact_uri="x"),
                           data=SimpleNamespace(tags={"step": step, "pipeline": "p"} | (tags or {}), params=params or {},
                                                metrics=metrics or {}))


@pytest.mark.parametrize("failed, runs, gate, severity, words", [
    ([], [_run("select", metrics={"frames_in_manifest": 12.0}), _run("gate")], GATE, "warning", ["pictures found': 12", "rejected", "needs +0.5 pp", "+0.10 pp", "id-gate"]),
    ([], [_run("select"), _run("gate")], GATE | {"decision": "eligible", "reasons": []}, "info", ["owner decides"]),
    ([], [_run("select", {"rejected": "no logs", "nothing_new": "true"}, {"dt": "2026-12-29"})], None, "info", ["nothing new", "no logs", "2026-12-29"]),
    (["select"], [_run("select", {"rejected": "val drives"})], None, "warning", ["failed", "select", "val drives"]),
    ([], [_run("select", {"rejected": "val drives"})], None, "warning", ["failed", "unknown", "val drives"]),  # KFP does not show it yet
    (["train seed 42"], [_run("select")], None, "warning", ["failed", "train seed 42"]),
    ([], [], None, "warning", ["failed", "unknown"]),
])
def test_the_message_says_how_it_ended(monkeypatch, failed, runs, gate, severity, words):
    monkeypatch.setattr(rs.mlflow.artifacts, "load_dict", lambda uri: gate)
    title, level, details = rs.report("p", failed, {r.data.tags["step"]: r for r in runs})
    assert level == severity
    for word in words:
        assert word in f"{title} {details}"


def test_many_reasons_are_cut(monkeypatch):
    monkeypatch.setattr(rs.mlflow.artifacts, "load_dict", lambda uri: GATE | {"reasons": [f"r{i}" for i in range(30)]})
    details = rs.report("p", [], {"gate": _run("gate")})[2]
    assert details["more reasons"] == 30 - rs.MAX_REASONS and "r7" in details.values() and "r8" not in details.values()


@pytest.mark.parametrize("sent", [True, False])
def test_notify_reads_the_runs_and_sends(monkeypatch, sent):
    asked, messages = {}, []
    monkeypatch.setattr(rs, "resolve_tracking_uri", lambda: "sqlite://")
    monkeypatch.setattr(rs, "failed_steps", lambda url, uid: asked.update(url=url, uid=uid) or [])
    newest_first = [_run("gate"), _run("select", params={"dt": "new"}), _run("select", params={"dt": "old"})]
    monkeypatch.setattr(rs.mlflow, "search_runs", lambda **kw: asked.update(kw) or newest_first)
    monkeypatch.setattr(rs.mlflow.artifacts, "load_dict", lambda uri: GATE)
    slack = SimpleNamespace(send=lambda title, **kw: messages.append((title, kw)) or sent)
    monkeypatch.setattr(rs.SlackNotifier, "from_env", classmethod(lambda cls: slack))
    with contextlib.nullcontext() if sent else pytest.raises(RuntimeError, match="Slack"):
        rs.main(["notify", "--pipeline", "p", *UID, "--experiment", "apcl/x", "--kfp-url", "http://kfp"])
    assert asked["uid"] == UID[1] and asked["filter_string"] == "tags.pipeline = 'p'"
    ((_, kw),) = messages
    assert kw["severity"] == "warning" and kw["details"]["day of the logs"] == "new"


@pytest.mark.parametrize("broken", ["search", "kfp"])
def test_the_message_is_sent_also_when_the_result_cannot_be_read(monkeypatch, broken):
    def fail(*a, **kw):
        raise rs.MlflowException("server is down") if broken == "search" else OSError("no route")

    messages = []
    monkeypatch.setattr(rs, "resolve_tracking_uri", lambda: "sqlite://")
    monkeypatch.setattr(rs.mlflow, "search_runs", fail if broken == "search" else lambda **kw: [])
    monkeypatch.setattr(rs, "failed_steps", fail)
    slack = SimpleNamespace(send=lambda title, **kw: messages.append((title, kw["severity"])) or True)
    monkeypatch.setattr(rs.SlackNotifier, "from_env", classmethod(lambda cls: slack))
    rs.main(["notify", "--pipeline", "p", *UID, "--experiment", "apcl/x", "--kfp-url", "http://kfp"])
    assert messages == [("Retraining p has ended, the result could not be read", "warning")]


def test_failed_steps_are_read_from_kfp(monkeypatch):
    tasks = [("retraining", "FAILED", "3"), ("train seed 43", "FAILED", "2"), ("label", "FAILED", "1"), ("select", "SUCCEEDED", "0"),
             ("label-driver", "FAILED", "1"), ("gate", "SKIPPED", None)]
    answer = {"run_details": {"task_details": [{"display_name": n, "state": s, "end_time": e} for n, s, e in tasks]}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/apis/v2beta1/runs/u1" else 404)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert rs.failed_steps(f"http://127.0.0.1:{server.server_port}", "u1") == ["label", "train seed 43"]
    finally:
        server.shutdown()
        server.server_close()
