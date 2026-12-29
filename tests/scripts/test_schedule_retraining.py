"""The schedule of the retraining. The cluster and the KFP client are replaced, the arguments are the real ones."""

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

import scripts.schedule_retraining as sr

ARGS = ["--image", "apcl/train:abc", "--dt", "yesterday", "--reference-dt", "2026-12-20", "--reference-run", "ref", "--current-run",
        "stream-", "--teacher-run", "t1", "--baseline-runs", "r1", "r2"]


class Client:
    def __init__(self, host=None):
        pass

    def list_recurring_runs(self, page_size):
        return SimpleNamespace(recurring_runs=[SimpleNamespace(display_name=n, recurring_run_id=i) for n, i in schedules])

    def delete_recurring_run(self, i):
        schedules[:] = [s for s in schedules if s[1] != i]

    def create_experiment(self, name):
        return SimpleNamespace(experiment_id="e1")

    def create_recurring_run(self, **kw):
        created.append(kw)
        return SimpleNamespace(recurring_run_id="new")


schedules, created, applied, served, made = [], [], [], [], {}


@pytest.fixture
def cluster(monkeypatch, tmp_path):
    for seen in (schedules, created, applied, served, made):
        seen.clear()
    schedules.extend([(sr.SCHEDULE, "old"), ("of somebody else", "other")])
    monkeypatch.setitem(sys.modules, "kfp", SimpleNamespace(Client=Client))
    for name, value in {
        "kfp_api": lambda: contextlib.nullcontext("http://kfp"), "passwords": lambda: {}, "node": lambda cmd: "ok",
        "prepare_cluster": lambda *a: None, "publish": lambda client, args: ("p1", "v1"), "mounted": lambda: list(served), "server_exists": lambda: bool(served),
        "serve_dataset": lambda *a: served.append("x"), "stop_dataset": lambda out: served.clear(),
        "apply_object": applied.append, "kubectl": lambda *a: "", "OUT": tmp_path,
        "apply_secret": lambda ns, name, data: made.update({name: data}),
    }.items():
        monkeypatch.setattr(sr, name, value)
    monkeypatch.setenv("APCL_MLFLOW_MONITOR_PASSWORD", "monitor-pw")


def test_the_schedule_is_switched_off_unless_asked(cluster, capsys):
    assert sr.main(ARGS) == 0
    assert schedules == [("of somebody else", "other")]  # the old one of ours is replaced
    (run,) = created
    assert run["enabled"] is False and run["max_concurrency"] == 1 and run["no_catchup"] is True and run["enable_caching"] is False
    assert (run["pipeline_id"], run["version_id"]) == ("p1", "v1")
    assert (run["params"]["dt"], run["params"]["current_run"]) == ("yesterday", "stream-")
    assert "pipeline" not in run["params"]  # every run takes its name from its own id
    assert json.loads(capsys.readouterr().out)["enabled"] is False and not served
    sr.main([*ARGS, "--enable", "--serve-dataset"])
    assert created[1]["enabled"] is True and served


def test_the_trigger_gets_the_same_pipeline_for_the_logs_of_today(cluster):
    sr.main(ARGS)
    (config,) = applied
    assert config["metadata"] == {"name": "apcl-retrain-trigger", "namespace": "apcl-monitoring"}
    given = json.loads(config["data"]["arguments"])
    assert given == created[0]["params"] | {"dt": "today"}


def test_the_token_is_made_once_and_never_shown(cluster, monkeypatch, capsys):
    sr.main(ARGS)
    assert len(made[sr.TOKEN]["token"]) >= 32
    assert made["apcl-retrain-trigger"]["MLFLOW_TRACKING_USERNAME"] == "apcl-monitor"
    out = "".join(capsys.readouterr())
    assert made[sr.TOKEN]["token"] not in out and "monitor-pw" not in out
    made.clear()
    monkeypatch.setattr(sr, "kubectl", lambda *a: "secret/x" if "get" in a else "")
    sr.main(ARGS)
    assert sr.TOKEN not in made  # Alertmanager has it already


def test_nothing_happens_without_the_password_of_the_trigger(cluster, monkeypatch, capsys):
    monkeypatch.delenv("APCL_MLFLOW_MONITOR_PASSWORD")
    assert sr.main(ARGS) == 2 and not created and not applied


def test_stop_deletes_the_schedule_and_the_dataset_server(cluster, monkeypatch):
    served.append("x")
    monkeypatch.setattr(sr, "kubectl", lambda *a: '{"items": [{"metadata": {"name": "t"}, "status": {"conditions": [{"type": "Complete", "status": "True"}]}}]}')
    assert sr.main(["--stop"]) == 0
    assert schedules == [("of somebody else", "other")] and not served and not created


def test_stop_keeps_the_dataset_for_a_job_that_needs_it(cluster, monkeypatch, capsys):
    served.append("x")
    monkeypatch.setattr(sr, "kubectl", lambda *a: '{"items": [{"metadata": {"name": "t1"}}]}')
    assert sr.main(["--stop"]) == 1 and served and "t1 still needs" in capsys.readouterr().err


def test_stop_ends_the_server_also_without_a_cluster(cluster, monkeypatch):
    served.append("x")
    monkeypatch.setattr(sr, "node", lambda cmd: "")
    monkeypatch.setattr(sr, "mounted", lambda: [])
    assert sr.main(["--stop"]) == 0 and not served and len(schedules) == 2
    monkeypatch.setattr(sr, "stop_dataset", lambda out: pytest.fail("there is no server"))
    assert sr.main(["--stop"]) == 0


@pytest.mark.parametrize("extra", [["--stop"], ["--cron", "0 19 * * *"], ["--seeds", "42"], ["--enable", "--image", "apcl/train:abc-cpu"]])
def test_bad_arguments(extra):
    with pytest.raises(SystemExit):
        sr.parse_args([*ARGS, *extra])
