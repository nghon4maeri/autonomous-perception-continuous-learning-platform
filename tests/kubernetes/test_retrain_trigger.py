"""The way of a drift alert to the retraining (configs/kubernetes/retraining). No cluster."""

import json
from argparse import Namespace

import pytest
import yaml

import scripts.schedule_retraining as sr
from scripts.init_mlflow_users import USERS
from src.platform.training import webhook_trigger as wt
from tests.kubernetes.test_monitors import MONITORING, container, pod
from tests.kubernetes.test_resource_quota import K8S, _kind, _overlay_docs

REPO = K8S.parents[1]
DOCS = _overlay_docs(K8S / "retraining")
NAME = "apcl-retrain-trigger"
SETTINGS = yaml.safe_load((REPO / "configs/observability/alertmanager.yml").read_text())
ARGS = Namespace(dt="yesterday", reference_dt="", reference_run="a", current_run="stream-", baseline_runs=["r1", "r2"], model="yolo11n",
                 experiment="apcl/track-a/kitti-trainjob", epochs=50, deadline_s=5400)


@pytest.fixture
def parsed(monkeypatch):
    """The arguments as the pod gets them."""
    monkeypatch.setenv(wt.TOKEN_ENV, "t" * 40)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    spec = container(DOCS, NAME)
    program, *args = spec["args"]
    assert program == wt.__name__
    settings = sr.trigger_settings("p1", "v1", ARGS)
    for entry in spec["env"]:
        ref = entry.get("valueFrom", {}).get("configMapKeyRef")
        if ref:
            assert ref["name"] == sr.TRIGGER
            args = [a.replace(f"$({entry['name']})", settings[ref["key"]]) for a in args]
    assert not any("$(" in a for a in args)
    return wt.parse_args(args)


def test_it_decides_but_starts_nothing(parsed):
    assert parsed.dry_run and "--live" not in container(DOCS, NAME)["args"]
    assert parsed.auth_token and parsed.kfp_url == wt.CLUSTER_KFP
    assert (parsed.pipeline_id, parsed.pipeline_version_id) == ("p1", "v1")
    assert parsed.fixed_parameters["dt"] == "today" and parsed.fixed_parameters["epochs"] == 50


def test_its_mlflow_account_may_write_the_decisions(parsed):
    assert parsed.experiment in USERS["apcl-monitor"][1]
    drift = next(a for a in container(_overlay_docs(K8S / "monitors"), "apcl-drift-monitor")["args"] if a.startswith("--experiment="))
    assert parsed.drift_experiment == drift.split("=")[1]


def test_only_alertmanager_reaches_it_and_only_it_reaches_the_pipelines():
    policies = {p["metadata"]["name"]: p for p in _kind(DOCS, "AuthorizationPolicy")}
    allowed = {n: (p["spec"]["selector"]["matchLabels"]["app"], p["spec"]["rules"]) for n, p in policies.items()}
    assert allowed == {
        NAME: (NAME, [{"from": [{"source": {"principals": ["cluster.local/ns/apcl-monitoring/sa/apcl-alertmanager"]}}],
                       "to": [{"operation": {"ports": ["9096"]}}]}]),
        "allow-retrain-trigger": ("ml-pipeline", [{"from": [{"source": {"principals": [f"cluster.local/ns/apcl-monitoring/sa/{NAME}"]}}],
                                                   "to": [{"operation": {"ports": ["8888"]}}]}]),
    }
    assert policies["allow-retrain-trigger"]["metadata"]["namespace"] == "kubeflow"


def test_drift_goes_to_slack_and_to_the_trigger_with_the_token():
    first, *others = SETTINGS["route"]["routes"]
    assert first == {"receiver": "retrain-trigger", "matchers": [f'alertname="{wt.ALERT_NAME}"'], "continue": True}
    assert all(r["receiver"].startswith("slack") for r in others)
    (receiver,) = [r for r in SETTINGS["receivers"] if r["name"] == "retrain-trigger"]
    (hook,) = receiver["webhook_configs"]
    (host,) = wt.CLUSTER_HOSTS
    assert hook["url"] == f"http://{host}:9096{wt.WEBHOOK_PATH}" and hook["send_resolved"] is False
    assert hook["max_alerts"] <= wt.MAX_ALERTS_PER_PAYLOAD
    folder, _, key = hook["http_config"]["authorization"]["credentials_file"].rpartition("/")
    alertmanager = pod(MONITORING, "apcl-alertmanager")
    (mount,) = [m for m in alertmanager["containers"][0]["volumeMounts"] if m["mountPath"] == folder]
    (secret,) = [v["secret"]["secretName"] for v in alertmanager["volumes"] if v["name"] == mount["name"]]
    token = next(e for e in container(DOCS, NAME)["env"] if e["name"] == wt.TOKEN_ENV)["valueFrom"]["secretKeyRef"]
    assert token == {"name": secret, "key": key} and secret == sr.TOKEN


@pytest.mark.parametrize("token", ["", "short", "has space " * 5])
def test_in_the_cluster_a_good_token_is_needed(monkeypatch, token):
    monkeypatch.setenv(wt.TOKEN_ENV, token)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    with pytest.raises(SystemExit):
        wt.parse_args(["--in-cluster", "--state-db", "x", "--pipeline-id", "p", "--pipeline-version-id", "v", "--dataset", "d", "--split", "val"])


def test_only_the_service_of_the_pipelines_is_allowed_besides_loopback():
    wt.KfpHttpClient(wt.CLUSTER_KFP)
    for url in ("http://example.com:8888", wt.CLUSTER_KFP + ".example.com", "http://ml-pipeline.kubeflow.svc.cluster.local:80"):
        with pytest.raises(ValueError):
            wt.KfpHttpClient(url)


def test_settings_are_json_of_the_arguments():
    assert json.loads(sr.trigger_settings("p", "v", ARGS)["arguments"])["baseline_runs"] == "r1,r2"
