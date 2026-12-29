"""The monitors of the logs and of drift, and the way of an alert to Slack (configs/kubernetes/monitors, monitoring). No cluster."""

import re
import shutil
import subprocess

import pytest
import yaml

from src.platform.monitoring import drift_monitor, log_monitor_service
from src.platform.observability.metrics import LogMonitorMetrics
from tests.kubernetes.test_resource_quota import K8S, _kind, _mib, _overlay_docs

REPO = K8S.parents[1]
INSTALL = (REPO / "scripts/k8s_install_streaming.sh").read_text()
DOCS = _overlay_docs(K8S / "monitors")
MONITORING = [d for f in ("prometheus.yaml", "alertmanager.yaml") for d in yaml.safe_load_all((K8S / "monitoring" / f).read_text())]
NAMES = ["apcl-log-monitor", "apcl-drift-monitor"]
PROMETHEUS = "cluster.local/ns/apcl-monitoring/sa/apcl-prometheus"


def pod(docs: list[dict], name: str) -> dict:
    (found,) = [d for d in _kind(docs, "Deployment") if d["metadata"]["name"] == name]
    return found["spec"]["template"]["spec"]


def container(docs: list[dict], name: str) -> dict:
    return pod(docs, name)["containers"][0]


@pytest.mark.parametrize(("name", "module"), [(NAMES[0], log_monitor_service), (NAMES[1], drift_monitor)])
def test_the_program_exists_and_accepts_its_arguments(name, module, monkeypatch):
    program, *args = container(DOCS, name)["args"]
    assert program == module.__name__
    if module is drift_monitor:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        parsed = drift_monitor._parse_args(args)
        assert parsed.unpaired and parsed.reference_dt  # the stream names no frames, and the reference is old
    else:
        source = (REPO / "src/platform/monitoring/log_monitor_service.py").read_text()
        assert all(f'"{a.split("=")[0]}"' in source for a in args)


@pytest.mark.parametrize("name", NAMES)
def test_only_prometheus_reads_the_numbers_and_it_does(name):
    (policy,) = [p for p in _kind(DOCS, "AuthorizationPolicy") if p["metadata"]["name"] == name]
    (rule,) = policy["spec"]["rules"]
    (port,) = container(DOCS, name)["ports"]
    assert policy["spec"]["selector"]["matchLabels"] == {"app": name}
    assert rule["from"] == [{"source": {"principals": [PROMETHEUS]}}]
    assert rule["to"] == [{"operation": {"ports": [str(port["containerPort"])]}}] and port["name"] == "metrics"
    config = next(c["data"]["prometheus.yml"] for c in _kind(MONITORING, "ConfigMap"))
    jobs = {j["job_name"]: j for j in yaml.safe_load(config)["scrape_configs"]}
    job = jobs[name.removeprefix("apcl-")]  # the alert rules use this name
    assert job["relabel_configs"][0]["regex"] == f"{name};metrics"
    assert "apcl-monitoring" in {r["metadata"]["namespace"] for r in _kind(MONITORING, "Role")}


def test_log_monitor_scales_by_what_waits_in_kafka():
    (scaling,) = _kind(DOCS, "ScaledObject")
    assert scaling["spec"]["scaleTargetRef"]["name"] == NAMES[0] and scaling["spec"]["maxReplicaCount"] > 1
    query = scaling["spec"]["triggers"][0]["metadata"]["query"]
    assert LogMonitorMetrics().registry.get_sample_value(re.search(r"apcl_\w+", query)[0]) == 0
    (deployment,) = [d for d in _kind(DOCS, "Deployment") if d["metadata"]["name"] == NAMES[0]]
    assert "replicas" not in deployment["spec"]  # an apply would undo the scaling


def test_an_alert_gets_from_prometheus_to_slack():
    config = yaml.safe_load(next(c["data"]["prometheus.yml"] for c in _kind(MONITORING, "ConfigMap")))
    (target,) = config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    service = next(s for s in _kind(MONITORING, "Service") if s["metadata"]["name"] == "apcl-alertmanager")
    assert target == f"apcl-alertmanager.apcl-monitoring.svc.cluster.local:{service['spec']['ports'][0]['port']}"
    mesh = list(yaml.safe_load_all((K8S / "mesh/authz-monitoring.yaml").read_text()))
    (rule,) = next(p for p in mesh if p["metadata"]["name"] == "apcl-alertmanager")["spec"]["rules"]
    assert rule["from"] == [{"source": {"principals": [PROMETHEUS]}}]
    alertmanager = pod(MONITORING, "apcl-alertmanager")
    settings = yaml.safe_load((REPO / "configs/observability/alertmanager.yml").read_text())
    folder, _, key = settings["global"]["slack_api_url_file"].rpartition("/")
    (mount,) = [m for m in alertmanager["containers"][0]["volumeMounts"] if m["mountPath"] == folder]
    (secret,) = [v["secret"]["secretName"] for v in alertmanager["volumes"] if v["name"] == mount["name"]]
    assert f"metadata: {{name: {secret}, namespace: apcl-monitoring}}" in INSTALL and f"  {key}: " in INSTALL


def test_install_script_makes_the_image_and_every_secret():
    assert re.search(r"for name in gateway monitor; do", INSTALL)
    for name in NAMES:
        spec = container(DOCS, name)
        assert spec["image"] == "apcl/monitor:local" and spec["imagePullPolicy"] == "Never"
        (secret,) = [e["secretRef"]["name"] for e in spec["envFrom"]]
        assert f"metadata: {{name: {secret}, namespace: apcl-monitoring}}" in INSTALL


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")
def test_everything_has_a_place_in_the_namespace():
    out = subprocess.run(["kubectl", "kustomize", str(K8S / "overlays/laptop-cpu")], capture_output=True, text=True, check=True, timeout=60)
    (quota,) = [d for d in yaml.safe_load_all(out.stdout) if d and d["kind"] == "ResourceQuota" and d["metadata"]["name"] == "apcl-monitoring-quota"]
    copies = _kind(DOCS, "ScaledObject")[0]["spec"]["maxReplicaCount"]
    specs = [container(DOCS, NAMES[0])] * copies + [container(DOCS, NAMES[1])]
    specs += [container(_overlay_docs(K8S / "retraining"), "apcl-retrain-trigger")]
    specs += [container(MONITORING, n) for n in ("apcl-prometheus", "apcl-alertmanager")]
    assert sum(_mib(s["resources"]["limits"]["memory"]) for s in specs) <= _mib(quota["spec"]["hard"]["limits.memory"])
    assert len(specs) <= int(quota["spec"]["hard"]["pods"])
