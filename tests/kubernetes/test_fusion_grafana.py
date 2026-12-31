"""Live fusion and Grafana in the cluster (configs/kubernetes/fusion, grafana, overlays/laptop-fusion). No cluster needed."""

import json
import re
import shutil
import subprocess

import pytest
import yaml

from scripts import run_live_fusion
from src.platform.fusion.rig import Rig
from src.platform.ingestion.kafka_login import password_name
from src.platform.observability.metrics import LiveFusionMetrics
from tests.kubernetes.test_resource_quota import K8S, _kind, _mib, _overlay_docs
from tests.kubernetes.test_serving_manifests import _cpu

REPO = K8S.parents[1]
INSTALL = (REPO / "scripts/k8s_install_fusion.sh").read_text()
GRAFANA_FILES = REPO / "configs/observability/grafana"
FUSION = list(yaml.safe_load_all((K8S / "fusion/live-fusion.yaml").read_text()))
GRAFANA = list(yaml.safe_load_all((K8S / "grafana/grafana.yaml").read_text()))
PROMETHEUS = next(d for d in yaml.safe_load_all((K8S / "monitoring/prometheus.yaml").read_text()) if d["kind"] == "ConfigMap")
SETTINGS = yaml.safe_load(PROMETHEUS["data"]["prometheus.yml"])
needs_kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")


def pod(docs: list[dict]) -> dict:
    (deployment,) = _kind(docs, "Deployment")
    return deployment["spec"]["template"]["spec"]


def rendered(folder: str) -> list[dict]:
    out = subprocess.run(["kubectl", "kustomize", str(K8S / folder)], capture_output=True, text=True, check=True, timeout=60)
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def test_fusion_runs_once_with_arguments_that_the_program_takes(monkeypatch):
    (deployment,) = _kind(FUSION, "Deployment")
    assert deployment["spec"]["replicas"] == 1 and deployment["spec"]["strategy"] == {"type": "Recreate"}  # tracks are in memory
    source = (REPO / "scripts/run_live_fusion.py").read_text()
    args = pod(FUSION)["containers"][0]["args"]
    assert all(f'"{a.split("=")[0]}"' in source for a in args)
    # without a password for Kafka it stops before anything is opened, and that is after the arguments were read
    monkeypatch.delenv("APCL_KAFKA_FUSION_PASSWORD", raising=False)
    rig = f"--rig={REPO / 'configs/fusion/kitti_0926.yaml'}"
    with pytest.raises(RuntimeError, match="APCL_KAFKA_FUSION_PASSWORD"):
        run_live_fusion.main([rig, *(a for a in args if not a.startswith(("--rig=", "--metrics")))])


def test_fusion_has_its_own_kafka_user_and_only_prometheus_connects_to_it():
    (container,) = pod(FUSION)["containers"]
    (secret,) = [e["secretRef"]["name"] for e in container["envFrom"]]
    assert f'("{secret}", "apcl-serving", {{"{password_name("fusion")}": ' in INSTALL
    assert "--bootstrap=kafka.apcl-streaming.svc.cluster.local:9093" in container["args"]  # TLS
    (policy,) = _kind(FUSION, "AuthorizationPolicy")
    (rule,) = policy["spec"]["rules"]
    (port,) = container["ports"]
    assert policy["spec"]["selector"]["matchLabels"] == {"app": "apcl-live-fusion"}
    assert rule["from"] == [{"source": {"principals": ["cluster.local/ns/apcl-monitoring/sa/apcl-prometheus"]}}]
    assert rule["to"] == [{"operation": {"ports": [str(port["containerPort"])]}}]
    assert f"--metrics-port={port['containerPort']}" in container["args"] and "--metrics-address=0.0.0.0" in container["args"]


def test_prometheus_reads_fusion_under_the_name_that_its_alerts_use():
    (job,) = [j for j in SETTINGS["scrape_configs"] if j["job_name"] == "fusion"]
    assert job["relabel_configs"][0]["regex"] == "apcl-live-fusion;metrics"
    maps = yaml.safe_load((REPO / "configs/observability/kustomization.yaml").read_text())["configMapGenerator"]
    assert "alerts/apcl-fusion.rules.yml" in next(m["files"] for m in maps if m["name"] == "apcl-alert-rules")
    # Prometheus starts without the rule that live fusion must run, and takes it when configs/kubernetes/fusion has brought it
    extra = yaml.safe_load((REPO / "configs/observability/alerts/cluster/kustomization.yaml").read_text())["configMapGenerator"][0]
    (rules,) = [v["projected"]["sources"] for d in yaml.safe_load_all((K8S / "monitoring/prometheus.yaml").read_text()) if d["kind"] == "Deployment"
                for v in d["spec"]["template"]["spec"]["volumes"] if v["name"] == "rules"]
    assert {"configMap": {"name": extra["name"], "optional": True}} in rules and extra["options"]["disableNameSuffixHash"]
    assert "../../observability/alerts/cluster" in yaml.safe_load((K8S / "fusion/kustomization.yaml").read_text())["resources"]
    probe = pod(FUSION)["containers"][0]["readinessProbe"]["exec"]["command"]
    name = re.search(r'startswith\("(\w+) "', probe[-1])[1]
    assert LiveFusionMetrics().registry.get_sample_value(name) is not None


def test_grafana_asks_the_prometheus_of_the_cluster_and_no_pod_may_ask_grafana():
    (config,) = _kind(GRAFANA, "ConfigMap")
    (source,) = yaml.safe_load(config["data"]["prometheus.yml"])["datasources"]
    (local,) = yaml.safe_load((GRAFANA_FILES / "provisioning/datasources/prometheus.yml").read_text())["datasources"]
    assert source["uid"] == local["uid"]
    assert source["url"] == "http://apcl-prometheus.apcl-monitoring.svc.cluster.local:9090"
    assert source["jsonData"]["timeInterval"] == SETTINGS["global"]["scrape_interval"]
    for file in (GRAFANA_FILES / "dashboards").glob("*.json"):
        for panel in json.loads(file.read_text())["panels"]:
            if panel["type"] != "row":
                assert panel["datasource"]["uid"] == source["uid"], (file.name, panel["title"])
    policies = [p for f in ("mesh", "monitoring", "monitors", "grafana") for p in _kind(_overlay_docs(K8S / f), "AuthorizationPolicy")]
    assert not [p for p in policies if p["spec"].get("selector", {}).get("matchLabels") == {"app": "apcl-grafana"}]


def test_grafana_has_the_image_and_the_safe_settings_of_docker_compose():
    compose = yaml.safe_load((REPO / "configs/docker/observability-compose.yml").read_text())["services"]["grafana"]
    (container,) = pod(GRAFANA)["containers"]
    assert container["image"] == compose["image"]
    env = {e["name"]: e.get("value") for e in container["env"]}
    for name in ("GF_USERS_ALLOW_SIGN_UP", "GF_AUTH_ANONYMOUS_ENABLED", "GF_SERVER_ENFORCE_DOMAIN", "GF_SECURITY_COOKIE_SAMESITE",
                 "GF_PLUGINS_PREINSTALL_DISABLED", "GF_ANALYTICS_REPORTING_ENABLED"):
        assert env[name] == compose["environment"][name]
    (password,) = [e["valueFrom"]["secretKeyRef"] for e in container["env"] if e["name"] == "GF_SECURITY_ADMIN_PASSWORD"]
    assert f'("{password["name"]}", "apcl-monitoring", {{"{password["key"]}": ' in INSTALL


@pytest.mark.parametrize("docs", [FUSION, GRAFANA], ids=["fusion", "grafana"])
def test_pods_have_no_rights_that_they_do_not_need(docs):
    spec = pod(docs)
    (container,) = spec["containers"]
    assert spec["automountServiceAccountToken"] is False and spec["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"] == {
        "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True, "capabilities": {"drop": ["ALL"]}}
    assert container["resources"]["limits"]["memory"] == container["resources"]["requests"]["memory"]


@needs_kubectl
def test_the_mounted_files_are_those_of_the_repo():
    docs = {d["metadata"]["name"]: d for d in rendered("overlays/laptop-fusion") if d["kind"] == "ConfigMap"}
    spec = pod(rendered("fusion"))
    (rig,) = [v["configMap"]["name"] for v in spec["volumes"] if v["name"] == "rig"]
    assert Rig.model_validate(yaml.safe_load(docs[rig]["data"]["rig.yaml"]))
    volumes = {v["name"]: v.get("configMap", {}).get("name") for v in pod(rendered("grafana"))["volumes"]}
    (provider,) = yaml.safe_load(docs[volumes["providers"]]["data"]["apcl.yml"])["providers"]
    mounts = {m["name"]: m["mountPath"] for m in pod(GRAFANA)["containers"][0]["volumeMounts"]}
    assert mounts["dashboards"] == provider["options"]["path"]
    assert set(docs[volumes["dashboards"]]["data"]) == {f.name for f in (GRAFANA_FILES / "dashboards").glob("*.json")}


@needs_kubectl
def test_everything_has_a_place_and_takes_no_more_than_laptop_cpu():
    docs = rendered("overlays/laptop-fusion")
    quota = {q["metadata"]["namespace"]: q["spec"]["hard"] for q in _kind(docs, "ResourceQuota")}
    before = [q["spec"]["hard"]["limits.memory"] for q in _kind(rendered("overlays/laptop-cpu"), "ResourceQuota")]
    assert sum(_mib(q["limits.memory"]) for q in quota.values()) <= sum(map(_mib, before))

    copies = {s["spec"]["scaleTargetRef"]["name"]: s["spec"]["maxReplicaCount"] for s in _kind(docs, "ScaledObject")}
    (detector,) = _kind(docs, "InferenceService")
    waypoint = {"memory": "256Mi", "cpu": "1"}  # configs/kubernetes/mesh/waypoint.yaml
    extra = [d for f in ("monitoring", "retraining") for d in _overlay_docs(K8S / f)]
    used = {"apcl-serving": [waypoint, detector["spec"]["predictor"]["model"]["resources"]["limits"]], "apcl-monitoring": []}
    assert detector["spec"]["predictor"]["maxReplicas"] == 1
    for d in _kind(docs + extra, "Deployment"):
        if d["metadata"]["namespace"] in used:
            limits = pod([d])["containers"][0]["resources"]["limits"]
            used[d["metadata"]["namespace"]] += [limits] * copies.get(d["metadata"]["name"], 1)
    for namespace, limits in used.items():
        assert len(limits) >= 4  # nothing was forgotten above
        assert sum(_mib(x["memory"]) for x in limits) <= _mib(quota[namespace]["limits.memory"]), namespace
        assert sum(_cpu(x["cpu"]) for x in limits) <= _cpu(quota[namespace]["limits.cpu"]), namespace
        assert len(limits) <= int(quota[namespace]["pods"])


def test_the_streaming_installer_keeps_the_place_of_fusion_and_grafana():
    """It may run again at any time, and the quotas of laptop-cpu have no room for them."""
    script = (REPO / "scripts/k8s_install_streaming.sh").read_text()
    choice = script[script.index("overlay=laptop-cpu"):script.index('kubectl apply -k "configs/kubernetes/overlays/$overlay"')]

    def chosen(*present: str) -> str:
        fake = f'kubectl() {{ case " {" ".join(present)} " in *" $5 "*) echo "deployment.apps/$5";; esac; }}\n'
        return subprocess.run(["bash", "-euo", "pipefail", "-c", f'{fake}{choice}\necho "$overlay"'], capture_output=True, text=True, check=True).stdout.strip()

    assert chosen() == "laptop-cpu"
    assert chosen("apcl-live-fusion") == chosen("apcl-grafana") == chosen("apcl-live-fusion", "apcl-grafana") == "laptop-fusion"
