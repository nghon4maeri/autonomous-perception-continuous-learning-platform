"""Kafka and the camera stream in the cluster (configs/kubernetes/streaming, overlays/laptop-cpu). No cluster needed."""

import re
import shutil
import subprocess

import pytest
import yaml

from src.platform.ingestion.kafka_login import ROLES, password_name
from tests.kubernetes.test_resource_quota import K8S, S1, _kind, _mib, _overlay_docs

REPO = K8S.parents[1]
INSTALL = (REPO / "scripts/k8s_install_streaming.sh").read_text()
DOCS = _overlay_docs(K8S / "streaming")


def named(kind: str, name: str) -> dict:
    (found,) = [d for d in _kind(DOCS, kind) if d["metadata"]["name"] == name]
    return found


KAFKA = named("StatefulSet", "kafka")["spec"]["template"]["spec"]
STREAM = named("Deployment", "apcl-camera-stream")["spec"]["template"]["spec"]


def test_kafka_is_open_to_other_pods_only_with_tls_and_login():
    env = {e["name"]: e.get("value") for e in KAFKA["containers"][0]["env"]}
    address = dict(x.split("://") for x in env["KAFKA_LISTENERS"].split(","))
    protocol = dict(x.split(":") for x in env["KAFKA_LISTENER_SECURITY_PROTOCOL_MAP"].split(","))
    assert address.keys() == protocol.keys()
    for name in address:
        assert protocol[name] == ("SASL_PLAINTEXT" if address[name].startswith("127.0.0.1:") else "SASL_SSL")
    assert [p["port"] for p in named("Service", "kafka")["spec"]["ports"]] == [9093]


def test_only_the_programs_that_use_kafka_may_connect_to_it():
    assert named("PeerAuthentication", "default")["spec"]["mtls"]["mode"] == "STRICT"
    assert named("AuthorizationPolicy", "allow-nothing")["spec"] == {}
    (rule,) = named("AuthorizationPolicy", "kafka-clients")["spec"]["rules"]
    assert rule["from"] == [{"source": {"principals": [
        "cluster.local/ns/apcl-gateway/sa/apcl-gateway", "cluster.local/ns/apcl-serving/sa/apcl-camera-stream",
        "cluster.local/ns/apcl-serving/sa/apcl-live-fusion", "cluster.local/ns/apcl-monitoring/sa/apcl-log-monitor",
    ]}}]
    assert rule["to"] == [{"operation": {"ports": ["9093"]}}]
    assert STREAM["serviceAccountName"] == "apcl-camera-stream"


def test_prometheus_may_and_does_read_the_camera_stream():
    (rule,) = named("AuthorizationPolicy", "apcl-camera-stream")["spec"]["rules"]
    (port,) = STREAM["containers"][0]["ports"]
    assert rule["to"] == [{"operation": {"ports": [str(port["containerPort"])]}}] and port["name"] == "metrics"
    config = next(c for c in _kind(_overlay_docs(K8S / "monitoring"), "ConfigMap") if "prometheus.yml" in c["data"])
    assert "regex: apcl-camera-stream;metrics" in config["data"]["prometheus.yml"]


def test_certificate_names_the_address_that_clients_use():
    (address,) = [a.split("=")[1] for a in STREAM["containers"][0]["args"] if a.startswith("--bootstrap=")]
    assert named("Certificate", "kafka")["spec"]["dnsNames"] == [address.split(":")[0]]


def test_camera_stream_runs_the_program_with_the_model_of_the_gateway():
    args = STREAM["containers"][0]["args"]
    gateway = (K8S / "gateway/gateway.yaml").read_text()
    (version,) = [a for a in args if a.startswith("--model-version=")]
    assert version in gateway
    assert (REPO / STREAM["containers"][0]["command"][1]).is_file()


def test_install_script_sets_every_user_and_the_same_image():
    roles = re.search(r"^ROLES=\((.*)\)$", INSTALL, re.M)[1].split()
    assert set(roles) == set(ROLES) and all(password_name(r) == f"APCL_KAFKA_{r.upper()}_PASSWORD" for r in roles)
    assert f"KAFKA_IMAGE={KAFKA['containers'][0]['image']} " in INSTALL


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")
def test_laptop_cpu_needs_no_gpu_and_no_more_memory_than_the_gpu_slice():
    out = subprocess.run(["kubectl", "kustomize", str(K8S / "overlays/laptop-cpu")], capture_output=True, text=True, check=True, timeout=60)
    docs = [d for d in yaml.safe_load_all(out.stdout) if d]

    def memory(quotas):
        return sum(_mib(q["spec"]["hard"]["limits.memory"]) for q in quotas)

    assert memory(_kind(docs, "ResourceQuota")) <= memory(_kind(_overlay_docs(S1), "ResourceQuota"))
    model = _kind(docs, "InferenceService")[0]["spec"]["predictor"]["model"]
    assert "nvidia.com/gpu" not in model["resources"]["limits"]
    assert {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"} in model["env"]
    # all copies that the scaling allows and the waypoint (256Mi, 1 CPU) have a place in the namespace
    stream = STREAM["containers"][0]["resources"]["limits"]
    copies = named("ScaledObject", "apcl-camera-stream")["spec"]["maxReplicaCount"]
    detectors = _kind(docs, "InferenceService")[0]["spec"]["predictor"]["maxReplicas"]
    assert copies > 1 and detectors > 1
    (serving,) = [q for q in _kind(docs, "ResourceQuota") if q["metadata"]["namespace"] == "apcl-serving"]
    hard, one = serving["spec"]["hard"], model["resources"]["limits"]
    assert detectors * _mib(one["memory"]) + 256 + copies * _mib(stream["memory"]) <= _mib(hard["limits.memory"])
    assert detectors * int(one["cpu"]) + 1 + copies * int(stream["cpu"]) <= int(hard["limits.cpu"])


def test_camera_stream_scales_by_its_own_pictures():
    scaling = named("ScaledObject", "apcl-camera-stream")["spec"]
    assert scaling["scaleTargetRef"]["name"] == "apcl-camera-stream"
    (trigger,) = scaling["triggers"]
    assert 'apcl_camera_pictures_total{job="camera-stream"}' in trigger["metadata"]["query"]
    assert "replicas" not in named("Deployment", "apcl-camera-stream")["spec"]  # an apply would undo the scaling
