"""Task 3.8: yolo11n InferenceService (KServe Standard + KEDA, Triton) and S1 Prometheus.

Pure YAML/JSON checks (no cluster): GPU requests = limits = 1, pinned images, namespaced RBAC,
quota fit of the pods the slice actually runs, vendored CRD schemas match their provenance.
"""

from __future__ import annotations

import hashlib
import re

import pytest
import yaml

from tests.kubernetes.test_resource_quota import K8S, S1, _kind, _mib, _overlay_docs

SERVING = K8S / "serving"
MONITORING = K8S / "monitoring"
MESH = K8S / "mesh"
SCHEMAS = K8S / "crd-schemas"
CORE_GROUPS = {"", "v1", "apps", "batch", "rbac.authorization.k8s.io", "policy"}
_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def _cpu(q: str) -> float:
    return float(q[:-1]) / 1000 if str(q).endswith("m") else float(q)


def _isvc() -> dict:
    return _kind(_overlay_docs(SERVING), "InferenceService")[0]


def _quota(ns: str) -> dict:
    return next(
        q for q in _kind(_overlay_docs(S1), "ResourceQuota") if q["metadata"]["namespace"] == ns
    )["spec"]["hard"]


def test_isvc_gpu_requests_equal_limits_one():
    res = _isvc()["spec"]["predictor"]["model"]["resources"]
    assert res["requests"]["nvidia.com/gpu"] == res["limits"]["nvidia.com/gpu"] == "1"
    assert res["requests"]["memory"] == res["limits"]["memory"]
    assert res["requests"]["cpu"] == res["limits"]["cpu"]


def test_isvc_standard_keda_and_single_gpu_rollout():
    isvc = _isvc()
    ann, pred = isvc["metadata"]["annotations"], isvc["spec"]["predictor"]
    assert ann["serving.kserve.io/deploymentMode"] == "Standard"
    assert ann["serving.kserve.io/autoscalerClass"] == "keda"
    # one GPU in the quota: no surge pod, never more replicas than GPUs
    assert pred["deploymentStrategy"]["type"] == "Recreate"
    assert (
        1
        <= pred["minReplicas"]
        <= pred["maxReplicas"]
        <= int(_quota("apcl-serving")["requests.nvidia.com/gpu"])
    )
    (metric,) = pred["autoScaling"]["metrics"]
    ext = metric["external"]
    assert metric["type"] == "External" and ext["metric"]["backend"] == "prometheus"
    assert "nv_inference_request_success" in ext["metric"]["query"]
    assert ext["metric"]["serverAddress"].startswith("http://apcl-prometheus.apcl-monitoring.svc")
    # 70% of the measured 1-replica throughput through the waypoint (see header), rounded down
    assert float(ext["target"]["value"]) == int(0.7 * 145.32) == 101


def test_isvc_probes_use_kserve_v2_health():
    model = _isvc()["spec"]["predictor"]["model"]
    assert model["livenessProbe"]["httpGet"]["path"] == "/v2/health/live"
    assert model["readinessProbe"]["httpGet"]["path"] == "/v2/health/ready"
    assert model["startupProbe"]["httpGet"]["path"] == "/v2/health/ready"


def test_isvc_runtime_and_model_repo_are_consistent():
    docs = _overlay_docs(SERVING)
    rt = _kind(docs, "ServingRuntime")[0]
    model = _isvc()["spec"]["predictor"]["model"]
    assert model["runtime"] == rt["metadata"]["name"]
    assert model["modelFormat"]["name"] in {f["name"] for f in rt["spec"]["supportedModelFormats"]}
    pvc = _kind(docs, "PersistentVolumeClaim")[0]["metadata"]["name"]
    assert model["storageUri"].startswith(f"pvc://{pvc}/")
    cfg = (SERVING / "model-repo/yolo11n/config.pbtxt").read_text()
    assert 'platform: "onnxruntime_onnx"' in cfg and "KIND_GPU" in cfg
    assert "max_batch_size: 0" in cfg  # the exported ONNX has a static batch of 1


@pytest.mark.parametrize("root", [SERVING, MONITORING], ids=["serving", "monitoring"])
def test_all_images_pinned_by_tag_and_digest(root):
    for d in _overlay_docs(root):
        spec = d.get("spec", {})
        pod = spec.get("template", {}).get("spec", spec)
        for c in pod.get("containers", []):
            assert ":" in c["image"].split("@")[0] and _DIGEST.search(c["image"]), c["image"]


def test_benchmark_job_runs_as_its_mesh_identity():
    """The loadgen Job runs as apcl-isvc-loadgen, which the predictor's L7 policy admits."""
    from scripts.benchmark_isvc import LOADGEN_SA, loadgen_job

    pod = loadgen_job("x", [], 60)["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == LOADGEN_SA
    names = {sa["metadata"]["name"] for sa in _kind(_overlay_docs(SERVING), "ServiceAccount")}
    assert LOADGEN_SA in names


def test_benchmark_job_images_pinned():
    from scripts import benchmark_isvc as b

    for img in (b.HELPER_IMAGE, b.PYTHON_IMAGE):
        assert _DIGEST.search(img), img


def test_containers_non_root_without_privilege_escalation():
    rt = _kind(_overlay_docs(SERVING), "ServingRuntime")[0]["spec"]["containers"][0]
    assert rt["securityContext"]["runAsNonRoot"] is True
    assert rt["securityContext"]["allowPrivilegeEscalation"] is False
    dep = _kind(_overlay_docs(MONITORING), "Deployment")[0]["spec"]["template"]["spec"]
    assert dep["securityContext"]["runAsNonRoot"] is True
    for c in dep["containers"]:
        assert c["securityContext"]["allowPrivilegeEscalation"] is False
        assert c["securityContext"]["readOnlyRootFilesystem"] is True


def test_rbac_is_namespaced_only():
    for root in (SERVING, MONITORING):
        docs = _overlay_docs(root)
        assert not _kind(docs, "ClusterRole") and not _kind(docs, "ClusterRoleBinding")
    roles = _kind(_overlay_docs(MONITORING), "Role")
    assert [r["metadata"]["namespace"] for r in roles] == ["apcl-serving", "apcl-monitoring"]
    for role in roles:
        assert role["rules"] == [
            {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list", "watch"]}
        ]
    for sa in _kind(_overlay_docs(SERVING), "ServiceAccount"):
        assert sa["automountServiceAccountToken"] is False, sa["metadata"]["name"]


def _waypoint_limits() -> dict:
    (cm,) = _kind(_overlay_docs(MESH), "ConfigMap")
    dep = yaml.safe_load(cm["data"]["deployment"])
    (c,) = dep["spec"]["template"]["spec"]["containers"]
    assert c["name"] == "istio-proxy"
    return c["resources"]["limits"]


def test_s1_pods_fit_the_quotas():
    """predictor + waypoint + benchmark Job / model-loader helper in apcl-serving;
    Prometheus in monitoring."""
    from scripts.benchmark_isvc import helper_pod_manifest, loadgen_job

    pred = _isvc()["spec"]["predictor"]["model"]["resources"]["limits"]
    way = _waypoint_limits()
    job = loadgen_job("x", [], 60)["spec"]["template"]["spec"]["containers"][0]
    helper = helper_pod_manifest()["spec"]["containers"][0]
    serving = _quota("apcl-serving")
    # Predictor 2 CPU/2Gi + waypoint 1 CPU/256Mi + loadgen (default --cpu 1)/256Mi is exactly
    # the quota: with the mesh, --cpu 2 (used in task 3.8 before the waypoint) no longer fits.
    # benchmark_isvc.py never runs the loader and the Job together (load-* deletes the loader
    # before `run`), so the co-resident sets are predictor+waypoint+Job and +loader.
    for extra in (job, helper):
        lim = extra["resources"]["limits"]
        mem = _mib(pred["memory"]) + _mib(way["memory"]) + _mib(lim["memory"])
        cpu = float(pred["cpu"]) + _cpu(way["cpu"]) + _cpu(lim["cpu"])
        assert mem <= _mib(serving["limits.memory"])
        assert cpu <= float(serving["limits.cpu"])
    max_replicas = int(_isvc()["spec"]["predictor"]["maxReplicas"])
    assert max_replicas + 3 <= int(serving["pods"])  # + waypoint + loadgen Job + loader
    prom = _kind(_overlay_docs(MONITORING), "Deployment")[0]["spec"]["template"]["spec"][
        "containers"
    ][0]
    mon = _quota("apcl-monitoring")
    assert _mib(prom["resources"]["limits"]["memory"]) <= _mib(mon["limits.memory"])
    assert int(mon["pods"]) >= 1


def test_vendored_crd_schemas_match_provenance():
    src = yaml.safe_load((SCHEMAS / "SOURCES.yaml").read_text())
    files = {str(p.relative_to(SCHEMAS)) for p in SCHEMAS.rglob("*.json")}
    assert files == set(src["schemas"])
    for name, digest in src["schemas"].items():
        assert hashlib.sha256((SCHEMAS / name).read_bytes()).hexdigest() == digest, name


def test_every_non_core_kind_has_a_schema():
    for root in (K8S / "base", S1, K8S / "overlays/laptop-s3", SERVING, MONITORING, MESH, K8S / "retraining"):
        for d in _overlay_docs(root):
            group, _, version = d["apiVersion"].rpartition("/")
            if group in CORE_GROUPS:
                continue
            assert (SCHEMAS / group / f"{d['kind'].lower()}_{version}.json").is_file(), d["kind"]


def test_gen_crd_schemas_strict_conversion():
    from scripts.gen_crd_schemas import crd_schemas, to_strict

    s = to_strict(
        {
            "type": "object",
            "properties": {
                "a": {"format": "int-or-string"},
                "b": {"type": "object", "properties": {"c": {}}},
                "open": {
                    "type": "object",
                    "x-kubernetes-preserve-unknown-fields": True,
                    "properties": {"d": {}},
                },
                "m": {"type": "object", "additionalProperties": {"type": "string"}},
            },
        }
    )
    assert (
        s["additionalProperties"] is False and s["properties"]["b"]["additionalProperties"] is False
    )
    assert s["properties"]["a"] == {"oneOf": [{"type": "string"}, {"type": "integer"}]}
    assert "additionalProperties" not in s["properties"]["open"]
    assert s["properties"]["m"]["additionalProperties"] == {"type": "string"}
    crd = {
        "kind": "CustomResourceDefinition",
        "spec": {
            "group": "g.io",
            "names": {"kind": "Foo"},
            "versions": [
                {"name": "v1", "served": True, "schema": {"openAPIV3Schema": {"type": "object"}}},
                {"name": "v0", "served": False, "schema": {"openAPIV3Schema": {}}},
            ],
        },
    }
    out = crd_schemas([crd], {"Foo"})
    assert list(out) == ["g.io/foo_v1.json"]
    # root keeps apiVersion/kind/metadata even when the CRD (Istio) declares only spec/status
    assert {"apiVersion", "kind", "metadata"} <= set(out["g.io/foo_v1.json"]["properties"])
    crd["spec"]["versions"][1]["served"] = True
    assert list(crd_schemas([crd], {"Foo"}, {"g.io/v0"})) == ["g.io/foo_v0.json"]
    assert len(crd_schemas([crd], {"Foo"})) == 2


def test_latency_spike_yaml_has_isvc_profile_with_sources():
    text = (K8S.parents[0] / "monitoring/latency_spike.yaml").read_text()
    prof = yaml.safe_load(text)["deployments"]["isvc-gpu"]
    assert prof["latency_floor_ms"] > 0 and prof["mad_k"] > 0
    assert re.search(r"8b7f1ac964934d92a9e5800c447363e8", text)  # p99 run cited next to the floor


def test_triton_runtime_uses_local_onnxruntime_only_build():
    """The runtime image is the compose.py onnxruntime-only build:
    built locally in minikube's Docker, so it must never be pulled (no registry runs)."""
    rt = _kind(_overlay_docs(SERVING), "ServingRuntime")[0]
    c = rt["spec"]["containers"][0]
    assert c["image"].startswith("localhost:5001/apcl/tritonserver-onnxruntime:26.11@sha256:")
    assert c["imagePullPolicy"] == "Never"
