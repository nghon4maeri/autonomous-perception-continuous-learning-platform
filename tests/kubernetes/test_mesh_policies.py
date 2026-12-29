"""Static checks of the Istio ambient security config (task 3.9, configs/kubernetes/mesh).

Live behaviour (403 / reset / 200) is checked by scripts/mesh_authz_check.sh on a cluster; these
tests pin the properties that make that behaviour hold: STRICT mTLS and deny-by-default in every
APCL namespace, L7 rules only on the waypoint, the predictor reachable only through the waypoint.
"""

from __future__ import annotations

import yaml

from tests.kubernetes.test_resource_quota import K8S, S1, _kind, _overlay_docs

MESH = K8S / "mesh"
APCL_NS = {"apcl-serving", "apcl-monitoring", "apcl-training"}
WAYPOINT = "apcl-serving-waypoint"
WAYPOINT_PRINCIPAL = f"cluster.local/ns/apcl-serving/sa/{WAYPOINT}"
L7_KEYS = {"methods", "notMethods", "paths", "notPaths", "hosts", "notHosts"}


def _docs() -> list[dict]:
    return _overlay_docs(MESH)


def _policies(docs: list[dict] | None = None) -> dict[str, dict]:
    return {
        f"{p['metadata']['namespace']}/{p['metadata']['name']}": p
        for p in _kind(docs if docs is not None else _docs(), "AuthorizationPolicy")
    }


def _operations(policy: dict) -> list[dict]:
    return [
        to["operation"] for rule in policy["spec"].get("rules", []) for to in rule.get("to", [])
    ]


def _principals(rule: dict) -> set[str]:
    return {p for f in rule.get("from", []) for p in f["source"].get("principals", [])}


def test_namespaces_enrolled_in_ambient_with_waypoint_for_serving():
    ns = {
        d["metadata"]["name"]: d["metadata"]["labels"]
        for d in yaml.safe_load_all((S1 / "mesh-namespaces.yaml").read_text())
    }
    assert set(ns) == APCL_NS
    for labels in ns.values():
        assert labels["istio.io/dataplane-mode"] == "ambient"
    assert ns["apcl-serving"]["istio.io/use-waypoint"] == WAYPOINT
    kust = yaml.safe_load((S1 / "kustomization.yaml").read_text())
    assert {"path": "mesh-namespaces.yaml"} in kust["patches"]


def test_strict_mtls_in_every_apcl_namespace():
    pas = _kind(_docs(), "PeerAuthentication")
    assert {p["metadata"]["namespace"] for p in pas} == APCL_NS
    for p in pas:
        assert p["metadata"]["name"] == "default"  # namespace-wide
        assert "selector" not in p["spec"]
        assert p["spec"]["mtls"]["mode"] == "STRICT"


def test_deny_by_default_in_every_apcl_namespace():
    empty = [p for p in _policies().values() if p["spec"] == {}]
    assert {p["metadata"]["namespace"] for p in empty} == APCL_NS


def test_waypoint_gateway_and_its_resources():
    (gw,) = _kind(_docs(), "Gateway")
    assert gw["metadata"]["name"] == WAYPOINT
    assert gw["spec"]["gatewayClassName"] == "istio-waypoint"
    assert gw["metadata"]["labels"]["istio.io/waypoint-for"] == "service"
    assert gw["spec"]["listeners"] == [{"name": "mesh", "port": 15008, "protocol": "HBONE"}]
    ref = gw["spec"]["infrastructure"]["parametersRef"]
    (cm,) = _kind(_docs(), "ConfigMap")
    assert ref == {"group": "", "kind": "ConfigMap", "name": cm["metadata"]["name"]}
    (c,) = yaml.safe_load(cm["data"]["deployment"])["spec"]["template"]["spec"]["containers"]
    assert set(c["resources"]) == {"requests", "limits"}


def test_selector_policies_carry_no_l7_attributes():
    """ztunnel enforces selector policies and cannot read HTTP: an ALLOW with L7 attributes
    would deny everything, a DENY with only L7 attributes would be ignored."""
    for name, p in _policies().items():
        if "selector" in p["spec"]:
            for op in _operations(p):
                assert not (L7_KEYS & set(op)), name


def test_l7_policies_attach_to_a_service_through_target_refs():
    for name, p in _policies().items():
        if any(L7_KEYS & set(op) for op in _operations(p)):
            assert "selector" not in p["spec"], name
            for ref in p["spec"]["targetRefs"]:
                assert ref["kind"] == "Service" and ref["group"] == "", name


def test_only_gateway_camera_stream_and_loadgen_may_infer():
    p = _policies()["apcl-serving/yolo11n-predictor-l7"]
    assert p["spec"]["action"] == "ALLOW"
    assert p["spec"]["targetRefs"] == [
        {"group": "", "kind": "Service", "name": "yolo11n-predictor"}
    ]
    (rule,) = p["spec"]["rules"]
    assert _principals(rule) == {
        "cluster.local/ns/apcl-gateway/sa/apcl-gateway",
        "cluster.local/ns/apcl-serving/sa/apcl-camera-stream",
        "cluster.local/ns/apcl-serving/sa/apcl-isvc-loadgen",
    }
    allowed = {(m, path) for op in _operations(p) for m in op["methods"] for path in op["paths"]}
    assert ("POST", "/v2/models/yolo11n/infer") in allowed
    assert all(m in {"GET", "POST"} for m, _ in allowed)
    assert all("*" not in path for _, path in allowed)  # no prefix grants
    assert all(not path.startswith("/v2/repository") for _, path in allowed)


def test_triton_admin_endpoints_denied_for_everyone():
    p = _policies()["apcl-serving/yolo11n-predictor-deny-admin"]
    assert p["spec"]["action"] == "DENY"
    (rule,) = p["spec"]["rules"]
    assert "from" not in rule  # every source, including the allowed identities
    paths = {path for op in _operations(p) for path in op["paths"]}
    for prefix in ("/v2/repository", "/v2/systemsharedmemory", "/v2/cudasharedmemory"):
        assert f"{prefix}*" in paths


def test_predictor_pods_reachable_only_via_waypoint_and_metrics_only_by_prometheus():
    p = _policies()["apcl-serving/yolo11n-predictor-l4"]
    assert p["spec"]["action"] == "ALLOW"
    assert p["spec"]["selector"]["matchLabels"] == {"serving.kserve.io/inferenceservice": "yolo11n"}
    grants = {
        (
            frozenset(_principals(r)),
            frozenset(port for to in r["to"] for port in to["operation"]["ports"]),
        )
        for r in p["spec"]["rules"]
    }
    assert grants == {
        (frozenset({WAYPOINT_PRINCIPAL}), frozenset({"8080"})),
        (frozenset({"cluster.local/ns/apcl-monitoring/sa/apcl-prometheus"}), frozenset({"8002"})),
    }  # gRPC 9000 is granted to nobody
    for r in p["spec"]["rules"]:
        assert set(r) == {"from", "to"}  # no rule without a source or a port


def test_prometheus_api_only_for_keda_operator():
    p = _policies()["apcl-monitoring/apcl-prometheus"]
    assert p["spec"]["selector"]["matchLabels"] == {"app": "apcl-prometheus"}
    (rule,) = p["spec"]["rules"]
    assert _principals(rule) == {"cluster.local/ns/keda/sa/keda-operator"}
    assert _operations(p) == [{"ports": ["9090"]}]


def test_policy_principals_name_existing_service_accounts():
    """Every apcl-* principal in a policy is a ServiceAccount defined in the repo."""
    defined = {
        f"cluster.local/ns/{sa['metadata']['namespace']}/sa/{sa['metadata']['name']}"
        for root in (K8S / "serving", K8S / "monitoring", K8S / "monitors", K8S / "streaming")
        for sa in _kind(_overlay_docs(root), "ServiceAccount")
    }
    defined.add("cluster.local/ns/apcl-gateway/sa/apcl-gateway")  # configs/kubernetes/gitops/namespaces.yaml, see test_gitops.py
    defined.add(WAYPOINT_PRINCIPAL)  # created by Istio for the Gateway
    for name, p in _policies(_docs() + _overlay_docs(K8S / "streaming") + _overlay_docs(K8S / "monitors")).items():
        for rule in p["spec"].get("rules", []):
            for principal in _principals(rule):
                if "/sa/apcl-" in principal:
                    assert principal in defined, (name, principal)


def test_kfp_webhook_policy_prepared_for_s3():
    p = _policies(_overlay_docs(MESH / "training"))["apcl-training/kfp-webhook-trigger-l7"]
    (rule,) = p["spec"]["rules"]
    assert _principals(rule) == {
        "cluster.local/ns/apcl-monitoring/sa/apcl-log-monitor",
        "cluster.local/ns/apcl-monitoring/sa/apcl-alertmanager",
    }
    assert _operations(p) == [{"methods": ["POST"], "paths": ["/webhook/retrain"]}]
