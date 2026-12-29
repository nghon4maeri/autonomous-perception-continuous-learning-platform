"""Argo CD keeps the gateway in the cluster equal to configs/kubernetes/gateway: the two folders must fit together."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from tests.kubernetes.test_resource_quota import K8S, _docs, _kind, _mib, _overlay_docs
from tests.kubernetes.test_serving_manifests import _cpu

GATEWAY = K8S / "gateway"
GITOPS = K8S / "gitops"


def _deployment() -> dict:
    return _kind(_overlay_docs(GATEWAY), "Deployment")[0]


def _container() -> dict:
    return _deployment()["spec"]["template"]["spec"]["containers"][0]


def _quota() -> dict:
    return _kind(_docs(GITOPS / "namespaces.yaml"), "ResourceQuota")[0]["spec"]["hard"]


def _argocd_cm() -> dict:
    patches = yaml.safe_load((GITOPS / "argocd/kustomization.yaml").read_text())["patches"]
    docs = [yaml.safe_load(p["patch"].replace("$patch: delete", "")) for p in patches]
    return next(d for d in docs if d["metadata"]["name"] == "argocd-cm")["data"]


def test_argo_cd_may_make_every_kind_in_the_gateway_folder():
    """It leaves out a kind that is not in its list without an error."""
    project = _kind(_docs(GITOPS / "application.yaml"), "AppProject")[0]["spec"]
    allowed = {(r["group"], r["kind"]) for r in project["namespaceResourceWhitelist"]}
    seen = {(g, k) for r in yaml.safe_load(_argocd_cm()["resource.inclusions"]) for g in r["apiGroups"] for k in r["kinds"]}
    rules = _kind(_docs(GITOPS / "gateway-access.yaml"), "Role")[0]["rules"]
    writable = {(g, r) for rule in rules if "patch" in rule["verbs"] for g in rule["apiGroups"] for r in rule["resources"]}
    for d in _overlay_docs(GATEWAY):
        group = d["apiVersion"].rpartition("/")[0]
        assert (group, d["kind"]) in allowed & seen
        assert (group, d["kind"].lower() + "s") in writable
    assert not project["clusterResourceWhitelist"]


def test_argo_cd_has_no_right_to_secrets_or_to_the_whole_cluster():
    rules = _kind(_docs(GITOPS / "gateway-access.yaml"), "Role")[0]["rules"]
    resources = {r for rule in rules for r in rule["resources"]}
    assert not resources & {"*", "secrets", "pods/exec"}
    assert not [d for name in ("namespaces", "gateway-access", "application") for d in _docs(GITOPS / f"{name}.yaml")
                if d["kind"].startswith("Cluster")]
    bindings = _kind(_docs(GITOPS / "gateway-access.yaml"), "RoleBinding")
    assert [b["roleRef"]["kind"] for b in bindings] == ["Role"]


def test_application_points_at_the_gateway_folder_of_an_allowed_repository():
    docs = _docs(GITOPS / "application.yaml")
    app, project = _kind(docs, "Application")[0]["spec"], _kind(docs, "AppProject")[0]["spec"]
    assert K8S.parents[1] / app["source"]["path"] == GATEWAY
    assert app["source"]["repoURL"] in project["sourceRepos"]
    assert app["destination"] in project["destinations"]
    assert app["destination"]["namespace"] == yaml.safe_load((GATEWAY / "kustomization.yaml").read_text())["namespace"]


def test_images_are_pinned_by_digest():
    for folder in (GATEWAY, GITOPS / "argocd"):
        for image in yaml.safe_load((folder / "kustomization.yaml").read_text())["images"]:
            assert re.fullmatch(r"sha256:[0-9a-f]{64}", image["digest"]) and set(image["digest"][7:]) != {"0"}
    # kustomize finds the image by its name
    assert _container()["image"] == yaml.safe_load((GATEWAY / "kustomization.yaml").read_text())["images"][0]["name"]


def test_gateway_uses_the_detector_and_kafka_of_the_camera_stream():
    def args(container: dict) -> dict:
        return dict(a.removeprefix("--").split("=", 1) for a in container["args"])

    stream = next(d for d in _overlay_docs(K8S / "streaming") if d["kind"] == "Deployment")
    theirs, ours = args(stream["spec"]["template"]["spec"]["containers"][0]), args(_container())
    for name in ("isvc-url", "model", "model-version", "bootstrap"):
        assert ours[name] == theirs[name]


def test_gateway_accepts_its_arguments():
    from scripts import serve_gateway

    source = Path(serve_gateway.__file__).read_text()
    for arg in _container()["args"]:
        assert f'"{arg.split("=")[0]}"' in source


def test_install_script_makes_what_the_gateway_mounts_and_reads():
    script = (K8S.parents[1] / "scripts/k8s_install_gitops.sh").read_text()
    spec = _deployment()["spec"]["template"]["spec"]
    secrets = {v["secret"]["secretName"] for v in spec["volumes"] if "secret" in v}
    secrets |= {e["valueFrom"]["secretKeyRef"]["name"] for e in _container()["env"] if "valueFrom" in e}
    assert secrets == {"apcl-gateway-token", "apcl-gateway-kafka"}
    for name in secrets:
        assert f"create secret generic {name}" in script
    for name in (v["configMap"]["name"] for v in spec["volumes"] if "configMap" in v):
        assert f"create configmap {name}" in script


def test_only_the_gateway_account_is_let_in():
    """The pod runs as the account that the detector and Kafka know, in a namespace of the mesh."""
    docs = _docs(GITOPS / "namespaces.yaml")
    (account,) = _kind(docs, "ServiceAccount")
    name = account["metadata"]
    assert _deployment()["spec"]["template"]["spec"]["serviceAccountName"] == name["name"]
    namespace = next(d for d in _kind(docs, "Namespace") if d["metadata"]["name"] == name["namespace"])
    assert namespace["metadata"]["labels"]["istio.io/dataplane-mode"] == "ambient"
    principal = f"cluster.local/ns/{name['namespace']}/sa/{name['name']}"
    for file in ("mesh/authz-serving.yaml", "streaming/authz.yaml"):
        assert principal in (K8S / file).read_text()


def test_prometheus_may_and_does_read_the_gateway():
    docs = _overlay_docs(K8S / "mesh/gateway")
    assert _kind(docs, "PeerAuthentication")[0]["spec"]["mtls"]["mode"] == "STRICT"
    closed, rule = sorted(_kind(docs, "AuthorizationPolicy"), key=lambda p: len(p["spec"]))
    assert closed["spec"] == {}
    (allowed,) = rule["spec"]["rules"]
    assert allowed["from"] == [{"source": {"principals": ["cluster.local/ns/apcl-monitoring/sa/apcl-prometheus"]}}]
    assert allowed["to"] == [{"operation": {"ports": [str(_container()["ports"][0]["containerPort"])]}}]
    assert rule["spec"]["selector"]["matchLabels"] == _deployment()["spec"]["selector"]["matchLabels"]
    config = next(d for d in _overlay_docs(K8S / "monitoring") if d["metadata"]["name"] == "apcl-prometheus-config")
    job = next(j for j in yaml.safe_load(config["data"]["prometheus.yml"])["scrape_configs"] if j["job_name"] == "gateway")
    service = _kind(_overlay_docs(GATEWAY), "Service")[0]
    namespace = yaml.safe_load((GATEWAY / "kustomization.yaml").read_text())["namespace"]
    host = f"{service['metadata']['name']}.{namespace}.svc.cluster.local"
    assert job["static_configs"] == [{"targets": [f"{host}:{service['spec']['ports'][0]['port']}"]}]


def test_an_update_fits_the_quota():
    limits, quota = _container()["resources"]["limits"], _quota()
    assert 2 * _mib(limits["memory"]) <= _mib(quota["limits.memory"])
    assert 2 * _cpu(limits["cpu"]) <= _cpu(quota["limits.cpu"])
    assert int(quota["pods"]) >= 2  # the old one and the new one
    assert _deployment()["spec"]["strategy"]["rollingUpdate"] == {"maxUnavailable": 0, "maxSurge": 1}
