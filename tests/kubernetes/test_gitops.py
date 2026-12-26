"""Argo CD keeps the gateway in the cluster equal to configs/kubernetes/gateway: the two folders must fit together."""

from __future__ import annotations

import re

import yaml

from tests.kubernetes.test_resource_quota import K8S, _docs, _kind, _mib, _overlay_docs
from tests.kubernetes.test_serving_manifests import _cpu

GATEWAY = K8S / "gateway"
GITOPS = K8S / "gitops"


def _deployment() -> dict:
    return _kind(_overlay_docs(GATEWAY), "Deployment")[0]


def _container() -> dict:
    return _deployment()["spec"]["template"]["spec"]["containers"][0]


def _env() -> dict:
    return {e["name"]: e["value"] for e in _container()["env"]}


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


def test_threads_equal_the_cpu_limit():
    """More threads than CPUs made the gateway more than ten times slower."""
    assert int(_env()["APCL_GATEWAY_THREADS"]) == _cpu(_container()["resources"]["limits"]["cpu"])


def test_model_folder_is_the_reported_run():
    args = dict(a.removeprefix("--").split("=", 1) for a in _container()["args"])
    assert re.fullmatch(r"/model/[0-9a-f]{32}/best\.onnx", args["onnx"])
    assert args["onnx"].split("/")[2] == args["model-version"]


def test_update_and_model_copy_fit_the_quota_together():
    limits, quota = _container()["resources"]["limits"], _quota()
    script = (K8S.parents[1] / "scripts/k8s_install_gitops.sh").read_text()
    cpu, memory = re.search(r'"limits": {"cpu": "(\w+)", "memory": "(\w+)"}', script).groups()
    assert 2 * _mib(limits["memory"]) + _mib(memory) <= _mib(quota["limits.memory"])
    assert 2 * _cpu(limits["cpu"]) + _cpu(cpu) <= _cpu(quota["limits.cpu"])
    assert int(quota["pods"]) >= 3  # the old one, the new one and the copy
    assert _deployment()["spec"]["strategy"]["rollingUpdate"] == {"maxUnavailable": 0, "maxSurge": 1}
