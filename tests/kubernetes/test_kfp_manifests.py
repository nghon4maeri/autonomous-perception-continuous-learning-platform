"""KFP overlay (configs/kubernetes/kfp): one object store, digest pins, no secret in the repo.

The upstream manifests are downloaded at install time, so these checks read the patches only;
``scripts/validate_k8s.sh`` renders and validates the full result.
"""

from __future__ import annotations

import re

import yaml

from tests.kubernetes.test_resource_quota import K8S, _docs, _kind

KFP = K8S / "kfp"
STORE = "apcl-seaweedfs.apcl-storage.svc.cluster.local:9000"
SCRIPT = (K8S.parents[1] / "scripts/k8s_install_kfp.sh").read_text()


def _app() -> dict:
    return yaml.safe_load((KFP / "app/kustomization.yaml").read_text())


def _patch(name: str) -> dict:
    """The strategic-merge patch of object ``name``."""
    docs = [yaml.safe_load(p["patch"]) for p in _app()["patches"] if "target" not in p]
    (doc,) = [d for d in docs if d["metadata"]["name"] == name]
    return doc


def _env(deployment: str) -> dict[str, dict]:
    (container,) = _patch(deployment)["spec"]["template"]["spec"]["containers"]
    return {e["name"]: e for e in container["env"]}


def test_every_part_of_kfp_uses_the_apcl_object_store():
    guards = _docs(KFP / "app/namespace-guards.yaml")
    (endpoint,) = _kind(guards, "ConfigMap")
    assert endpoint["data"]["endpoint"] == STORE
    (copy,) = _app()["replacements"]  # ... into Argo's config
    assert copy["source"] == {
        "kind": "ConfigMap",
        "name": endpoint["metadata"]["name"],
        "fieldPath": "data.endpoint",
    }
    (target,) = copy["targets"]
    assert target["select"]["name"] == "workflow-controller-configmap"
    assert target["fieldPaths"] == ["data.artifactRepository"]
    launcher = _patch("kfp-launcher")["data"]
    assert launcher["defaultPipelineRoot"].startswith("minio://mlpipeline/")
    store = yaml.safe_load(launcher["providers"])["minio"]["default"]
    assert store["endpoint"] == STORE and store["credentials"]["fromEnv"] is False
    host = STORE.split(":")[0]
    assert _env("ml-pipeline")["OBJECTSTORECONFIG_HOST"]["value"] == host
    ui = _env("ml-pipeline-ui")
    assert ui["MINIO_HOST"]["value"] == host and ui["MINIO_NAMESPACE"]["value"] == ""
    bundled = re.compile(_app()["patches"][0]["target"]["name"])
    for name in ("seaweedfs", "seaweedfs-pvc", "mlpipeline-minio-artifact", "mysql-secret"):
        assert bundled.fullmatch(name), name
    for kept in ("ml-pipeline", "ml-pipeline-ui", "mysql", "metadata-grpc-deployment"):
        assert not bundled.fullmatch(kept), kept


def test_images_are_pinned_by_digest():
    digest = re.compile(r"sha256:[0-9a-f]{64}")
    images = {i["name"].rsplit("/", 1)[1]: i for i in _app()["images"]}
    assert set(images) == {
        "kfp-api-server",
        "kfp-persistence-agent",
        "kfp-scheduled-workflow-controller",
        "kfp-frontend",
        "kfp-metadata-envoy",
        "ml_metadata_store_server",
        "workflow-controller",
    }  # upstream already pins mysql and alpine
    assert all(digest.fullmatch(i["digest"]) and "newTag" not in i for i in images.values())
    api = _env("ml-pipeline")
    version = re.search(r"^KFP_VERSION=(\S+)$", SCRIPT, re.M)[1]
    for name in ("V2_DRIVER_IMAGE", "V2_LAUNCHER_IMAGE"):
        assert re.fullmatch(rf"\S+:{version}@{digest.pattern}", api[name]["value"]), name
    argo = _patch("workflow-controller")["spec"]["template"]["spec"]["containers"][0]["args"]
    assert digest.search(argo[argo.index("--executor-image") + 1])
    assert re.search(r"^KFP_COMMIT=[0-9a-f]{40}$", SCRIPT, re.M)


def test_no_secret_value_and_no_empty_mysql_password():
    text = "".join(p.read_text() for p in KFP.rglob("*.yaml"))
    assert "kind: Secret" not in text and "stringData" not in text
    env = _env("mysql")
    assert env["MYSQL_ALLOW_EMPTY_PASSWORD"]["$patch"] == "delete"
    assert env["MYSQL_ROOT_PASSWORD"]["valueFrom"]["secretKeyRef"]["name"] == "mysql-secret"
    # the script passes both values through stdin, never as an argument
    assert "--from-literal" not in SCRIPT


def test_pods_that_read_the_s3_key_restart_when_it_changes():
    marker = "set-by-install-script"
    readers = {
        p["metadata"]["name"]
        for p in (yaml.safe_load(x["patch"]) for x in _app()["patches"] if "target" not in x)
        if marker in str(p["spec"]["template"].get("metadata") if p["kind"] == "Deployment" else "")
    }
    assert readers == {"ml-pipeline", "ml-pipeline-ui"}
    assert f"s/{marker}/$key_hash/" in SCRIPT


def test_only_the_kubeflow_namespace_reaches_kfp():
    (policy,) = _kind(_docs(KFP / "app/namespace-guards.yaml"), "AuthorizationPolicy")
    assert policy["metadata"]["namespace"] == "kubeflow" and "selector" not in policy["spec"]
    assert policy["spec"]["action"] == "ALLOW"
    assert policy["spec"]["rules"] == [{"from": [{"source": {"namespaces": ["kubeflow"]}}]}]
    (peer,) = _kind(_docs(KFP / "app/namespace-guards.yaml"), "PeerAuthentication")
    assert peer["spec"] == {"mtls": {"mode": "STRICT"}}
    cluster = (KFP / "cluster/kustomization.yaml").read_text()
    assert "istio.io~1dataplane-mode, value: ambient" in cluster  # the policy needs ztunnel
