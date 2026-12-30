"""The object store and MLflow in the cluster (configs/kubernetes/storage, scripts/apcl_store.sh). No cluster needed."""

import os
import re
import signal
import subprocess

import pytest
import yaml

from tests.kubernetes.test_resource_quota import K8S, _kind, _mib, _overlay_docs

REPO = K8S.parents[1]
DOCS = _overlay_docs(K8S / "storage")
SCRIPT = REPO / "scripts/apcl_store.sh"
NAMES = {"seaweedfs": 9000, "mlflow": 5000}


def compose(name: str) -> dict:
    return yaml.safe_load((REPO / f"configs/docker/{name}-compose.yml").read_text())["services"][name]


def named(kind: str, name: str) -> dict:
    (found,) = [d for d in _kind(DOCS, kind) if d["metadata"]["name"] == f"apcl-{name}"]
    return found


def container(name: str) -> dict:
    (found,) = named("Deployment", name)["spec"]["template"]["spec"]["containers"]
    return found


def options(words: list[str]) -> set[str]:
    """``--a b`` and ``--a=b`` as one text each."""
    out: list[str] = []
    for word in words:
        if out and not word.startswith("-"):
            out[-1] += f"={word}"
        else:
            out.append(word)
    return set(out)


def callers(name: str) -> set[str]:
    (rule,) = named("AuthorizationPolicy", name)["spec"]["rules"]
    assert rule["to"] == [{"operation": {"ports": [str(NAMES[name])]}}]
    (source,) = rule["from"]
    return {p.removeprefix("cluster.local/ns/") for p in source["source"]["principals"]}


def test_both_places_run_the_same_image_with_the_same_options():
    for name in NAMES:
        image, digest = compose(name)["image"].split("@")
        assert container(name)["image"] == image and container(name)["imagePullPolicy"] == "Never" and digest.startswith("sha256:")
    in_cluster = options(container("seaweedfs")["args"][0].split("weed server ")[1].split())
    with_docker = options(compose("seaweedfs")["command"][1:])
    assert in_cluster ^ with_docker == {"-s3.config=/etc/apcl-s3/s3.json", "-s3.config=/etc/apcl-s3.json"}
    in_cluster = options(container("mlflow")["args"][0].split("mlflow server ")[1].split())
    with_docker = options(compose("mlflow")["command"].split("mlflow server")[1].split())
    assert {o.split("=")[0] for o in in_cluster ^ with_docker} == {"--backend-store-uri", "--allowed-hosts"}
    env = {e["name"]: e["value"] for e in container("mlflow")["env"]}
    there = compose("mlflow")["environment"]
    assert {k for k in env if env[k] != there[k]} == {"MLFLOW_S3_ENDPOINT_URL", "MLFLOW_AUTH_CONFIG_PATH"}
    assert set(there) - set(env) == {"AWS_SECRET_ACCESS_KEY", "MLFLOW_AUTH_ADMIN_PASSWORD", "MLFLOW_FLASK_SERVER_SECRET_KEY"}  # a secret


@pytest.mark.parametrize("name", NAMES)
def test_only_one_server_opens_the_data(name, tmp_path):
    """The real command of both places with a harmless program: the second one stops, and the lock ends with the first."""
    def run(shell: str, *args: str) -> subprocess.CompletedProcess:
        shell = re.sub(r"/(data|auth)/", f"{tmp_path}/", shell).split("exec weed")[0].split("exec mlflow")[0].split('exec "$@"')[0]
        return subprocess.run(["sh", "-c", shell + "sh -c '" + (args[0] if args else "true") + "'"], capture_output=True, text=True)

    here, there = container(name)["args"][0], compose(name)["entrypoint"][2].replace("$$", "$")
    assert run(here).returncode == run(there).returncode == 0
    lock = next(tmp_path.glob(".apcl-lock"))
    held = subprocess.Popen(["flock", str(lock), "sleep", "30"], start_new_session=True)
    try:
        while subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0:
            pass
        assert [run(s).returncode for s in (here, there)] == [75, 75]
    finally:
        os.killpg(held.pid, signal.SIGKILL)
        held.wait()
    assert run(here).returncode == run(there).returncode == 0
    assert compose(name)["volumes"][-1]["target"] == ("/data" if name == "seaweedfs" else "/auth")  # where the lock is
    assert named("Deployment", name)["spec"]["strategy"] == {"type": "Recreate"}


def test_the_data_outlives_the_cluster_and_is_never_silently_empty():
    volumes = _kind(DOCS, "PersistentVolume")
    assert {v["metadata"]["name"] for v in volumes} == {"apcl-seaweedfs", "apcl-mlflow"}
    for v in volumes:
        spec = v["spec"]
        assert spec["persistentVolumeReclaimPolicy"] == "Retain" and spec["hostPath"]["type"] == "Directory"
        assert spec["hostPath"]["path"] == f"/apcl-store/{v['metadata']['name'].removeprefix('apcl-')}"
        assert spec["claimRef"] == {"namespace": "apcl-storage", "name": v["metadata"]["name"]}


def test_only_the_programs_that_need_them_get_in():
    pipeline_step = "kubeflow/sa/pipeline-runner"
    assert callers("mlflow") == {
        "apcl-monitoring/sa/apcl-drift-monitor", "apcl-monitoring/sa/apcl-retrain-trigger", "apcl-training/sa/apcl-trainer", pipeline_step,
    }  # fmt: skip
    assert callers("seaweedfs") == {
        "apcl-storage/sa/apcl-mlflow", "apcl-serving/sa/apcl-camera-stream", "apcl-monitoring/sa/apcl-log-monitor",
        "apcl-monitoring/sa/apcl-drift-monitor", "kubeflow/sa/ml-pipeline", "kubeflow/sa/ml-pipeline-ui", pipeline_step,
    }  # fmt: skip
    (nobody,) = [p for p in _kind(DOCS, "AuthorizationPolicy") if p["spec"] == {}]
    (mtls,) = _kind(DOCS, "PeerAuthentication")
    assert mtls["spec"] == {"mtls": {"mode": "STRICT"}} and "selector" not in mtls
    (space,) = _kind(DOCS, "Namespace")
    assert nobody["metadata"]["namespace"] == mtls["metadata"]["namespace"] == space["metadata"]["name"] == "apcl-storage"
    assert space["metadata"]["labels"]["istio.io/dataplane-mode"] == "ambient"


def test_every_program_that_names_them_is_let_in():
    """Their addresses in the manifests, with the account each program runs under."""
    found: dict[str, set[str]] = {n: set() for n in NAMES}
    for file in K8S.rglob("*.yaml"):
        if "crd-schemas" in file.parts or file.parent.name in ("storage", "app"):  # app: patches of Kubeflow, seen in the first test
            continue
        for doc in filter(None, yaml.safe_load_all(file.read_text())):
            text = yaml.safe_dump(doc)
            account = re.search(r"serviceAccountName: (\S+)", text)
            for name, port in NAMES.items():
                if f"http://apcl-{name}.apcl-storage.svc.cluster.local:{port}" in text:
                    found[name].add(f"{doc['metadata']['namespace']}/sa/{account[1]}")
    assert found["seaweedfs"] and found["mlflow"]
    assert all(found[n] <= callers(n) for n in NAMES), found
    pipeline = (REPO / "src/platform/training/kubeflow_pipeline.py").read_text()  # its import needs kfp
    assert 'STORAGE = "apcl-storage.svc.cluster.local"' in pipeline
    assert 'f"http://apcl-mlflow.{STORAGE}:5000", f"http://apcl-seaweedfs.{STORAGE}:9000"' in pipeline
    hosts = re.search(r"--allowed-hosts (\S+)", container("mlflow")["args"][0])[1].split(",")
    assert "apcl-mlflow.apcl-storage.svc.cluster.local:5000" in hosts


def test_nothing_points_out_of_the_cluster_any_more():
    left = [f for f in K8S.rglob("*") if f.is_file() and "host.minikube.internal" in f.read_text()]
    assert left == []


def test_pods_are_locked_down_and_fit_the_quota():
    (quota,) = _kind(DOCS, "ResourceQuota")
    pods = [named("Deployment", n)["spec"]["template"]["spec"] for n in NAMES]
    assert sum(_mib(p["containers"][0]["resources"]["limits"]["memory"]) for p in pods) == _mib(quota["spec"]["hard"]["limits.memory"])
    for p in pods:
        security = p["containers"][0]["securityContext"]
        assert p["securityContext"]["runAsNonRoot"] and p["automountServiceAccountToken"] is False
        assert security == {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True, "capabilities": {"drop": ["ALL"]}}


def test_no_secret_in_the_manifests_or_in_an_argument():
    assert not _kind(DOCS, "Secret")
    script = SCRIPT.read_text()
    assert "--from-literal" not in script and script.count("apply --server-side -f -") == 1  # client-side apply copies into an annotation
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_nothing_changes_in_a_cluster_without_istio():
    """The policies do nothing without ztunnel, and the services would be open to every pod."""
    script = SCRIPT.read_text()
    assert script.index("daemonset/ztunnel") < script.index("kubectl apply")
