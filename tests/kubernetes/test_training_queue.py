"""The GPU queue: Kueue, Trainer and JobSet overlays, the laptop-s3 quota, and the smoke test's verdict."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import yaml

from scripts import kueue_smoke

K8S = Path(__file__).resolve().parents[2] / "configs/kubernetes"
S3 = K8S / "overlays/laptop-s3"
OPERATORS = ("jobset", "trainer", "kueue")


def _docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def _kustomization(name: str) -> dict:
    return yaml.safe_load((K8S / "training" / name / "kustomization.yaml").read_text())


def _patches(name: str, kind: str) -> list[dict]:
    docs = [yaml.safe_load(p["patch"]) for p in _kustomization(name)["patches"]]
    return [d for d in docs if d["kind"] == kind]


def _mib(quantity: str) -> int:
    return int(quantity[:-2]) * {"Mi": 1, "Gi": 1024}[quantity[-2:]]


def _queue() -> dict[str, str]:
    (queue,) = [d for d in _docs(S3 / "queues.yaml") if d["kind"] == "ClusterQueue"]
    (group,) = queue["spec"]["resourceGroups"]
    (flavor,) = group["flavors"]  # a second flavor would count the same RAM twice
    return {r["name"]: r["nominalQuota"] for r in flavor["resources"]}


def test_queue_admits_one_gpu_job_and_matches_the_namespace_quota():
    queue = _queue()
    hard = _docs(S3 / "quota.yaml")[0]["spec"]["hard"]
    assert queue["nvidia.com/gpu"] == hard["requests.nvidia.com/gpu"] == "1"
    assert queue["memory"] == hard["requests.memory"] == hard["limits.memory"]
    assert queue["cpu"] == hard["requests.cpu"] == hard["limits.cpu"]


def test_kueue_and_the_quota_count_the_same_amount():
    # Kueue counts requests, the quota also caps limits: where they differ, an admitted job may get no pods.
    ranges = _docs(K8S / "base/limitranges.yaml")
    (limits,) = [r for r in ranges if r["metadata"]["namespace"] == "apcl-training"]
    (container,) = limits["spec"]["limits"]
    assert container["defaultRequest"] == container["default"]
    (job,) = kueue_smoke.runtime()["spec"]["template"]["spec"]["replicatedJobs"]
    (smoke,) = job["template"]["spec"]["template"]["spec"]["containers"]
    assert smoke["resources"]["requests"] == smoke["resources"]["limits"]


def test_a_changed_kueue_config_restarts_kueue():
    (deployment,) = _patches("kueue", "Deployment")
    marker = deployment["spec"]["template"]["metadata"]["annotations"]["apcl.io/config-hash"]
    script = (K8S.parents[1] / "scripts/k8s_install_training.sh").read_text()
    assert f"s/{marker}/$config_hash/" in script


def test_training_quota_fits_the_measured_ram():
    b = yaml.safe_load((S3 / "ram-budget.yaml").read_text())
    quota = _mib(_queue()["memory"])
    assert quota + b["margin_mib"] <= b["available_mib"]
    assert quota + b["minikube_idle_mib"] + b["minikube_margin_mib"] <= b["minikube_limit_mib"]


def test_overlay_leaves_namespaces_to_laptop_s1():
    # Applying a Namespace without its mesh labels here would take apcl-* out of the mesh.
    resources = yaml.safe_load((S3 / "kustomization.yaml").read_text())["resources"]
    kinds = {d["kind"] for r in resources for d in _docs(S3 / r)}
    assert kinds == {
        "ResourceQuota", "ResourceFlavor", "ClusterQueue", "LocalQueue",
        "PersistentVolume", "PersistentVolumeClaim", "ServiceAccount", "TrainingRuntime", "AuthorizationPolicy",
    }


def test_kueue_manages_only_trainjobs_and_holds_unqueued_ones():
    (cm,) = _patches("kueue", "ConfigMap")
    config = yaml.safe_load(cm["data"]["controller_manager_config.yaml"])
    assert config["integrations"]["frameworks"] == ["trainer.kubeflow.org/trainjob"]
    assert config["manageJobsWithoutQueueName"] is True
    selector = config["managedJobsNamespaceSelector"]["matchLabels"]
    assert selector == {"kubernetes.io/metadata.name": "apcl-training"}


@pytest.mark.parametrize("prefix,kind", [("m", "Mutating"), ("v", "Validating")])
def test_kueue_does_not_intercept_core_workloads(prefix, kind):
    (patch,) = _patches("kueue", f"{kind}WebhookConfiguration")
    assert all(w["$patch"] == "delete" for w in patch["webhooks"])
    removed = {w["name"] for w in patch["webhooks"]}
    assert {f"{prefix}{k}.kb.io" for k in ("pod", "job", "deployment", "statefulset")} <= removed
    assert f"{prefix}trainjob.kb.io" not in removed


@pytest.mark.parametrize("name", OPERATORS)
def test_operators_are_pinned_and_capped(name):
    (image,) = _kustomization(name)["images"]
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", image["digest"]) and "newTag" not in image
    if name != "kueue":  # upstream already limits Kueue to 512Mi
        (deployment,) = _patches(name, "Deployment")
        (container,) = deployment["spec"]["template"]["spec"]["containers"]
        assert _mib(container["resources"]["limits"]["memory"]) <= 512


# --- scripts/kueue_smoke.py: the verdict must fail when the queue does not work


def _t(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def _done(kind: str, second: int) -> dict:
    return {"type": kind, "status": "True", "lastTransitionTime": _t(second)}


@pytest.fixture
def good_state():
    first, second, unqueued = kueue_smoke.JOBS
    jobs = {
        n: {
            "metadata": {"creationTimestamp": _t(i)},
            "spec": {"suspend": n == unqueued},
            "status": {"conditions": [] if n == unqueued else [_done("Complete", 30)]},
        }
        for i, n in enumerate(kueue_smoke.JOBS)
    }
    workloads = {
        first: {"status": {"conditions": [_done("Admitted", 1), _done("Finished", 10)]}},
        second: {"status": {"conditions": [_done("Admitted", 10), _done("Finished", 20)]}},
    }
    return jobs, workloads, {first: [{}], second: [{}]}


def test_smoke_accepts_a_working_queue(good_state):
    assert kueue_smoke.problems(*good_state) == []


def test_smoke_rejects_a_queue_that_does_not_queue(good_state):
    first, second, unqueued = kueue_smoke.JOBS
    jobs, workloads, pods = good_state

    overlap = copy.deepcopy(workloads)
    overlap[second]["status"]["conditions"][0] = _done("Admitted", 9)
    assert "did not wait" in kueue_smoke.problems(jobs, overlap, pods)[0]

    assert "no Admitted/Finished time" in kueue_smoke.problems(jobs, {}, pods)[0]

    late = copy.deepcopy(jobs)  # created after the first job ended: waiting was never tested
    late[second]["metadata"]["creationTimestamp"] = _t(11)
    assert "did not wait" in kueue_smoke.problems(late, workloads, pods)[0]

    unfinished = copy.deepcopy(jobs)
    unfinished[first]["status"]["conditions"] = []
    assert "did not complete" in kueue_smoke.problems(unfinished, workloads, pods)[0]

    assert "not held back" in kueue_smoke.problems(jobs, workloads, {**pods, unqueued: [{}]})[0]
    ran = copy.deepcopy(jobs)
    ran[unqueued]["spec"]["suspend"] = False
    assert "not held back" in kueue_smoke.problems(ran, workloads, pods)[0]
