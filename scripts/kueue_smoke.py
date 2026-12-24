"""Check the GPU queue on minikube with three small TrainJobs in apcl-training (nothing is trained).

``first`` and ``second`` each ask for the only GPU: Kueue must admit ``second`` only after ``first`` has finished.
``unqueued`` has no queue label: it must stay suspended and never get a pod.

    scripts/k8s_install_training.sh
    kubectl -n apcl-serving annotate isvc yolo11n serving.kserve.io/stop=true --overwrite   # frees the GPU
    python scripts/kueue_smoke.py
    kubectl -n apcl-serving annotate isvc yolo11n serving.kserve.io/stop-                   # serving again

Exit 0 when all of it holds. The objects it creates are removed at the end.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from typing import Any

NAMESPACE = "apcl-training"
QUEUE = "apcl-training-queue"
RUNTIME = "apcl-queue-smoke"
JOBS = {"queue-smoke-first": True, "queue-smoke-second": True, "queue-smoke-unqueued": False}
IMAGE = "ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18"
TIMEOUT_S = 90


def kubectl(*args: str, stdin: str | None = None) -> str:
    cmd = ["kubectl", "--context", "minikube", "-n", NAMESPACE, *args]
    # stderr is not captured: a refusal by a webhook or quota must be visible.
    return subprocess.run(cmd, input=stdin, stdout=subprocess.PIPE, text=True, check=True, timeout=60).stdout


def items(kind: str) -> list[dict[str, Any]]:
    return json.loads(kubectl("get", kind, "-o", "json"))["items"]


def runtime() -> dict[str, Any]:
    container = {
        "name": "node",
        "image": IMAGE,
        "command": ["sh", "-c", "nvidia-smi --query-gpu=name --format=csv,noheader && sleep 8"],
        "resources": {
            "requests": {"cpu": "500m", "memory": "128Mi", "nvidia.com/gpu": "1"},
            "limits": {"cpu": "500m", "memory": "128Mi", "nvidia.com/gpu": "1"},
        },
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
            "runAsNonRoot": True,
            "runAsUser": 65534,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
    }
    job = {
        "name": "node",
        "template": {
            "metadata": {"labels": {"trainer.kubeflow.org/trainjob-ancestor-step": "trainer"}},
            "spec": {"backoffLimit": 0, "template": {"spec": {"containers": [container]}}},
        },
    }
    return {
        "apiVersion": "trainer.kubeflow.org/v1alpha1",
        "kind": "TrainingRuntime",
        "metadata": {"name": RUNTIME, "namespace": NAMESPACE},
        "spec": {"mlPolicy": {"numNodes": 1}, "template": {"spec": {"replicatedJobs": [job]}}},
    }


def train_job(name: str, queued: bool) -> dict[str, Any]:
    labels = {"kueue.x-k8s.io/queue-name": QUEUE} if queued else {}
    return {
        "apiVersion": "trainer.kubeflow.org/v1alpha1",
        "kind": "TrainJob",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": labels},
        "spec": {"runtimeRef": {"kind": "TrainingRuntime", "name": RUNTIME}},
    }


def condition_time(obj: dict[str, Any], kind: str) -> datetime | None:
    """When condition ``kind`` became True, or None while it is not True."""
    for c in obj.get("status", {}).get("conditions", []):
        if c["type"] == kind and c["status"] == "True":
            return datetime.fromisoformat(c["lastTransitionTime"])
    return None


def problems(
    jobs: dict[str, dict[str, Any]],
    workloads: dict[str, dict[str, Any]],
    pods: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """What is wrong with the final state (each dict is keyed by TrainJob name)."""
    first, second, unqueued = JOBS
    out = [f"{n} did not complete" for n in (first, second) if not condition_time(jobs[n], "Complete")]
    if not out:
        finished = condition_time(workloads.get(first, {}), "Finished")
        admitted = condition_time(workloads.get(second, {}), "Admitted")
        created = datetime.fromisoformat(jobs[second]["metadata"]["creationTimestamp"])
        if finished is None or admitted is None:
            out.append("a workload has no Admitted/Finished time")
        elif not created < finished <= admitted:
            out.append(f"{second} did not wait: created {created}, admitted {admitted}, {first} finished {finished}")
    if not jobs[unqueued]["spec"].get("suspend") or pods.get(unqueued):
        out.append(f"{unqueued} was not held back")
    return out


def snapshot() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    jobs = {j["metadata"]["name"]: j for j in items("trainjobs") if j["metadata"]["name"] in JOBS}
    workloads = {
        ref["name"]: w
        for w in items("workloads.kueue.x-k8s.io")
        for ref in w["metadata"].get("ownerReferences", [])
        if ref["kind"] == "TrainJob"
    }
    pods: dict[str, list[dict[str, Any]]] = {}
    for p in items("pods"):
        name = p["metadata"].get("labels", {}).get("jobset.sigs.k8s.io/jobset-name")
        pods.setdefault(name, []).append(p)
    return jobs, workloads, pods


def main() -> int:
    objects = [runtime(), *(train_job(n, q) for n, q in JOBS.items())]
    try:
        for o in objects:
            kubectl("create", "-f", "-", stdin=json.dumps(o))
            time.sleep(1)  # distinct creation times (1 s resolution): the queue is FIFO
        deadline = time.monotonic() + TIMEOUT_S
        while time.monotonic() < deadline:
            state = snapshot()
            if all(condition_time(state[0][n], "Complete") for n, queued in JOBS.items() if queued):
                break
            time.sleep(2)
        for name, pod_list in state[2].items():
            if name in JOBS:
                phase = pod_list[0]["status"]["phase"]
                log = kubectl("logs", pod_list[0]["metadata"]["name"]) if phase == "Succeeded" else ""
                print(f"{name}: pod {phase} {log.strip()}")
        for name, w in state[1].items():
            if name in JOBS:
                print(f"{name}: admitted {condition_time(w, 'Admitted')}, finished {condition_time(w, 'Finished')}")
        found = problems(*state)
        for p in found:
            print(f"FAILED: {p}", file=sys.stderr)
        if not found:
            print("OK: one GPU job at a time, the second waited, the job without a queue never ran")
        return bool(found)
    finally:
        kubectl("delete", "trainjob", *JOBS, "--ignore-not-found")
        kubectl("delete", "trainingruntime", RUNTIME, "--ignore-not-found")


if __name__ == "__main__":
    raise SystemExit(main())
