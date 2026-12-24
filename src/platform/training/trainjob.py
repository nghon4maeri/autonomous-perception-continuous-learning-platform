"""Build the TrainJob of a detection training (Kubeflow Trainer v2, runtime ``yolo-detection``).

The runtime (configs/kubernetes/overlays/laptop-s3/runtime-yolo.yaml) holds the pod: resources, volumes, security. The
TrainJob only says which image, which arguments and which queue. Pure functions: no cluster access here.
"""

from __future__ import annotations

import re
from typing import Any

NAMESPACE = "apcl-training"
QUEUE = "apcl-training-queue"
RUNTIME = "yolo-detection"
QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
# The Trainer names the JobSet, its Jobs and the pods after the TrainJob; longer names would be refused there.
_NAME = re.compile(r"[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?")


def trainjob_name(pipeline: str, seed: int) -> str:
    """Name of a training of a pipeline run. The pipeline creates it, the laptop deletes it."""
    return f"{pipeline}-s{seed}"


def detection_args(
    model: str, epochs: int, seed: int, experiment: str, tags: dict[str, str] | None = None,
    *, flywheel: tuple[str, str] | None = None,
) -> list[str]:
    """Arguments of ``scripts/train_detection.py`` inside the pod. ``flywheel``: run id and sha256 of a manifest.

    ``--no-cache`` and two loader workers: the disk cache (~9.8 GB) and more workers do not fit the laptop.
    """
    args = ["--models", model, "--weights-dir", "/apcl-data/weights", "--yolo-out", "/work/yolo_3dop"]
    args += ["--epochs", str(epochs), "--seed", str(seed), "--workers", "2", "--no-cache"]
    args += ["--experiment", experiment]
    if flywheel:
        args += ["--flywheel-run", flywheel[0], "--flywheel-sha256", flywheel[1]]
    for key, value in (tags or {}).items():
        args += ["--tag", f"{key}={value}"]
    return args


def build_trainjob(
    name: str, image: str, args: list[str] | None = None, *, runtime: str = RUNTIME, deadline_s: int = 3600
) -> dict[str, Any]:
    """A TrainJob waiting in the GPU queue. ``deadline_s`` stops a hung run, which would hold the queue."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"TrainJob name must be a DNS label of at most 40 characters, got {name!r}")
    if ":" not in image.rsplit("/", 1)[-1] and "@sha256:" not in image:
        raise ValueError(f"image needs an explicit tag or digest, got {image!r}")
    return {
        "apiVersion": "trainer.kubeflow.org/v1alpha1",
        "kind": "TrainJob",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": {QUEUE_LABEL: QUEUE}},
        "spec": {
            "activeDeadlineSeconds": deadline_s,
            "runtimeRef": {"kind": "TrainingRuntime", "name": runtime},
            "trainer": {"image": image} | ({"args": args} if args else {}),
        },
    }


def outcome(trainjob: dict[str, Any]) -> str | None:
    """``"Complete"`` or ``"Failed"`` once the TrainJob has ended, else None."""
    for c in trainjob.get("status", {}).get("conditions", []):
        if c["type"] in ("Complete", "Failed") and c["status"] == "True":
            return c["type"]
    return None
