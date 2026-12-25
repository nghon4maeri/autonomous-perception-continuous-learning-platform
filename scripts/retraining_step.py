#!/usr/bin/env python
"""One step of the retraining pipeline, run in the training image by Kubeflow Pipelines
(src/platform/training/kubeflow_pipeline.py): select, label, train or gate.

A step hands MLflow run ids to the next one through small files whose paths KFP chooses (--*-out). Everything larger is
an MLflow artifact. Any error ends the step with a traceback in its log, and KFP then skips the steps behind it.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402

from src.platform.tracking.mlflow_helpers import resolve_tracking_uri  # noqa: E402
from src.platform.training.trainjob import (  # noqa: E402
    NAMESPACE,
    build_trainjob,
    detection_args,
    outcome,
    trainjob_name,
)

SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")
TRAINJOBS = f"/apis/trainer.kubeflow.org/v1alpha1/namespaces/{NAMESPACE}/trainjobs"
POLL_S = 10.0
QUEUE_S = 900  # time a job may wait for the GPU on top of its own deadline
MAX_FAILED_CALLS = 30  # 5 minutes without an answer
RESULT = "result: "  # start of the log line that scripts/run_retraining.py looks for


def kube_api(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call the Kubernetes API as the service account of the pod."""
    host, port = os.environ["KUBERNETES_SERVICE_HOST"], os.environ["KUBERNETES_SERVICE_PORT_HTTPS"]
    request = urllib.request.Request(
        f"https://{host}:{port}{path}", method=method, data=json.dumps(body).encode() if body else None,
        # The kubelet renews the token, so it is read for every call.
        headers={"Authorization": f"Bearer {(SERVICE_ACCOUNT / 'token').read_text()}",
                 "Content-Type": "application/json"},
    )
    context = ssl.create_default_context(cafile=str(SERVICE_ACCOUNT / "ca.crt"))
    with urllib.request.urlopen(request, timeout=10, context=context) as response:
        return json.load(response)


def wait_for_trainjob(name: str, limit_s: float) -> str:
    """``"Complete"`` or ``"Failed"``. A deleted job (404) or a refused call raises at once, an outage only if it lasts."""
    end, failed = time.monotonic() + limit_s, 0
    while time.monotonic() < end:
        try:
            if verdict := outcome(kube_api("GET", f"{TRAINJOBS}/{name}")):
                return verdict
            failed = 0
        except OSError as e:  # URLError, HTTPError and timeouts
            failed += 1
            if (isinstance(e, urllib.error.HTTPError) and e.code < 500) or failed == MAX_FAILED_CALLS:
                raise
        time.sleep(POLL_S)
    raise TimeoutError(f"TrainJob {name} did not end within {limit_s:.0f} s")


def run_of(trainjob: str, experiment: str) -> str:
    """The MLflow run that the TrainJob has logged."""
    mlflow.set_tracking_uri(resolve_tracking_uri())
    runs = mlflow.search_runs(
        experiment_names=[experiment], filter_string=f"tags.trainjob = '{trainjob}'", output_format="list"
    )
    if len(runs) != 1 or runs[0].info.status != "FINISHED":
        raise RuntimeError(f"expected one finished run of {trainjob}, found "
                           f"{[(r.info.run_id, r.info.status) for r in runs]}")
    return runs[0].info.run_id


def write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def tag_pipeline(run_id: str, pipeline: str) -> None:
    mlflow.MlflowClient().set_tag(run_id, "pipeline", pipeline)


def check_baselines(runs: list[str], seeds: list[str], model: str, epochs: str) -> None:
    """Refuse baselines that the gate cannot use now, not after hours of training."""
    from scripts.gate_candidate import load_scored

    mlflow.set_tracking_uri(resolve_tracking_uri())
    params = [load_scored(run).params for run in runs]
    if sorted(p["seed"] for p in params) != sorted(seeds):
        raise ValueError(f"the baselines have seeds {[p['seed'] for p in params]}, the candidates get {seeds}")
    if other := [(p["model"], p["train_epochs"]) for p in params if (p["model"], p["train_epochs"]) != (model, epochs)]:
        raise ValueError(f"the candidates are {model} with {epochs} epochs, but a baseline is {other[0]}")


def select(args: argparse.Namespace) -> None:
    from scripts import select_hard_cases

    check_baselines(args.baseline_runs.split(","), args.seeds.split(","), args.model, str(args.epochs))
    argv = ["--dt", args.dt, "--reference-run", args.reference_run, "--current-run", args.current_run,
            "--matches", str(args.matches), "--label-source", args.label_source]
    if args.label_source == "dataset_gt":  # allowed by the caller of scripts/run_retraining.py
        argv.append("--allow-dataset-gt")
    run_id, sha256 = select_hard_cases.run(select_hard_cases.parse_args(argv))
    tag_pipeline(run_id, args.pipeline)
    write(args.run_id_out, run_id)
    write(args.sha256_out, sha256)
    print(RESULT + json.dumps({"step": "select", "run_id": run_id, "sha256": sha256}))


def label(args: argparse.Namespace) -> None:
    from scripts import auto_label

    run_id, sha256 = auto_label.run(auto_label.parse_args([
        "--run", args.queue_run, "--sha256", args.queue_sha256, "--teacher-run", args.teacher_run,
    ]))  # fmt: skip
    tag_pipeline(run_id, args.pipeline)
    write(args.run_id_out, run_id)
    write(args.sha256_out, sha256)
    print(RESULT + json.dumps({"step": "label", "run_id": run_id, "sha256": sha256}))


def train(args: argparse.Namespace) -> None:
    name = trainjob_name(args.pipeline, args.seed)
    tags = {"runtime": "trainjob", "trainjob": name, "image": args.image, "purpose": "candidate",
            "pipeline": args.pipeline}
    job_args = detection_args(
        args.model, args.epochs, args.seed, args.experiment, tags, flywheel=(args.flywheel_run, args.flywheel_sha256)
    )
    kube_api("POST", TRAINJOBS, build_trainjob(name, args.image, job_args, deadline_s=args.deadline_s))
    print(f"{name}: created", flush=True)
    verdict = wait_for_trainjob(name, args.deadline_s + QUEUE_S)
    if verdict != "Complete":
        raise RuntimeError(f"TrainJob {name}: {verdict}")
    run_id = run_of(name, args.experiment)
    write(args.run_id_out, run_id)
    print(RESULT + json.dumps({"step": "train", "seed": args.seed, "run_id": run_id}))


def gate(args: argparse.Namespace) -> None:
    from datasets.adapters.paths import resolve_dataset_root
    from scripts import gate_candidate

    result = gate_candidate.decide(
        args.baseline_runs.split(","), args.candidate_runs.split(","), resolve_dataset_root("kitti", None)
    )
    tag_pipeline(result["run_id"], args.pipeline)
    write(args.decision_out, result["decision"])
    print(RESULT + json.dumps({"step": "gate", **result}))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = ap.add_subparsers(dest="step", required=True)

    p = steps.add_parser("select")
    p.set_defaults(func=select)
    for name in ("--dt", "--reference-run", "--current-run", "--model"):
        p.add_argument(name, required=True)
    p.add_argument("--label-source", required=True, choices=("auto", "dataset_gt"), help="auto: the label step follows")
    p.add_argument("--baseline-runs", required=True, help="comma-separated MLflow run ids, checked before the training")
    p.add_argument("--seeds", required=True, help="comma-separated seeds of the candidates")
    p.add_argument("--epochs", required=True, type=int)
    p.add_argument("--matches", required=True, type=Path)
    p.add_argument("--run-id-out", required=True, type=Path)
    p.add_argument("--sha256-out", required=True, type=Path)

    p = steps.add_parser("label")
    p.set_defaults(func=label)
    for name in ("--teacher-run", "--queue-run", "--queue-sha256"):
        p.add_argument(name, required=True)
    p.add_argument("--run-id-out", required=True, type=Path)
    p.add_argument("--sha256-out", required=True, type=Path)

    p = steps.add_parser("train")
    p.set_defaults(func=train)
    for name in ("--image", "--model", "--experiment", "--flywheel-run", "--flywheel-sha256"):
        p.add_argument(name, required=True)
    for name in ("--epochs", "--seed", "--deadline-s"):
        p.add_argument(name, required=True, type=int)
    p.add_argument("--run-id-out", required=True, type=Path)

    p = steps.add_parser("gate")
    p.set_defaults(func=gate)
    p.add_argument("--baseline-runs", required=True, help="comma-separated MLflow run ids")
    p.add_argument("--candidate-runs", required=True, help="comma-separated MLflow run ids")
    p.add_argument("--decision-out", required=True, type=Path)

    for p in steps.choices.values():
        p.add_argument("--pipeline", required=True, help="name of the pipeline run; an MLflow tag of every run")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
