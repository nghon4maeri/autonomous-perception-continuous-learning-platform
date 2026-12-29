#!/usr/bin/env python
"""Run the retraining pipeline once in minikube and watch the laptop while it runs.

    image=$(scripts/build_train_image.sh)
    set -a; . ./.env; set +a
    uv run --isolated --no-project --python 3.12 --with kfp==2.18.3 --with kfp-kubernetes==2.18.3 \\
        python scripts/run_retraining.py --image "$image" --dt 2026-12-24 \\
        --reference-run <run prefix> --current-run <run prefix> \\
        --baseline-runs <MLflow run seed 42> <MLflow run seed 43> --teacher-run <MLflow run of the teacher>

Needs KFP and the GPU queue (scripts/k8s_install_kfp.sh, scripts/k8s_install_training.sh), a free GPU, the object store
reachable from the cluster, and in APCL_SLACK_WEBHOOK_URL_FILE the address of the Slack channel that gets the result. The dataset is
served to the node only while this script runs; scripts/schedule_retraining.py starts pipelines without it. Low memory or Ctrl-C ends
the pipeline and deletes its TrainJobs.

Logs and samples go to runs/retraining/<name>/. Exit 0 if the pipeline reached a decision, also when it is "rejected".
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_trainjob import (  # noqa: E402
    CALL_S,
    EXPERIMENT,
    MAX_FAILED_CALLS,
    SAMPLE_S,
    apply_object,
    apply_secret,
    available_mib,
    dataset_mount,
    delete_trainjob,
    exit_on_signals,
    gpu_pods,
    ignore_signals,
    kubectl,
    node,
    oom_kills,
    pod_log,
    summarise,
    vram_mib,
)
from src.platform.training.trainjob import NAMESPACE as TRAINING_NAMESPACE  # noqa: E402
from src.platform.training.trainjob import trainjob_name  # noqa: E402

KFP_NAMESPACE = "kubeflow"
OVERLAY = REPO_ROOT / "configs" / "kubernetes" / "overlays" / "laptop-s3-pipeline"
MATCHES = REPO_ROOT / "datasets" / "metadata" / "kitti_tracking_object_overlap.json"
PHASE_EVERY = 5  # samples between two looks at the workflow
OTHER_STEPS_S = 2400  # select, label, gate and pod starts, on top of the trainings
RESULT = "result: "  # printed by scripts/retraining_step.py
RUN_NAME = "pipelines.kubeflow.org/run_name"  # annotation that KFP puts on the workflow
TERMINATE = ("--type=merge", "-p", '{"spec":{"shutdown":"Terminate"}}')
STOP_TRIES = 30
PORT_FORWARD_S = 20
MISSING_LOOKS = 5  # after so many looks without a workflow there is none


@contextlib.contextmanager
def kfp_api() -> Iterator[str]:
    """Address of the KFP API while the block runs. KFP has no login, so the port is random, local and short-lived."""
    cmd = ["kubectl", "--context", "minikube", "-n", KFP_NAMESPACE, "port-forward", "--address", "127.0.0.1",
           "svc/ml-pipeline", ":8888"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        ready, _, _ = select.select([proc.stdout], [], [], PORT_FORWARD_S)
        line = proc.stdout.readline() if ready else "no answer"  # Forwarding from 127.0.0.1:40123 -> 8888
        if not line.startswith("Forwarding from "):
            raise RuntimeError(f"no connection to the KFP API: {line.strip() or 'kubectl port-forward ended'}")
        yield "http://" + line.split()[2]
    finally:
        proc.kill()  # not terminate: it has nothing to save, and the open port must not outlive this script
        proc.wait()


def arguments(args: argparse.Namespace) -> dict[str, Any]:
    """The parameters of the pipeline, without the name of the run."""
    return {
        "dt": args.dt, "reference_dt": args.reference_dt, "reference_run": args.reference_run, "current_run": args.current_run,
        "baseline_runs": ",".join(args.baseline_runs), "model": args.model, "experiment": args.experiment,
        "epochs": args.epochs, "deadline_s": args.deadline_s,
    }  # fmt: skip


def passwords() -> dict[str, str]:
    """What the pipeline logs in with. Raises RuntimeError when something is missing."""
    found = {n: os.environ.get(n, "") for n in ("APCL_MLFLOW_TRAINER_PASSWORD", "APCL_S3_TRAINER_SECRET_KEY")}
    with contextlib.suppress(KeyError, OSError):
        found["slack"] = Path(os.environ["APCL_SLACK_WEBHOOK_URL_FILE"]).read_text().strip()
    if missing := [n for n in (*found, "slack") if not found.get(n)]:
        names = ", ".join(dict.fromkeys("APCL_SLACK_WEBHOOK_URL_FILE" if n == "slack" else n for n in missing))
        raise RuntimeError(f"{names} is not set or empty (load .env)")
    return found


def prepare_cluster(secrets: dict[str, str], matches: Path) -> None:
    """What the pipeline needs in the cluster: its volume and rights, its passwords, and the list of equal pictures."""
    kubectl("apply", "--server-side", "-k", str(OVERLAY))
    login = {"username": "apcl-trainer", "password": secrets["APCL_MLFLOW_TRAINER_PASSWORD"]}
    apply_secret(TRAINING_NAMESPACE, "mlflow-trainer", login)
    apply_secret(KFP_NAMESPACE, "mlflow-trainer", login)
    apply_secret(KFP_NAMESPACE, "s3-trainer", {"secret_key": secrets["APCL_S3_TRAINER_SECRET_KEY"]})
    apply_secret(KFP_NAMESPACE, "slack-webhook", {"url": secrets["slack"]})
    apply_object({
        "apiVersion": "v1", "kind": "ConfigMap",
        "metadata": {"name": "kitti-drive-overlap", "namespace": KFP_NAMESPACE},
        "data": {"matches.json": matches.read_text()},
    })  # fmt: skip


def submit(args: argparse.Namespace, name: str) -> str:
    """Create the KFP run. -> its id"""
    from kfp import Client  # only here: the SDK is not in the project environment

    from src.platform.training.kubeflow_pipeline import PIPELINE, build

    with kfp_api() as host:
        run = Client(host=host).create_run_from_pipeline_func(
            build(args.image, args.seeds, args.teacher_run), arguments=arguments(args) | {"pipeline": name}, run_name=name,
            experiment_name=PIPELINE, enable_caching=False,
        )
    return run.run_id


def workflow(name: str) -> dict[str, Any] | None:
    """The Argo workflow of the KFP run ``name``. Found by name, not by id: the id is unknown if the submission was
    interrupted. Asked with kubectl, which needs no open connection for an hour."""
    found = json.loads(kubectl("-n", KFP_NAMESPACE, "get", "workflows", "-o", "json", timeout=CALL_S))["items"]
    return next((w for w in found if w["metadata"].get("annotations", {}).get(RUN_NAME) == name), None)


def end_of(flow: dict[str, Any]) -> str | None:
    """``Succeeded``, ``Failed`` or ``Error`` once the workflow has ended, else None."""
    phase = flow.get("status", {}).get("phase")
    return phase if phase in ("Succeeded", "Failed", "Error") else None


def watch(name: str, min_available: int, limit_s: float, out: Path) -> tuple[str, list[dict[str, Any]]]:
    """Sample until the pipeline ends, memory runs low, the cluster stops answering or the time is up."""
    samples: list[dict[str, Any]] = []
    failed, start = 0, time.monotonic()
    with (out / "samples.jsonl").open("w") as fh:
        while True:
            s = {"t": time.monotonic() - start, "available_mib": available_mib(), "vram_mib": None, "pod_mib": None}
            samples.append(s)
            ended = None
            if s["available_mib"] < min_available:  # first, without asking anything that could hang
                ended = f"stopped: only {s['available_mib']} MiB available"
            elif s["t"] > limit_s:
                ended = f"stopped: not finished after {limit_s:.0f} s"
            else:
                with contextlib.suppress(subprocess.SubprocessError):
                    s["vram_mib"] = vram_mib()
            if not ended and len(samples) % PHASE_EVERY == 0:
                try:
                    flow = workflow(name)
                    if flow is None:
                        raise LookupError(f"no workflow of {name}")
                    ended, failed = end_of(flow), 0
                except (subprocess.SubprocessError, LookupError) as e:
                    failed += 1
                    if failed == MAX_FAILED_CALLS:
                        ended = f"stopped: {failed} status calls failed in a row, last: {e}"
            fh.write(json.dumps(s) + "\n")
            fh.flush()
            if ended:
                return ended, samples
            time.sleep(SAMPLE_S)


def stop(name: str, trainjobs: list[str]) -> bool:
    """End the pipeline and its trainings, whatever state they are in. True if nothing is left running."""
    ignore_signals()
    deleted = [delete_trainjob(t) for t in trainjobs]  # first: the training is what uses the memory
    ended, told, missing = False, False, 0
    for _ in range(STOP_TRIES):
        with contextlib.suppress(subprocess.SubprocessError):  # tried again in the next round
            flow = workflow(name)
            missing = 0 if flow else missing + 1
            # An interrupted submission may show up a moment later.
            if ended := end_of(flow) is not None if flow else missing == MISSING_LOOKS:
                break
            if flow and not told:
                kubectl("-n", KFP_NAMESPACE, "patch", "workflow", flow["metadata"]["name"], *TERMINATE, timeout=CALL_S)
                told = True
        time.sleep(2)
    # A step that was about to start its TrainJob may have done so in the meantime.
    deleted += [delete_trainjob(t) for t in trainjobs]
    if not ended:
        print(f"error: the workflow of {name} may still run. End it by hand:\n"
              f"  kubectl --context minikube -n {KFP_NAMESPACE} get workflows\n"
              f"  kubectl --context minikube -n {KFP_NAMESPACE} patch workflow <name> {TERMINATE[0]} {TERMINATE[1]} "
              f"'{TERMINATE[2]}'", file=sys.stderr)
    return ended and all(deleted)


def step_logs(name: str) -> str:
    """The logs of all pods of the pipeline, "" if there are none."""
    with contextlib.suppress(subprocess.SubprocessError):
        if flow := workflow(name):
            label = f"workflows.argoproj.io/workflow={flow['metadata']['name']}"
            return kubectl("-n", KFP_NAMESPACE, "logs", "-l", label, "-c", "main", "--tail=-1")
    return ""


def results(log: str) -> list[dict[str, Any]]:
    """What the steps have reported."""
    return [json.loads(ln.split(RESULT, 1)[1]) for ln in log.splitlines() if RESULT + "{" in ln]


def add_pipeline_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--image", required=True, help="tag printed by scripts/build_train_image.sh")
    ap.add_argument("--dt", required=True, help="day of the logs (UTC): YYYY-MM-DD, today or yesterday")
    ap.add_argument("--reference-dt", default="", help="day of the normal window (default: --dt)")
    ap.add_argument("--reference-run", required=True, help="request id prefix of the normal window")
    ap.add_argument("--current-run", required=True, help="request id prefix of the window to search")
    labels = ap.add_mutually_exclusive_group(required=True)  # frames that a person has labelled: scripts/run_trainjob.py
    labels.add_argument("--teacher-run", help="MLflow run of scripts/train_teacher.py; this model labels the frames")
    labels.add_argument("--allow-dataset-gt", action="store_true",
                        help="demonstration: use the labels of the dataset; the gate refuses the result")
    ap.add_argument("--baseline-runs", nargs="+", required=True, help="MLflow training runs, one per seed")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--experiment", default=EXPERIMENT, help="MLflow experiment of the trainings")
    ap.add_argument("--matches", type=Path, default=MATCHES, help="result of scripts/kitti_drive_overlap.py")
    ap.add_argument("--deadline-s", type=int, default=5400, help="limit of one training")


def check_pipeline_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.teacher_run is not None and not args.teacher_run.strip():  # e.g. an unset shell variable
        ap.error("--teacher-run is empty")
    if len(set(args.seeds)) != len(args.seeds) or len(args.baseline_runs) != len(args.seeds):
        ap.error("one baseline run per seed is needed, and every seed once")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pipeline_args(ap)
    ap.add_argument("--min-available-mib", type=int, default=1024)
    args = ap.parse_args(argv)
    check_pipeline_args(ap, args)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exit_on_signals()
    data_root = Path(os.environ.get("APCL_DATA_ROOT") or Path.home() / "datasets").expanduser()
    try:
        secrets = passwords()
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not node(f"docker image inspect -f ok '{args.image}'"):
        print(f"error: no image {args.image} in minikube (scripts/build_train_image.sh)", file=sys.stderr)
        return 2
    if busy := gpu_pods(json.loads(kubectl("get", "pods", "-A", "-o", "json"))):
        print(f"error: the GPU is in use by {', '.join(busy)}", file=sys.stderr)
        return 2
    kills_before = oom_kills()
    if kills_before is None:
        raise RuntimeError("the minikube node does not answer")

    name = f"retrain-{time.strftime('%m%d-%H%M%S')}"
    trainjobs = [trainjob_name(name, seed) for seed in args.seeds]
    out = REPO_ROOT / "runs" / "retraining" / name
    out.mkdir(parents=True)

    prepare_cluster(secrets, args.matches)
    with dataset_mount(data_root, out):
        try:
            run_id = submit(args, name)
            print(f"{name}: KFP run {run_id}, samples in {out.relative_to(REPO_ROOT)}", flush=True)
            limit_s = args.deadline_s * len(args.seeds) + OTHER_STEPS_S
            verdict, samples = watch(name, args.min_available_mib, limit_s, out)
            log = "" if verdict.startswith("stopped") else step_logs(name)  # after low memory, stop first
            for job in () if verdict.startswith("stopped") else trainjobs:
                (out / f"{job}.log").write_text(pod_log(job))
        finally:
            clean = stop(name, trainjobs)
    log = log or step_logs(name)
    (out / "steps.log").write_text(log)
    kills = oom_kills()
    steps = results(log)
    result = {
        "name": name,
        "kfp_run": run_id,
        "verdict": verdict,
        "cleaned_up": clean,
        "oom_kills": None if kills is None else kills - kills_before,
        **summarise(samples),
        "decision": next((s["decision"] for s in steps if s["step"] == "gate"), None),
        "steps": steps,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    ok = verdict == "Succeeded" and clean and result["oom_kills"] == 0 and result["decision"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
