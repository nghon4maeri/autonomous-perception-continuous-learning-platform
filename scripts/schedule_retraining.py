#!/usr/bin/env python
"""Publish the retraining pipeline in Kubeflow Pipelines, with a schedule and with what the webhook trigger may start.

    image=$(scripts/build_train_image.sh)
    set -a; . ./.env; set +a
    uv run --isolated --no-project --python 3.12 --with kfp==2.18.3 --with kfp-kubernetes==2.18.3 \\
        python scripts/schedule_retraining.py --image "$image" --dt yesterday --current-run stream- \\
        --reference-dt 2026-12-20 --reference-run <run prefix> \\
        --baseline-runs <MLflow run seed 42> <MLflow run seed 43> --teacher-run <MLflow run of the teacher>

Every night it takes the pictures that the camera stream answered the day before. The schedule is made switched off: a training needs
the GPU and 4 GiB of memory, which the laptop does not have next to the camera stream. ``--enable`` switches it on. A run that starts
needs the dataset in the node: ``--serve-dataset`` mounts it there until ``--stop`` or the next stop of minikube.

Safe to run again: the old schedule goes, the new one uses the new image and arguments. The trigger for alerts about drift
(configs/kubernetes/retraining) gets the same pipeline and arguments, only for the logs of ``today``. It only notes in MLflow what it
would do. Before: scripts/k8s_install_streaming.sh, which makes its image, and scripts/init_mlflow_users.py.
``--stop`` deletes the schedule and ends the dataset server.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_retraining import (  # noqa: E402
    add_pipeline_args,
    arguments,
    check_pipeline_args,
    kfp_api,
    passwords,
    prepare_cluster,
)
from scripts.run_trainjob import (  # noqa: E402
    apply_object,
    apply_secret,
    kubectl,
    mounted,
    node,
    serve_dataset,
    server_exists,
    stop_dataset,
)
from src.platform.training.trainjob import outcome  # noqa: E402

SCHEDULE = "apcl-retraining-nightly"
CRON = "0 0 19 * * *"  # KFP counts seconds first, in UTC: 02:00 in Vietnam
TRIGGER_NAMESPACE, TRIGGER = "apcl-monitoring", "apcl-retrain-trigger"
TOKEN = "apcl-retrain-token"  # noqa: S105 - a name, not a value
OUT = REPO_ROOT / "runs" / "retraining" / "dataset-server"


def remove_schedule(client: Any) -> int:
    found = [r for r in client.list_recurring_runs(page_size=100).recurring_runs or [] if r.display_name == SCHEDULE]
    for r in found:
        client.delete_recurring_run(r.recurring_run_id)
    return len(found)


def publish(client: Any, args: argparse.Namespace) -> tuple[str, str]:
    """A new version of the pipeline. -> (pipeline id, version id)"""
    from kfp import compiler  # only here: the SDK is not in the project environment

    from src.platform.training.kubeflow_pipeline import PIPELINE, build

    with tempfile.TemporaryDirectory() as folder:
        package = f"{folder}/pipeline.yaml"
        compiler.Compiler().compile(build(args.image, args.seeds, args.teacher_run), package)
        version = f"{args.image.rsplit(':', 1)[-1]}-{time.strftime('%m%d-%H%M%S')}"
        pipeline = client.get_pipeline_id(PIPELINE) or client.upload_pipeline(package, PIPELINE).pipeline_id
        return pipeline, client.upload_pipeline_version(package, version, pipeline_id=pipeline).pipeline_version_id


def trigger_settings(pipeline: str, version: str, args: argparse.Namespace) -> dict[str, str]:
    """For the trigger in the cluster. An alert is about the pictures of now, not of the day before."""
    return {
        "pipeline-id": pipeline, "pipeline-version-id": version,
        "arguments": json.dumps(arguments(args) | {"dt": "today"}, sort_keys=True),
    }  # fmt: skip


def install_trigger(settings: dict[str, str], mlflow_password: str) -> None:
    """The trigger, and the token that Alertmanager shows it. A token that exists stays: both sides have it already."""
    if not kubectl("-n", TRIGGER_NAMESPACE, "get", "secret", TOKEN, "--ignore-not-found", "-o", "name"):
        apply_secret(TRIGGER_NAMESPACE, TOKEN, {"token": secrets.token_urlsafe(32)})
    login = {"MLFLOW_TRACKING_USERNAME": "apcl-monitor", "MLFLOW_TRACKING_PASSWORD": mlflow_password}
    apply_secret(TRIGGER_NAMESPACE, TRIGGER, login)
    metadata = {"name": TRIGGER, "namespace": TRIGGER_NAMESPACE}
    apply_object({"apiVersion": "v1", "kind": "ConfigMap", "metadata": metadata, "data": settings})
    kubectl("apply", "--server-side", "-k", str(REPO_ROOT / "configs/kubernetes/retraining"))
    kubectl("-n", TRIGGER_NAMESPACE, "rollout", "restart", f"deployment/{TRIGGER}")  # it reads its settings when it starts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    if argv == ["--stop"]:
        return argparse.Namespace(stop=True)
    add_pipeline_args(ap)
    ap.add_argument("--cron", default=CRON, help="second minute hour day month weekday, in UTC (default: %(default)s)")
    ap.add_argument("--enable", action="store_true", help="switch the schedule on")
    ap.add_argument("--serve-dataset", action="store_true", help="mount the dataset in the node until --stop")
    ap.add_argument("--stop", action="store_true", help="alone: delete the schedule and stop serving the dataset")
    args = ap.parse_args(argv)
    if args.stop:
        ap.error("--stop stands alone")
    if args.enable and args.image.endswith("-cpu"):
        ap.error("an image without CUDA cannot train: scripts/build_train_image.sh without cpu")
    if len(args.cron.split()) != 6:
        ap.error("--cron needs 6 fields, seconds first")
    check_pipeline_args(ap, args)
    return args


def stop(client_of: Any) -> int:
    if node("echo up"):  # a schedule can only be deleted in a running cluster
        with kfp_api() as host:
            print(f"{remove_schedule(client_of(host=host))} schedule(s) deleted")
        jobs = json.loads(kubectl("-n", "apcl-training", "get", "trainjobs", "-o", "json"))["items"]
        if waiting := [job["metadata"]["name"] for job in jobs if not outcome(job)]:
            print(f"error: {', '.join(waiting)} still needs the dataset; the server stays", file=sys.stderr)
            return 1
    else:
        print("minikube does not run: the schedule stays as it is")
    if mounted() or server_exists():  # a stop of minikube leaves the server without its mounts
        OUT.mkdir(parents=True, exist_ok=True)
        stop_dataset(OUT)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from kfp import Client

    if args.stop:
        return stop(Client)
    try:
        logins = passwords()
        if not (monitor := os.environ.get("APCL_MLFLOW_MONITOR_PASSWORD")):
            raise RuntimeError("APCL_MLFLOW_MONITOR_PASSWORD is not set or empty (load .env)")
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not node(f"docker image inspect -f ok '{args.image}'"):
        print(f"error: no image {args.image} in minikube (scripts/build_train_image.sh)", file=sys.stderr)
        return 2
    prepare_cluster(logins, args.matches)
    if args.serve_dataset and not mounted():
        OUT.mkdir(parents=True, exist_ok=True)
        serve_dataset(Path(os.environ.get("APCL_DATA_ROOT") or Path.home() / "datasets").expanduser(), OUT)
    with kfp_api() as host:
        client = Client(host=host)
        pipeline, version = publish(client, args)
        remove_schedule(client)
        experiment = client.create_experiment("apcl-retraining").experiment_id
        run = client.create_recurring_run(
            experiment_id=experiment, job_name=SCHEDULE, cron_expression=args.cron, max_concurrency=1, no_catchup=True,
            params=arguments(args), pipeline_id=pipeline, version_id=version, enabled=args.enable, enable_caching=False,
        )
    install_trigger(trigger_settings(pipeline, version, args), monitor)
    print(json.dumps({
        "schedule": run.recurring_run_id, "enabled": args.enable, "cron_utc": args.cron, "pipeline": pipeline, "version": version,
        "dataset_in_the_node": bool(mounted()),
    }, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
