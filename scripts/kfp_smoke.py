"""Smoke test of the laptop KFP install: a two-step pipeline that passes one artifact.

    set -a; . ./.env; set +a
    kubectl -n kubeflow port-forward --address 127.0.0.1 svc/ml-pipeline 8888:8888 &
    uv run --isolated --no-project --python 3.12 --with kfp==2.18.3 --with boto3 \\
        python scripts/kfp_smoke.py

Runs the pipeline twice and checks that
  - both runs succeed (the second step fails unless it reads exactly what the first one wrote);
  - the artifact is in bucket ``mlpipeline`` of the APCL SeaweedFS;
  - the second run takes the first step from the cache.

The KFP SDK lives in its own environment because it needs protobuf < 7, unlike the ``apcl`` env.
"""

# No `from __future__ import annotations`: KFP reads the real types of the component signatures.
import argparse
import os
import time

import boto3
from kfp import Client, dsl

# Already on the node: the init containers of KFP use the same image.
IMAGE = (
    "docker.io/alpine:3.23.8"
    "@sha256:469c9ea410b9215eaee7976ba6c0639039b444be8e5d638f7abbada189971eb2"
)
PIPELINE = "apcl-smoke"
BUCKET = "mlpipeline"


@dsl.container_component
def write(token: str, out: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-ec", 'mkdir -p "$(dirname "$1")"; printf %s "$0" > "$1"'],
        args=[token, out.path],
    )


@dsl.container_component
def check(token: str, data: dsl.Input[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-ec", 'test "$(cat "$1")" = "$0"'], args=[token, data.path]
    )


@dsl.pipeline(name=PIPELINE)
def smoke(token: str):
    first = write(token=token)
    # never cached, so every run really reads the artifact back
    check(token=token, data=first.outputs["out"]).set_caching_options(False)


def run_once(client: Client, token: str, timeout: int) -> None:
    start = time.time()
    run = client.create_run_from_pipeline_func(
        smoke, arguments={"token": token}, experiment_name=PIPELINE, enable_caching=True
    )
    done = client.wait_for_run_completion(run.run_id, timeout=timeout)
    print(f"run {run.run_id}: {done.state} in {time.time() - start:.0f} s")
    if done.state != "SUCCEEDED":
        raise SystemExit(f"run {run.run_id} ended as {done.state}: {done.error}")


def artifacts_with(token: str) -> list[str]:
    # Not src.platform.storage.get_client: importing that package needs numpy and more.
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["MINIO_ENDPOINT"],
        aws_access_key_id="apcl-kfp",
        aws_secret_access_key=os.environ["APCL_S3_KFP_SECRET_KEY"],
        region_name="us-east-1",
    )
    pages = s3.get_paginator("list_objects_v2").paginate(
        Bucket=BUCKET, Prefix=f"v2/artifacts/{PIPELINE}/"
    )
    keys = [o["Key"] for p in pages for o in p.get("Contents", []) if o["Size"] == len(token)]
    return [k for k in keys if s3.get_object(Bucket=BUCKET, Key=k)["Body"].read() == token.encode()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="http://127.0.0.1:8888")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run")
    args = ap.parse_args()

    client = Client(host=args.host)
    token = f"apcl-smoke-{time.time_ns()}"
    for attempt in ("first", "second (cached)"):
        run_once(client, token, args.timeout)
        keys = artifacts_with(token)  # a cached step writes nothing, so there is still only one
        if len(keys) != 1:
            raise SystemExit(f"after the {attempt} run: expected 1 artifact, found {keys}")
    print(f"OK: s3://{BUCKET}/{keys[0]} written once, read by both runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
