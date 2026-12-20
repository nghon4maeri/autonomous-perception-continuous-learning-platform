"""Static checks of configs/docker/mlflow-compose.yml (MLflow server = single writer of the repo
store, references/tech-stack/mlflow.md). No Docker needed."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

DOCKER = Path(__file__).resolve().parents[2] / "configs" / "docker"


def _service(name: str, file: str) -> dict[str, Any]:
    return yaml.safe_load((DOCKER / file).read_text())["services"][name]


def _command(svc: dict) -> str:
    return " ".join(svc["command"].split())


def test_server_image_pinned_and_matches_client_version():
    import mlflow

    img = _service("mlflow", "mlflow-compose.yml")["image"]
    assert re.fullmatch(r"ghcr\.io/mlflow/mlflow:v[\d.]+-full@sha256:[0-9a-f]{64}", img), img
    assert img.split(":v", 1)[1].split("-full", 1)[0] == mlflow.__version__


def test_server_uses_existing_repo_store_and_s3_artifacts():
    svc = _service("mlflow", "mlflow-compose.yml")
    cmd = _command(svc)
    assert "--backend-store-uri sqlite:///${APCL_MLRUNS_DIR" in cmd and "/mlflow.db" in cmd
    assert (
        "--artifacts-destination s3://apcl-mlflow/artifacts" in cmd and "--serve-artifacts" in cmd
    )
    # mounted at the same absolute path: old experiments keep artifact_location=<repo>/mlruns/<id>
    assert svc["volumes"] == ["${APCL_MLRUNS_DIR}:${APCL_MLRUNS_DIR}"]
    assert svc["user"].startswith("${APCL_UID") and "${APCL_GID" in svc["user"]


def test_server_lean_and_host_guarded():
    svc = _service("mlflow", "mlflow-compose.yml")
    cmd = _command(svc)
    assert svc["environment"]["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"
    assert "--workers 1" in cmd
    m = re.search(r"--allowed-hosts (\S+)", cmd)
    assert m, "--allowed-hosts missing (MLflow 3 rejects host.minikube.internal without it)"
    hosts = m.group(1).split(",")
    assert "*" not in hosts and "host.minikube.internal:5000" in hosts


def test_ports_bound_to_localhost_and_minikube_gateway_only():
    for name, file in (("mlflow", "mlflow-compose.yml"), ("seaweedfs", "seaweedfs-compose.yml")):
        for port in _service(name, file)["ports"]:
            assert port.startswith("127.0.0.1:"), (file, port)
    for name, file in (
        ("mlflow", "mlflow-compose.minikube.yml"),
        ("seaweedfs", "seaweedfs-compose.minikube.yml"),
    ):
        for port in _service(name, file)["ports"]:
            assert port.startswith("${APCL_MINIKUBE_GATEWAY:-192.168.49.1}:"), (file, port)


def test_secrets_come_from_env_not_the_file():
    env = _service("mlflow", "mlflow-compose.yml")["environment"]
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert env[key].startswith("${") and env[key].endswith("}"), key
