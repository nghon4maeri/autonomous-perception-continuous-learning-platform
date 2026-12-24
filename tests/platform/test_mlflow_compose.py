"""Static checks of the MLflow and SeaweedFS compose files (MLflow server = single writer of the
repo store, references/tech-stack/mlflow.md; one S3 identity per service,
references/tech-stack/seaweedfs.md). No Docker needed."""

from __future__ import annotations

import configparser
import json
import re
from pathlib import Path
from typing import Any

import yaml

from src.platform.storage.minio_client import S3_ROLES

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "configs" / "docker"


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
    mlruns, auth = svc["volumes"]
    assert mlruns == "${APCL_MLRUNS_DIR}:${APCL_MLRUNS_DIR}"
    assert auth["target"] == "/auth" and auth["bind"]["create_host_path"] is False
    assert svc["user"].startswith("${APCL_UID") and "${APCL_GID" in svc["user"]


def test_server_lean_and_host_guarded():
    svc = _service("mlflow", "mlflow-compose.yml")
    cmd = _command(svc)
    assert svc["environment"]["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"
    assert svc["environment"]["MLFLOW_ENABLE_AI_GATEWAY"] == "false"
    assert "--workers 1" in cmd  # also what makes the 60 s login cache safe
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
    for key in (
        "AWS_SECRET_ACCESS_KEY",
        "MLFLOW_AUTH_ADMIN_PASSWORD",
        "MLFLOW_FLASK_SERVER_SECRET_KEY",
    ):
        assert re.fullmatch(r"\$\{APCL_\w+:\?[^}]+\}", env[key]), key
    assert env["AWS_ACCESS_KEY_ID"] == "apcl-mlflow"  # not the S3 admin


def test_mlflow_requires_a_login_and_new_accounts_only_read():
    svc = _service("mlflow", "mlflow-compose.yml")
    assert "--app-name basic-auth" in _command(svc)
    (cfg,) = svc["configs"]
    assert svc["environment"]["MLFLOW_AUTH_CONFIG_PATH"] == cfg["target"]
    ini = configparser.ConfigParser()
    ini.read_string(
        yaml.safe_load((DOCKER / "mlflow-compose.yml").read_text())["configs"][cfg["source"]][
            "content"
        ]
    )
    auth = ini["mlflow"]
    assert auth["default_permission"] == "READ"
    assert auth["database_uri"] == "sqlite:////auth/basic_auth.db"  # the bind mount, not mlruns/
    assert "admin_password" not in auth


def _identities() -> dict[str, dict]:
    doc = yaml.safe_load((DOCKER / "seaweedfs-compose.yml").read_text())
    content = doc["configs"]["s3_identities"]["content"]
    return {i["name"]: i for i in json.loads(content)["identities"]}


def test_every_s3_role_has_its_own_bucket_scoped_identity():
    ids = _identities()
    assert set(ids) == {"apcl", *(f"apcl-{r}" for r in S3_ROLES)}
    for role in S3_ROLES:
        ident = ids[f"apcl-{role}"]
        (cred,) = ident["credentials"]
        assert cred["accessKey"] == f"apcl-{role}"
        assert cred["secretKey"].startswith(f"${{APCL_S3_{role.upper()}_SECRET_KEY:?")
        assert all(re.fullmatch(r"(Read|Write|List|Tagging):[a-z-]+", a) for a in ident["actions"])


def test_s3_write_access_per_bucket():
    writers = {}
    for name, ident in _identities().items():
        for action in ident["actions"]:
            if action.startswith("Write:"):
                writers.setdefault(action.removeprefix("Write:"), []).append(name)
    assert writers == {
        "apcl-raw": ["apcl-ingest"],
        "apcl-silver": ["apcl-silver"],
        "apcl-mlflow": ["apcl-mlflow"],
        "mlpipeline": ["apcl-kfp"],
    }  # apcl-gold and apcl-models: admin only; training pods must not replace promoted models


def test_only_the_s3_port_of_seaweedfs_listens_outside_the_container():
    svc = _service("seaweedfs", "seaweedfs-compose.yml")
    cmd = svc["command"]
    assert "-ip.bind=127.0.0.1" in cmd and "-s3.ip.bind=0.0.0.0" in cmd
    assert "-s3.iam=false" in cmd
    assert svc["extra_hosts"] == ["seaweedfs:127.0.0.1"]  # -ip=seaweedfs must resolve to loopback
    assert "-volume.max=0" not in cmd  # left no free volume for a new bucket
