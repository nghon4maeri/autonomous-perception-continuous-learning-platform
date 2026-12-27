#!/usr/bin/env python3
"""Plan 0 — environment verification script.

Checks:
  1. Python version (≥ 3.12)
  2. Conda env name
  3. CUDA / torch availability
  4. nvidia-smi accessibility
  5. Docker daemon reachability
  6. MinIO connectivity (apcl-raw bucket)
  7. Kafka connectivity
  8. MLflow connectivity
  9. Available RAM
 10. Key Python packages
"""

import importlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

REQUIRED_PACKAGES = [
    "torch", "ultralytics", "mlflow", "boto3", "confluent_kafka",
    "pydantic", "numpy", "cv2", "ruff",
]


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    warn_only: bool = False


results: list[CheckResult] = []


def check(name: str, warn_only: bool = False):
    def decorator(fn):
        try:
            detail = fn()
            results.append(CheckResult(name, True, detail or ""))
        except Exception as exc:
            results.append(CheckResult(name, False, str(exc), warn_only=warn_only))
    return decorator


@check("Python ≥ 3.12")
def _python():
    v = sys.version_info
    if v < (3, 12):
        raise RuntimeError(f"Python {v.major}.{v.minor} — need 3.12+")
    return f"{v.major}.{v.minor}.{v.micro}"


@check("CUDA / torch", warn_only=True)
def _cuda():
    import torch
    avail = torch.cuda.is_available()
    if not avail:
        raise RuntimeError("torch.cuda.is_available() = False — NVIDIA driver missing? run scripts/check_gpu.py")
    return f"CUDA {torch.version.cuda}, device: {torch.cuda.get_device_name(0)}"


@check("nvidia-smi", warn_only=True)
def _nvidiasmi():
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi not found in PATH")
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
    return out


@check("Docker daemon")
def _docker():
    subprocess.check_output(["docker", "info"], stderr=subprocess.DEVNULL)
    return "running"


@check("MinIO — apcl-raw bucket", warn_only=True)
def _minio():
    import boto3
    from botocore.client import Config
    client = boto3.client(
        "s3", endpoint_url=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id="apcl-ingest",
        aws_secret_access_key=os.environ["APCL_S3_INGEST_SECRET_KEY"],
        config=Config(signature_version="s3v4"), region_name="us-east-1",
    )
    client.head_bucket(Bucket="apcl-raw")
    return "reachable"


@check("Kafka broker", warn_only=True)
def _kafka():
    from confluent_kafka.admin import AdminClient

    from src.platform.ingestion.kafka_login import kafka_login
    adm = AdminClient({"bootstrap.servers": "localhost:9092", "socket.timeout.ms": 3000} | kafka_login("viewer", "localhost:9092"))
    meta = adm.list_topics(timeout=5)
    return f"{len(meta.topics)} topics found"


@check("MLflow server", warn_only=True)
def _mlflow():
    import urllib.request
    with urllib.request.urlopen("http://localhost:5000/health", timeout=3) as r:
        health = r.read().decode().strip()
    import requests
    url = "http://localhost:5000/api/2.0/mlflow/users/current"
    if requests.get(url, timeout=3).status_code != 401:
        raise RuntimeError("answers without a login: basic auth is not active")
    login = (os.getenv("MLFLOW_TRACKING_USERNAME", ""), os.getenv("MLFLOW_TRACKING_PASSWORD", ""))
    if requests.get(url, auth=login, timeout=3).status_code != 200:
        raise RuntimeError("login refused: load .env (MLFLOW_TRACKING_USERNAME / _PASSWORD)")
    return f"{health}, logged in as {login[0]}"


@check("Available RAM")
def _ram():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                kb = int(line.split()[1])
                gb = kb / 1024 / 1024
                if gb < 4:
                    raise RuntimeError(f"Only {gb:.1f} GB available — may cause OOM during training")
                return f"{gb:.1f} GB available"


@check("Key Python packages")
def _packages():
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg if pkg != "cv2" else "cv2")
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(f"Missing packages: {missing}")
    return f"{len(REQUIRED_PACKAGES)} packages OK"


@check("Heavy workloads not running (CARLA / minikube)", warn_only=True)
def _heavy_workloads():
    # hardware-constraints rules: never run CARLA + Kafka + minikube + training together.
    found = []
    for pattern in ("CarlaUE4", "CarlaUnreal", "minikube"):
        if subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0:
            found.append(pattern)
    if found:
        raise RuntimeError(f"Running: {found} — stop them before `make dev-up` or training")
    return "none running"


@check("Data-plane ports free or owned by APCL (9092, 9000, 9001, 5000, 8080)", warn_only=True)
def _ports():
    import socket
    busy = []
    for port in (9092, 9000, 9001, 5000, 8080):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(port)
    if not busy:
        return "all free"
    names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"],
                           capture_output=True, text=True).stdout
    if "apcl-" in names:
        return f"in use {busy} (APCL containers running)"
    raise RuntimeError(f"Ports {busy} in use by non-APCL processes")


# --- report ---
print("\n=== APCL Environment Verification ===\n")
all_ok = True
for r in results:
    icon = "✓" if r.ok else ("⚠" if r.warn_only else "✗")
    status = "OK" if r.ok else ("WARN" if r.warn_only else "FAIL")
    print(f"  {icon} [{status}] {r.name}")
    if r.detail:
        print(f"         {r.detail}")
    if not r.ok and not r.warn_only:
        all_ok = False

print()
if all_ok:
    print("All required checks passed.")
else:
    print("One or more required checks failed — see above.")
    sys.exit(1)
