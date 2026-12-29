"""S3 client factory, bucket names and service identities for the APCL platform."""

import os
from functools import cache
from typing import Final

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

BUCKETS: Final[dict[str, str]] = {
    "raw": "apcl-raw",
    "silver": "apcl-silver",
    "gold": "apcl-gold",
    "models": "apcl-models",
    "mlflow": "apcl-mlflow",
    "kfp": "mlpipeline",
}

# One S3 identity per service: access key id ``apcl-<role>``, secret in
# ``APCL_S3_<ROLE>_SECRET_KEY``. Their buckets are set in configs/docker/seaweedfs-compose.yml.
S3_ROLES: Final = ("ingest", "reader", "silver", "drift", "mlflow", "trainer", "kfp")

# The reader works on a stream, where a store that hangs is as good as none. The others move large files.
_LIMITS: Final = {"reader": {"connect_timeout": 2, "read_timeout": 5, "retries": {"total_max_attempts": 2}}}

_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")


def _credentials(role: str) -> tuple[str, str]:
    if role == "admin":
        key, secret = os.getenv("MINIO_ACCESS_KEY"), os.getenv("MINIO_SECRET_KEY")
        names = "MINIO_ACCESS_KEY and MINIO_SECRET_KEY"
    elif role in S3_ROLES:
        names = f"APCL_S3_{role.upper()}_SECRET_KEY"
        key, secret = f"apcl-{role}", os.getenv(names)
    else:
        raise ValueError(f"unknown S3 role {role!r} (admin, {', '.join(S3_ROLES)})")
    if not key or not secret:
        raise RuntimeError(
            f"{names} must be set for S3 role {role!r}: run scripts/init_dev_env.py, then "
            "load .env (set -a; . ./.env; set +a)."
        )
    return key, secret


@cache
def get_client(role: str, *, timeout_s: float | None = None) -> "boto3.client":
    """Return a cached S3 client that signs as ``role``. ``timeout_s``: one try, with this limit for the connection and each read.

    ``role`` is one of ``S3_ROLES``, or ``"admin"`` (every bucket; only for creating buckets).
    Credentials come only from the environment (.env.example). A missing secret raises: there is
    no fallback to the admin key.
    """
    access_key, secret_key = _credentials(role)
    limits = _LIMITS.get(role, {})
    if timeout_s is not None:
        limits = {"connect_timeout": timeout_s, "read_timeout": timeout_s, "retries": {"total_max_attempts": 1}}
    return boto3.client(
        "s3",
        endpoint_url=_ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4", **limits),
        region_name="us-east-1",
    )


def ensure_buckets(client=None) -> None:
    """Create all APCL buckets if they don't exist. Idempotent. Needs the admin identity."""
    client = client or get_client("admin")
    for name in BUCKETS.values():
        try:
            client.head_bucket(Bucket=name)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchBucket"):
                client.create_bucket(Bucket=name)
            else:
                raise
