"""MinIO client factory and bucket constants for the APCL platform."""

import os
from functools import lru_cache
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
}

_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")


@lru_cache(maxsize=1)
def get_client() -> "boto3.client":
    """Return a cached S3 client for MinIO.

    Credentials come only from the environment (MINIO_ACCESS_KEY / MINIO_SECRET_KEY,
    see .env.example) — no default secret is baked into the code.
    """
    access_key = os.getenv("MINIO_ACCESS_KEY")
    secret_key = os.getenv("MINIO_SECRET_KEY")
    if not access_key or not secret_key:
        raise RuntimeError(
            "MINIO_ACCESS_KEY and MINIO_SECRET_KEY must be set (copy .env.example to .env)."
        )
    return boto3.client(
        "s3",
        endpoint_url=_ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )


def ensure_buckets(client=None) -> None:
    """Create all APCL buckets if they don't exist. Idempotent."""
    client = client or get_client()
    for name in BUCKETS.values():
        try:
            client.head_bucket(Bucket=name)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchBucket"):
                client.create_bucket(Bucket=name)
            else:
                raise
