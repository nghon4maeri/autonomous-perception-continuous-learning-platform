#!/usr/bin/env python
"""Create the APCL buckets and enable versioning on Bronze (ADR-020). Idempotent.

Buckets: ``minio_client.BUCKETS`` (apcl-raw, apcl-silver, apcl-gold, apcl-models, apcl-mlflow,
mlpipeline).
Versioning is enabled on ``apcl-raw`` only: Bronze is immutable (writes are conditional
creates, ``If-None-Match: *``) and versioning keeps the old bytes if anything ever overwrites.

Usage (endpoint and credentials from the environment, see .env.example)::

    set -a; . ./.env; set +a
    python scripts/init_object_store.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.platform.storage.minio_client import BUCKETS, ensure_buckets, get_client  # noqa: E402

VERSIONED = (BUCKETS["raw"],)


def init_object_store(client=None) -> dict[str, str]:
    """Ensure buckets, enable versioning on Bronze; returns {bucket: versioning status}."""
    client = client or get_client("admin")
    ensure_buckets(client)
    status: dict[str, str] = {}
    for name in BUCKETS.values():
        if name in VERSIONED:
            client.put_bucket_versioning(
                Bucket=name, VersioningConfiguration={"Status": "Enabled"})
        status[name] = client.get_bucket_versioning(Bucket=name).get("Status", "Off")
    return status


def main() -> int:
    status = init_object_store()
    for name, state in status.items():
        print(f"{name}: versioning={state}")
    bad = [b for b in VERSIONED if status.get(b) != "Enabled"]
    if bad:
        print(f"error: versioning not enabled on {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
