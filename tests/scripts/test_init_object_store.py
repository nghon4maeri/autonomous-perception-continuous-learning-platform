"""scripts/init_object_store.py: buckets + versioning on Bronze only (ADR-020)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("init_object_store", ROOT / "scripts/init_object_store.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeS3:
    def __init__(self, existing=()):
        self.buckets = set(existing)
        self.versioning: dict[str, str] = {}

    def head_bucket(self, Bucket):  # noqa: N803 (boto3 names)
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket")

    def create_bucket(self, Bucket):  # noqa: N803
        self.buckets.add(Bucket)

    def put_bucket_versioning(self, Bucket, VersioningConfiguration):  # noqa: N803
        self.versioning[Bucket] = VersioningConfiguration["Status"]

    def get_bucket_versioning(self, Bucket):  # noqa: N803
        return {"Status": self.versioning[Bucket]} if Bucket in self.versioning else {}


def test_creates_all_buckets_and_versions_bronze_only():
    mod = _load()
    s3 = FakeS3(existing={"apcl-silver"})
    status = mod.init_object_store(s3)
    assert s3.buckets == {"apcl-raw", "apcl-silver", "apcl-gold", "apcl-models", "apcl-mlflow",
                          "mlpipeline"}
    assert status["apcl-raw"] == "Enabled"
    assert {b for b, s in status.items() if s != "Off"} == {"apcl-raw"}


def test_idempotent():
    mod = _load()
    s3 = FakeS3()
    assert mod.init_object_store(s3) == mod.init_object_store(s3)
