"""Writes raw sensor data to the Bronze (apcl-raw) tier.

Objects are keyed by content hash so ingestion is idempotent — writing the
same bytes twice returns the same key without creating a duplicate object.
Bronze objects are immutable after creation; never overwrite, always version.
"""

import hashlib
import io
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .minio_client import BUCKETS, get_client

logger = logging.getLogger(__name__)


@dataclass
class BronzeWriteResult:
    key: str
    content_hash: str
    size_bytes: int
    already_existed: bool
    object_uri: str = ""  # s3://apcl-raw/<key> (MinIO location; not a SensorFrame URI)


@dataclass
class BronzeWriter:
    """Writes raw data to apcl-raw with content-addressed keys.

    Key layout:  {dataset_id}/{source}/{YYYY-MM-DD}/{content_hash[:8]}/{filename}
    """

    dataset_id: str
    source: str = "real"  # "real" | "carla"
    _bucket: str = field(init=False, default=BUCKETS["raw"])

    def write_bytes(self, data: bytes, filename: str, metadata: dict[str, str] | None = None) -> BronzeWriteResult:
        content_hash = hashlib.sha256(data).hexdigest()
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = f"{self.dataset_id}/{self.source}/{date_str}/{content_hash[:8]}/{filename}"

        client = get_client()

        try:
            client.head_object(Bucket=self._bucket, Key=key)
            logger.debug("Bronze object already exists, skipping write: %s", key)
            return BronzeWriteResult(key=key, content_hash=content_hash, size_bytes=len(data), already_existed=True,
                                    object_uri=f"s3://{self._bucket}/{key}")
        except client.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] != "404":
                raise

        extra_args: dict[str, Any] = {
            "Metadata": {
                "content_hash": content_hash,
                "dataset_id": self.dataset_id,
                "source": self.source,
                "ingest_timestamp": datetime.now(timezone.utc).isoformat(),
                **(metadata or {}),
            }
        }

        client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=io.BytesIO(data),
            ContentLength=len(data),
            **extra_args,
        )
        logger.info("Bronze write: %s (%d bytes)", key, len(data))
        return BronzeWriteResult(key=key, content_hash=content_hash, size_bytes=len(data), already_existed=False,
                                  object_uri=f"s3://{self._bucket}/{key}")

    def write_json(self, obj: Any, filename: str, metadata: dict[str, str] | None = None) -> BronzeWriteResult:
        data = json.dumps(obj, separators=(",", ":")).encode()
        return self.write_bytes(data, filename, metadata)
