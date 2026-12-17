"""Processes validated frames from Bronze → Silver (apcl-silver).

Validation via datasets.adapters.validation.validate_sensor_frame() is
MANDATORY before any Silver write — zero issues required per dataset-integrity rules.
"""

import dataclasses
import io
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from datasets.adapters.validation import validate_sensor_frame

from .minio_client import BUCKETS, get_client

logger = logging.getLogger(__name__)


@dataclass
class SilverWriteResult:
    key: str
    size_bytes: int
    validation_issues: list[str]
    object_uri: str = ""  # s3://apcl-silver/<key> (MinIO location)


@dataclass
class SilverProcessor:
    """Writes validated, normalized frames to apcl-silver.

    Key layout: {dataset_id}/{split}/{sequence_id}/{frame_id}.json
    """

    dataset_id: str
    split: str  # "train" | "val" | "test"
    _bucket: str = field(init=False, default=BUCKETS["silver"])

    def write_frame(
        self,
        frame: Any,
        sequence_id: str,
        frame_id: str,
        validate_fn: Callable[[Any], list[str]] = validate_sensor_frame,
    ) -> SilverWriteResult:
        """Write a validated SensorFrame to Silver. Raises ValueError if validation fails.

        Validation is mandatory (dataset-integrity rule): the default is
        ``validate_sensor_frame``; a custom ``validate_fn`` may add checks but cannot be None.
        """
        if validate_fn is None:
            raise ValueError("validate_fn cannot be None — Silver writes must be validated")
        issues: list[str] = validate_fn(frame)
        if issues:
            raise ValueError(
                f"Silver write rejected for {sequence_id}/{frame_id} — "
                f"validation failed: {issues}"
            )

        # Serialize: dataclasses (SensorFrame) → nested dict; pydantic v2 → model_dump()
        if dataclasses.is_dataclass(frame) and not isinstance(frame, type):
            payload = dataclasses.asdict(frame)
        elif hasattr(frame, "model_dump"):
            payload = frame.model_dump()
        elif hasattr(frame, "dict"):
            payload = frame.dict()
        else:
            payload = vars(frame)

        data = json.dumps(payload, default=str).encode()
        key = f"{self.dataset_id}/{self.split}/{sequence_id}/{frame_id}.json"

        client = get_client()
        client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=io.BytesIO(data),
            ContentLength=len(data),
            Metadata={
                "dataset_id": self.dataset_id,
                "split": self.split,
                "sequence_id": sequence_id,
                "frame_id": frame_id,
                "object_uri": f"s3://{self._bucket}/{key}",
                "written_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info("Silver write: %s (%d bytes)", key, len(data))
        return SilverWriteResult(key=key, size_bytes=len(data), validation_issues=issues,
                                  object_uri=f"s3://{self._bucket}/{key}")
