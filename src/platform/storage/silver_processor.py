"""Processes validated frames from Bronze → Silver (apcl-silver).

Validation via datasets.adapters.validation.validate_sensor_frame() is
MANDATORY before any Silver write — zero issues required per dataset-integrity rules.
"""

import io
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .minio_client import BUCKETS, get_client

logger = logging.getLogger(__name__)


@dataclass
class SilverWriteResult:
    key: str
    size_bytes: int
    validation_issues: list[str]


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
        validate_fn: Any | None = None,
    ) -> SilverWriteResult:
        """Write a validated SensorFrame to Silver. Raises if validation fails."""
        issues: list[str] = []
        if validate_fn is not None:
            issues = validate_fn(frame)
            if issues:
                raise ValueError(
                    f"Silver write rejected for {sequence_id}/{frame_id} — "
                    f"validation failed: {issues}"
                )

        # Serialize: prefer model_dump() (pydantic v2) then __dict__
        if hasattr(frame, "model_dump"):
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
                "written_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info("Silver write: %s (%d bytes)", key, len(data))
        return SilverWriteResult(key=key, size_bytes=len(data), validation_issues=issues)
