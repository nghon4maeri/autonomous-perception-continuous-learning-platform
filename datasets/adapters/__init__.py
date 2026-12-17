"""APCL dataset adapters.

Each adapter converts a dataset's native format to the canonical SensorFrame schema.
Import individual adapters directly to avoid importing all optional dependencies.
"""

from .base import DatasetAdapter
from .schema import (
    Annotation,
    BoundingBox2D,
    BoundingBox3D,
    CameraData,
    GPSData,
    IMUData,
    LiDARData,
    RadarData,
    SensorFrame,
    SensorType,
)

__all__ = [
    "DatasetAdapter",
    "SensorFrame",
    "CameraData",
    "LiDARData",
    "RadarData",
    "IMUData",
    "GPSData",
    "Annotation",
    "BoundingBox2D",
    "BoundingBox3D",
    "SensorType",
]
