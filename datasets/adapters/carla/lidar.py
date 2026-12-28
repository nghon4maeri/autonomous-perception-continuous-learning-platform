"""CARLA scans in the right-handed LiDAR frame.

``record_carla.py`` keeps the scans as the simulator gives them: left-handed, Y to the right. They stay untouched in ``lidar/``.
This writes a copy of each into ``lidar_ros/`` with Y turned to the left; ``CARLAAdapter`` uses the copy when there is one, and
only then calls the scan ``lidar``:

    python scripts/convert_carla_lidar.py --root ~/datasets/carla
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RAW, CONVERTED = "lidar", "lidar_ros"
_POINT_BYTES = 16  # float32 x, y, z, intensity
_COMPARED_BYTES = 256 * _POINT_BYTES


def to_right_handed(content: bytes) -> bytes:
    """Frame in: the sensor in CARLA (X forward, Y right, Z up). Frame out: lidar (X forward, Y left, Z up)."""
    if len(content) % _POINT_BYTES:
        raise ValueError(f"{len(content)} bytes is not a whole number of points ({_POINT_BYTES} bytes each)")
    points = np.frombuffer(content, dtype="<f4").reshape(-1, 4).copy()
    points[:, 1] *= -1
    return points.tobytes()


def converted_scan(raw: Path) -> Path | None:
    """The right-handed copy of a scan, None if there is none or if it does not belong to this scan: recorded again after it,
    or a file that was copied without turning Y. The first points are compared, which is enough for both."""
    copy = raw.parent.parent / CONVERTED / raw.name
    if not copy.is_file():
        return None
    a, b = raw.stat(), copy.stat()
    if a.st_size != b.st_size or a.st_size % _POINT_BYTES or b.st_mtime_ns < a.st_mtime_ns:
        return None
    with raw.open("rb") as r, copy.open("rb") as c:
        same = to_right_handed(r.read(_COMPARED_BYTES)) == c.read(_COMPARED_BYTES)
    return copy if same else None


def convert_run(run: Path) -> int:
    """Convert the scans of a recording that have no copy yet; returns their number."""
    done = 0
    for raw in sorted((run / RAW).glob("*.bin")):
        if converted_scan(raw) is not None:
            continue
        copy = run / CONVERTED / raw.name
        copy.parent.mkdir(exist_ok=True)
        try:
            content = to_right_handed(raw.read_bytes())
        except ValueError as e:
            raise ValueError(f"{raw}: {e}") from e
        part = copy.with_suffix(".part")
        part.write_bytes(content)
        os.replace(part, copy)
        done += 1
    return done
