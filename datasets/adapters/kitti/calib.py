"""KITTI calibration parsing and sensor -> ego extrinsics.

Coordinate-frame convention (owner decision, task APCL 1.6)
-----------------------------------------------------------
KITTI has no separate ego frame, so **ego = the Velodyne frame** (X forward, Y left,
Z up; right-handed, matches REP-103).

  * LiDAR extrinsic  (lidar -> ego)  = I4
  * Camera 2 extrinsic (cam2 -> ego) = inverse(T_velo->cam2_rect)

with, all 4x4 homogeneous:

  T_velo->cam0_rect = R0_rect(padded) . Tr_velo_to_cam(padded)
  T_velo->cam2_rect = T(t) . T_velo->cam0_rect,   t = inv(K) @ P2[:, 3],  K = P2[:, :3]

Derivation / sign of t: P2 = K [I | t], so P2[:,3] = K t. Projecting a rectified cam0
point x0 = (X, Y, Z) with P2 gives P2 [x0; 1] = K (x0 + t), i.e. the same pixel as K
applied to the cam2 point x0 + t. Hence point_cam2 = point_cam0 + t, and T(t) has +t in
column 3 (rows 0..2). This generalises the owner's t_x = P2[0,3] / P2[0,0], which is
exact only when P2[1,3] = P2[2,3] = 0 (P2[0,3] = fx*t_x + cx*t_z). On real KITTI
P2[1,3] ~ 0.216 and P2[2,3] ~ 0.0027, so the t_x-only form is off by ~2.3 mm in x and
drops t_y, t_z. The sign is whatever P2 says, never assumed. The camera frame of cam2
is X right, Y down, Z forward.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Tracking / pykitti key spellings -> detection key spellings.
_KEY_ALIASES = {
    "Tr_velo_cam": "Tr_velo_to_cam",
    "R_rect": "R0_rect",
    "Tr_imu_velo": "Tr_imu_to_velo",
}

_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def parse_kitti_calib_file(path: Path | str) -> dict[str, list[list[float]]]:
    """Parse a KITTI calibration file (detection or tracking) into matrices.

    Accepts both ``key: v1 v2 ...`` and ``key v1 v2 ...``. 9 numbers become a 3x3
    matrix, 12 numbers a 3x4 matrix. Keys are normalised (``Tr_velo_cam`` ->
    ``Tr_velo_to_cam``, ``R_rect`` -> ``R0_rect``, ``Tr_imu_velo`` -> ``Tr_imu_to_velo``).
    Any non-blank line that cannot be parsed is logged as a warning with its line
    number; nothing is skipped silently. Returns ``{}`` if the file does not exist.

    NOTE: the tracking calib text format is UNVERIFIED against an official sample
    (the official download needs a login). The accepted forms follow pykitti's
    ``read_calib_file``; ``scripts/verify_kitti.py`` confirms it on real data.
    """
    path = Path(path)
    if not path.exists():
        return {}
    calib: dict[str, list[list[float]]] = {}
    key_lines: dict[str, int] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if ":" in line:
            key, _, rest = line.partition(":")
            key = key.strip()
            tokens = rest.split()
        else:
            parts = line.split()
            key, tokens = parts[0], parts[1:]
        if not key or " " in key or not tokens or not all(_NUM_RE.match(t) for t in tokens):
            logger.warning("%s line %d: cannot parse calibration line %r", path, lineno, raw)
            continue
        nums = [float(t) for t in tokens]
        orig_key = key
        key = _KEY_ALIASES.get(key, key)
        if len(nums) == 12:
            mat = [nums[i * 4:(i + 1) * 4] for i in range(3)]
        elif len(nums) == 9:
            mat = [nums[i * 3:(i + 1) * 3] for i in range(3)]
        else:
            logger.warning(
                "%s line %d: key %r has %d numbers (expected 9 or 12); ignored",
                path, lineno, key, len(nums),
            )
            continue
        if key in calib:
            if calib[key] != mat:
                logger.warning(
                    "%s: line %d (%r) conflicts with line %d for normalised key %r; "
                    "keeping the first",
                    path, lineno, orig_key, key_lines[key], key,
                )
            continue
        calib[key] = mat
        key_lines[key] = lineno
    return calib


def kitti_extrinsics(
    calib: dict,
) -> tuple[list[list[float]] | None, list[list[float]] | None]:
    """Return ``(cam2_to_ego, lidar_to_ego)`` as 4x4 lists; ego = Velodyne frame.

    Frames: cam2 is the rectified camera-2 frame (X right, Y down, Z forward);
    ego/lidar is the Velodyne frame (X forward, Y left, Z up). See module docstring
    for the derivation. ``lidar_to_ego`` is always I4 (the caller only attaches it
    when the lidar frame exists). ``cam2_to_ego`` is None, with a logged warning,
    if R0_rect, Tr_velo_to_cam or P2 is missing or has the wrong shape.
    """
    lidar_to_ego = np.eye(4).tolist()

    def _get(key: str, rows: int, cols: int) -> np.ndarray | None:
        m = calib.get(key)
        try:
            arr = np.asarray(m, dtype=float)
        except (TypeError, ValueError):
            return None
        if m is None or arr.shape != (rows, cols):
            return None
        return arr

    r0 = _get("R0_rect", 3, 3)
    tr = _get("Tr_velo_to_cam", 3, 4)
    p2 = _get("P2", 3, 4)
    missing = [k for k, v in (("R0_rect", r0), ("Tr_velo_to_cam", tr), ("P2", p2)) if v is None]
    if missing:
        logger.warning(
            "KITTI calibration lacks usable %s; camera extrinsic_matrix will be None",
            ", ".join(missing),
        )
        return None, lidar_to_ego

    r0_h = np.eye(4)
    r0_h[:3, :3] = r0
    tr_h = np.eye(4)
    tr_h[:3, :] = tr
    try:
        for name, rot in (("R0_rect", r0), ("Tr_velo_to_cam", tr[:, :3])):
            if (not np.all(np.isfinite(rot)) or np.linalg.cond(rot) > 1e6
                    or abs(np.linalg.det(rot)) < 1e-9):
                logger.warning("KITTI %s is singular/ill-conditioned/non-finite; "
                               "camera extrinsic_matrix will be None", name)
                return None, lidar_to_ego
        if not np.all(np.isfinite(tr[:, 3])) or not np.all(np.isfinite(p2)):
            logger.warning("KITTI Tr_velo_to_cam/P2 has non-finite values; "
                           "camera extrinsic_matrix will be None")
            return None, lidar_to_ego
        t = np.linalg.solve(p2[:, :3], p2[:, 3])  # inv(K) @ P2[:,3]
        t_h = np.eye(4)
        t_h[:3, 3] = t
        velo_to_cam2 = t_h @ r0_h @ tr_h
        return np.linalg.inv(velo_to_cam2).tolist(), lidar_to_ego
    except np.linalg.LinAlgError as exc:
        logger.warning("KITTI calibration is singular (%s); camera extrinsic_matrix "
                       "will be None", exc)
        return None, lidar_to_ego
