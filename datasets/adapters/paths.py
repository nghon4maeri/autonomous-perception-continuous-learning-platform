"""Dataset root resolution: explicit CLI path > $APCL_DATA_ROOT/<layout>.

Datasets live outside the repo (large, licensed). On the dev laptop `/` has little free
space, so put them under /home, e.g. ``APCL_DATA_ROOT=/home/<user>/datasets``.

Layout below ``$APCL_DATA_ROOT`` (one entry per adapter dataset id):

    kitti/object      KITTI 2D/3D object detection (training/, testing/, ImageSets/)
    kitti/tracking    KITTI tracking (training/, testing/, seqmaps)
    carla             CARLA recordings (one directory per run)
    bdd100k           BDD100K (archives/ as downloaded, images/train unpacked)
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "APCL_DATA_ROOT"

DATASET_SUBDIRS: dict[str, str] = {
    "kitti": "kitti/object",
    "kitti_tracking": "kitti/tracking",
    "carla": "carla",
    "bdd100k": "bdd100k",
}


def resolve_dataset_root(dataset_id: str, explicit: str | Path | None = None) -> Path:
    """Return the dataset root: ``explicit`` if given, else ``$APCL_DATA_ROOT/<subdir>``.

    Raises ValueError for an unknown dataset id and FileNotFoundError (with guidance)
    when neither an explicit path nor the env var is available.
    """
    if explicit is not None:
        return Path(explicit).expanduser()
    if dataset_id not in DATASET_SUBDIRS:
        raise ValueError(f"unknown dataset id {dataset_id!r}; known: {sorted(DATASET_SUBDIRS)}")
    base = os.environ.get(ENV_VAR)
    if not base:
        raise FileNotFoundError(
            f"no root for {dataset_id!r}: pass --root or set {ENV_VAR} "
            f"(expected layout: ${ENV_VAR}/{DATASET_SUBDIRS[dataset_id]})"
        )
    return Path(base).expanduser() / DATASET_SUBDIRS[dataset_id]
