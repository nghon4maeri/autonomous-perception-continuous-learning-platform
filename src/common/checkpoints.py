"""Checkpoints that outlive the machine of a training: one archive per command, replaced after every epoch.

scripts/kaggle_entry.py names the folder of a command in $APCL_CHECKPOINTS. The training writes there, scripts/colab_job.py
fetches the archive while the job runs, and a new session gets it back in the same folder. Without the variable nothing is
written. Only the standard library is used, because colab_job.py reads the archives too.

A continued training is not the same as one that was never stopped: the random numbers start again, and Ultralytics goes on from
its averaged weights in half precision. Its run has the tag ``resumed_from_epoch``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ENV = "APCL_CHECKPOINTS"
ARCHIVE, MARKER = "checkpoint.tar", "checkpoint.json"  # the marker is small: it tells whether the archive is worth a download
STATE = "state.json"  # the last member of the archive, so an archive that has it is complete


def key_of(settings: Mapping) -> str:
    """Identifies a training: a checkpoint is only used by one with the same settings and data."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def read_state(archive: Path) -> dict | None:
    """``{"epoch": finished epochs, "key": ...}``, or None when there is no archive or it is cut off."""
    try:
        with tarfile.open(archive) as tar:
            return json.loads(tar.extractfile(STATE).read())
    except (OSError, KeyError, ValueError, tarfile.TarError):
        return None


@dataclass(frozen=True)
class Checkpoints:
    folder: Path
    key: str

    @classmethod
    def from_env(cls, key: str) -> Checkpoints | None:
        return cls(Path(folder), key) if (folder := os.getenv(ENV)) else None

    def save(self, epoch: int, files: list[Path]) -> None:
        """``epoch``: number of finished epochs. A reader sees the old archive or the new one, never a part."""
        self.folder.mkdir(parents=True, exist_ok=True)
        state = json.dumps({"epoch": epoch, "key": self.key}).encode()
        part = self.folder / f"{ARCHIVE}.part"
        with tarfile.open(part, "w") as tar:
            for path in files:
                tar.add(path, path.name)
            info = tarfile.TarInfo(STATE)
            info.size = len(state)
            tar.addfile(info, io.BytesIO(state))
        part.replace(self.folder / ARCHIVE)
        marker = self.folder / f"{MARKER}.part"
        marker.write_bytes(state)
        marker.replace(self.folder / MARKER)

    def restore(self, target: Path) -> int:
        """Unpack the files into ``target``. -> number of finished epochs, 0 when there is nothing to go on from"""
        archive = self.folder / ARCHIVE
        if not archive.exists():
            return 0
        state = read_state(archive)
        if state is None:
            raise ValueError(f"{archive} is cut off")
        if state["key"] != self.key:  # neither start again in silence nor mix two trainings
            raise ValueError(f"{archive} belongs to a training with other settings or data")
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target, [m for m in tar.getmembers() if m.name != STATE], filter="data")
        return state["epoch"]
