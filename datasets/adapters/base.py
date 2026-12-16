"""Abstract base class for all APCL dataset adapters.

Each dataset adapter must subclass DatasetAdapter and implement every
abstract method. The adapter is responsible for:
  1. Reading the dataset from its native on-disk format.
  2. Converting each sample to canonical SensorFrame objects.
  3. Never loading the full dataset into RAM (use generators / lazy loading).
  4. Reporting missing modalities as None, not fabricated data.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .schema import Annotation, SensorFrame


class DatasetAdapter(ABC):
    """Base interface for all APCL dataset adapters."""

    def __init__(self, root: Path, split: str = "train", profile: str = "local-dev"):
        """
        Args:
            root:    Root directory of the dataset on disk.
            split:   "train" | "val" | "test". Always split by sequence/scene,
                     never by individual frame.
            profile: "local-dev" | "local-gpu" | "cloud-scale".
                     Adapters may use this to cap sample counts or image resolution.
        """
        self.root = Path(root)
        self.split = split
        self.profile = profile
        self._validate_root()

    def _validate_root(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.root}. "
                f"Download the dataset first (see datasets/manifests/{self.dataset_id}.yaml)."
            )

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def dataset_id(self) -> str:
        """Short lowercase identifier, e.g. 'kitti', 'nuscenes'."""

    @property
    @abstractmethod
    def dataset_version(self) -> str:
        """Dataset version string, e.g. '1.0', 'v1.0-trainval'."""

    # ------------------------------------------------------------------
    # Sequence API — always split at sequence level, never frame level
    # ------------------------------------------------------------------

    @abstractmethod
    def list_sequences(self) -> List[str]:
        """Return sequence IDs for the current split.

        Sequences are the atomic unit of splitting. Never mix adjacent
        sequences across train/val/test to prevent data leakage.
        """

    @abstractmethod
    def num_frames(self, sequence_id: str) -> int:
        """Return the number of frames in the given sequence."""

    # ------------------------------------------------------------------
    # Frame iteration — lazy, one frame at a time
    # ------------------------------------------------------------------

    @abstractmethod
    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        """Yield SensorFrame objects for every frame in the sequence.

        Implementations must be lazy — do not preload all frames.
        Large binary data (images, point clouds) must be referenced by
        URI, not embedded in the dataclass.
        """

    def iter_all_frames(self) -> Iterator[SensorFrame]:
        """Iterate over all frames in all sequences for the current split."""
        for seq_id in self.list_sequences():
            yield from self.iter_frames(seq_id)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    @abstractmethod
    def get_calibration(self, sequence_id: str) -> Dict:
        """Return a dict with sensor calibration matrices for the sequence.

        Keys should follow the convention:
          "cam_{name}_intrinsic"    — 3×3 list
          "cam_{name}_extrinsic"    — 4×4 list (sensor → ego)
          "lidar_extrinsic"         — 4×4 list
          "radar_{name}_extrinsic"  — 4×4 list
        """

    # ------------------------------------------------------------------
    # Class mapping
    # ------------------------------------------------------------------

    @abstractmethod
    def class_names(self) -> List[str]:
        """Return class names indexed by class_id."""

    def class_id(self, name: str) -> int:
        names = self.class_names()
        if name not in names:
            raise ValueError(f"Unknown class '{name}' in {self.dataset_id}.")
        return names.index(name)

    # ------------------------------------------------------------------
    # Profile-aware sample limiting (for local-dev)
    # ------------------------------------------------------------------

    @property
    def max_sequences(self) -> Optional[int]:
        """Return a cap on sequences for quick iteration, or None for no cap."""
        caps = {"local-dev": 5, "local-gpu": None, "cloud-scale": None}
        return caps.get(self.profile)

    def list_sequences_capped(self) -> List[str]:
        """Return sequences, capped by profile for local-dev runs."""
        seqs = self.list_sequences()
        cap = self.max_sequences
        return seqs[:cap] if cap is not None else seqs

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------

    def compute_split_hash(self) -> str:
        """Deterministic hash of (dataset_id, version, split, sequence list).

        Store this in MLflow to record exactly which data was used.
        """
        payload = {
            "dataset_id": self.dataset_id,
            "version": self.dataset_version,
            "split": self.split,
            "sequences": sorted(self.list_sequences()),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        try:
            n_seq = len(self.list_sequences())
        except Exception:
            n_seq = "?"
        return (
            f"{self.__class__.__name__}("
            f"id={self.dataset_id!r}, "
            f"version={self.dataset_version!r}, "
            f"split={self.split!r}, "
            f"profile={self.profile!r}, "
            f"sequences={n_seq})"
        )
