"""Per-deployment latency_spike parameters (floor, k) for the log monitor.

The floor and k are deployment properties (a CPU gateway and a GPU InferenceService have
different latency budgets), so they live in ``configs/monitoring/latency_spike.yaml`` instead
of the code. Resolution order for each value: explicit argument (CLI) > deployment entry in the
YAML > error. The deployment is ``deployment`` or ``$APCL_DEPLOYMENT`` or the file's
``default``; the file is ``path`` or ``$APCL_LATENCY_SPIKE_CONFIG`` or the repo default.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEPLOYMENT_ENV = "APCL_DEPLOYMENT"
CONFIG_ENV = "APCL_LATENCY_SPIKE_CONFIG"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/monitoring/latency_spike.yaml"


@dataclass(frozen=True)
class LatencyProfile:
    deployment: str
    mad_k: float
    latency_floor_ms: float | None  # None = no floor
    source: str  # config path it came from

    def __post_init__(self) -> None:
        if not (_finite_number(self.mad_k) and self.mad_k > 0):
            raise ValueError(f"{self.deployment}: mad_k must be a finite number > 0, "
                             f"got {self.mad_k!r}")
        f = self.latency_floor_ms
        if f is not None and not (_finite_number(f) and f >= 0):
            raise ValueError(f"{self.deployment}: latency_floor_ms must be a finite number >= 0 "
                             f"or null, got {f!r}")


def _finite_number(x: Any) -> bool:
    """int/float but not bool (YAML `true` is a bool, and bool is an int subclass), finite
    (YAML `.inf`/`.nan` parse to float inf/nan)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_latency_profile(
    deployment: str | None = None, path: str | Path | None = None,
) -> LatencyProfile:
    """Read one deployment's floor and k. Raises ValueError for unknown/malformed entries and
    FileNotFoundError if the config file is missing (no silent fallback to code constants)."""
    cfg_path = Path(path or os.getenv(CONFIG_ENV) or DEFAULT_CONFIG)
    data: Any = yaml.safe_load(cfg_path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("deployments"), dict):
        raise ValueError(f"{cfg_path}: expected a mapping with 'deployments'")
    name = deployment or os.getenv(DEPLOYMENT_ENV) or data.get("default")
    if not name:
        raise ValueError(f"{cfg_path}: no deployment given and no 'default'")
    entry = data["deployments"].get(name)
    if not isinstance(entry, dict):
        known = ", ".join(sorted(data["deployments"]))
        raise ValueError(f"{cfg_path}: unknown deployment {name!r} (known: {known})")
    missing = {"mad_k", "latency_floor_ms"} - entry.keys()
    if missing:
        raise ValueError(f"{cfg_path}: deployment {name!r} lacks {sorted(missing)}")
    return LatencyProfile(name, entry["mad_k"], entry["latency_floor_ms"], str(cfg_path))
