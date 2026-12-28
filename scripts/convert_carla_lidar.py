#!/usr/bin/env python
"""Write right-handed copies of the recorded CARLA scans, which Silver and the fusion accept.

    python scripts/convert_carla_lidar.py --root ~/datasets/carla
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.adapters.carla.lidar import RAW, convert_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path, help="folder with <scenario>/<run>/lidar")
    root = ap.parse_args(argv).root
    runs = sorted(p.parent for p in root.glob(f"*/*/{RAW}") if p.is_dir())
    if not runs:
        ap.error(f"{root}: no recording with scans")
    for run in runs:
        print(f"{run.relative_to(root)}: {convert_run(run)} scans converted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
