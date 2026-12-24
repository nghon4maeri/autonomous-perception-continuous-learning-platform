"""Run the distributed training check on minikube: a TrainJob with two CPU workers (gloo) in the GPU queue.

    scripts/k8s_install_training.sh
    python scripts/ddp_smoke.py --image "$(scripts/build_train_image.sh)"

Exit 0 when both workers report success from different pods. The TrainJob is removed at the end.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.kueue_smoke import items, kubectl  # noqa: E402
from scripts.run_trainjob import delete_trainjob, exit_on_signals, pod_log  # noqa: E402
from src.platform.training.trainjob import build_trainjob, outcome  # noqa: E402

NAME = "ddp-smoke"
WORKERS = 2


def workers_ok(log: str) -> bool:
    """Every rank reported success, each from its own pod."""
    found = re.findall(rf"^OK: worker (\d+) of {WORKERS} on (\S+),", log, re.M)
    return {int(r) for r, _ in found} == set(range(WORKERS)) and len({h for _, h in found}) == WORKERS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True, help="tag printed by scripts/build_train_image.sh")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()
    exit_on_signals()
    job = build_trainjob(NAME, args.image, runtime="ddp-gloo", deadline_s=args.timeout)
    try:
        kubectl("create", "-f", "-", stdin=json.dumps(job))
        deadline, ended = time.monotonic() + args.timeout, None
        while ended is None and time.monotonic() < deadline:
            time.sleep(2)
            ended = next((outcome(j) for j in items("trainjobs") if j["metadata"]["name"] == NAME), None)
        log = pod_log(NAME)
        print(log.strip())
        print(f"TrainJob: {ended or 'not finished in time'}")
    finally:
        deleted = delete_trainjob(NAME)
    return 0 if ended == "Complete" and workers_ok(log) and deleted else 1


if __name__ == "__main__":
    raise SystemExit(main())
