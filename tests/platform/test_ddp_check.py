"""The DDP check itself: passes with two gloo workers, fails when a worker trains on the wrong data."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TORCHRUN = [sys.executable, "-m", "torch.distributed.run", "--standalone"]


def _run(nproc: int, *module: str) -> subprocess.CompletedProcess[str]:
    cmd = [*TORCHRUN, "--nproc-per-node", str(nproc), *module]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=120)


def test_two_workers_agree_with_one_process():
    r = _run(2, "-m", "src.platform.training.ddp_check")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.count("OK: worker") == 2


def test_one_worker_is_not_accepted_as_proof():
    r = _run(1, "-m", "src.platform.training.ddp_check")
    assert r.returncode != 0
    assert "only one worker" in r.stderr


def test_wrong_shard_is_detected(tmp_path):
    script = tmp_path / "wrong_shard.py"
    script.write_text(
        "import torch.distributed as dist\n"
        "from src.platform.training import ddp_check\n"
        "dist.init_process_group('gloo')\n"
        "ddp_check.check(0, dist.get_world_size())\n"  # every worker takes the first shard
    )
    r = subprocess.run(
        [*TORCHRUN, "--nproc-per-node", "2", str(script)],
        cwd=REPO, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=120,
    )
    assert r.returncode != 0
    assert "gradient differs" in r.stderr
