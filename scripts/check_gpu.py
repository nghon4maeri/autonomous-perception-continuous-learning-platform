#!/usr/bin/env python3
"""Read-only GPU readiness check for APCL (blocker B1). No sudo, changes nothing.

Checks, in order:
  1. nvidia-smi answers and reports a GPU + driver version
  2. kernel modules: ``nvidia`` loaded, ``nouveau`` not loaded
  3. torch.cuda.is_available(), device name, and a small matmul on CUDA that matches CPU

Exit code 0 only if every check passes. On failure, the next diagnostic commands to run
(read-only) are printed; fixing the driver is an owner action.

Usage:  python scripts/check_gpu.py [--json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

DIAGNOSE_HINT = (
    "Read-only diagnosis:  journalctl -k -b | grep -iE 'nvidia|verif|lockdown' ;  "
    "mokutil --sb-state ;  lsmod | grep -E 'nvidia|nouveau'"
)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def parse_nvidia_smi(output: str) -> tuple[str, str] | None:
    """Parse ``nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`` output.

    Returns (gpu_name, driver_version) of the first GPU, or None when the output is an
    error message (e.g. "NVIDIA-SMI has failed because it couldn't communicate ...").
    """
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and all(parts) and "failed" not in line.lower():
            return parts[0], parts[1]
    return None


def parse_lsmod(output: str) -> set[str]:
    """Module names from ``lsmod`` output (header line skipped)."""
    names = set()
    for line in output.strip().splitlines()[1:]:
        fields = line.split()
        if fields:
            names.add(fields[0])
    return names


def check_modules(modules: set[str]) -> Check:
    has_nvidia = "nvidia" in modules
    has_nouveau = "nouveau" in modules
    ok = has_nvidia and not has_nouveau
    detail = f"nvidia={'loaded' if has_nvidia else 'MISSING'}, nouveau={'LOADED' if has_nouveau else 'not loaded'}"
    return Check("kernel modules", ok, detail)


def _run(cmd: list[str]) -> tuple[int, str]:
    if shutil.which(cmd[0]) is None:
        return 127, f"{cmd[0]} not found in PATH"
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return proc.returncode, (proc.stdout + proc.stderr)


def check_nvidia_smi() -> Check:
    code, out = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    parsed = parse_nvidia_smi(out) if code == 0 else None
    if parsed is None:
        return Check("nvidia-smi", False, out.strip().splitlines()[0] if out.strip() else f"exit {code}")
    return Check("nvidia-smi", True, f"{parsed[0]}, driver {parsed[1]}")


def check_torch_cuda() -> Check:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - env problem
        return Check("torch CUDA", False, f"torch not importable: {exc}")
    if not torch.cuda.is_available():
        return Check("torch CUDA", False, f"torch {torch.__version__}: cuda.is_available() = False")
    name = torch.cuda.get_device_name(0)
    a = torch.randn(256, 256)
    b = torch.randn(256, 256)
    gpu = (a.cuda() @ b.cuda()).cpu()
    ok = bool(torch.allclose(gpu, a @ b, rtol=1e-3, atol=1e-3))
    return Check("torch CUDA", ok, f"torch {torch.__version__} (CUDA {torch.version.cuda}), {name}, matmul {'ok' if ok else 'MISMATCH'}")


def run_checks() -> list[Check]:
    checks = [check_nvidia_smi()]
    code, out = _run(["lsmod"])
    checks.append(check_modules(parse_lsmod(out)) if code == 0 else Check("kernel modules", False, out.strip()))
    checks.append(check_torch_cuda())
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    args = ap.parse_args(argv)
    checks = run_checks()
    ok = all(c.ok for c in checks)
    if args.json:
        print(json.dumps({"ok": ok, "checks": [asdict(c) for c in checks]}, indent=2))
    else:
        for c in checks:
            print(f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
        print("GPU READY — profile local-gpu allowed" if ok else f"GPU NOT READY. {DIAGNOSE_HINT}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
