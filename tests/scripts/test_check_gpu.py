"""scripts/check_gpu.py output parsing (no GPU needed)."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_gpu", Path(__file__).resolve().parents[2] / "scripts" / "check_gpu.py"
)
check_gpu = importlib.util.module_from_spec(_spec)
sys.modules["check_gpu"] = check_gpu  # dataclasses resolve the module by name
_spec.loader.exec_module(check_gpu)

LSMOD_NOUVEAU = """Module                  Size  Used by
nouveau              3096576  2
nvidia_wmi_ec_backlight  12288  0
drm_ttm_helper         16384  1 nouveau
"""
LSMOD_NVIDIA = """Module                  Size  Used by
nvidia_uvm           2093056  0
nvidia              14376960  1 nvidia_uvm
"""


def test_parse_nvidia_smi_ok():
    out = "NVIDIA GeForce RTX 4060 Laptop GPU, 620.73.04\n"
    assert check_gpu.parse_nvidia_smi(out) == ("NVIDIA GeForce RTX 4060 Laptop GPU", "620.73.04")


def test_parse_nvidia_smi_driver_not_loaded():
    out = ("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. "
           "Make sure that the latest NVIDIA driver is installed and running.\n")
    assert check_gpu.parse_nvidia_smi(out) is None


def test_parse_lsmod_skips_header_and_matches_exact_names():
    mods = check_gpu.parse_lsmod(LSMOD_NOUVEAU)
    assert "Module" not in mods
    assert "nouveau" in mods
    assert "nvidia" not in mods  # nvidia_wmi_ec_backlight is not the driver


def test_modules_fail_while_nouveau_loaded():
    c = check_gpu.check_modules(check_gpu.parse_lsmod(LSMOD_NOUVEAU))
    assert not c.ok and "MISSING" in c.detail and "LOADED" in c.detail


def test_modules_pass_with_nvidia_only():
    assert check_gpu.check_modules(check_gpu.parse_lsmod(LSMOD_NVIDIA)).ok


def test_main_exit_code_reflects_checks(monkeypatch, capsys):
    monkeypatch.setattr(check_gpu, "run_checks", lambda: [check_gpu.Check("x", False, "bad")])
    assert check_gpu.main([]) == 1
    assert "GPU NOT READY" in capsys.readouterr().out
    monkeypatch.setattr(check_gpu, "run_checks", lambda: [check_gpu.Check("x", True, "good")])
    assert check_gpu.main(["--json"]) == 0
