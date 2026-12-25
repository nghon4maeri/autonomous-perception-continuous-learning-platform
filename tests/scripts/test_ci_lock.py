"""requirements/ci-cpu.txt (GitHub Actions) stays in step with the development lock."""

import re
from pathlib import Path

REQ = Path(__file__).resolve().parents[2] / "requirements"


def _pins(name: str) -> dict[str, str]:
    return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^ ;\\\n]+)", (REQ / name).read_text(), re.M))


def test_ci_lock_is_cpu_torch_and_otherwise_the_development_versions():
    ci, dev = _pins("ci-cpu.txt"), _pins("dev-cu121.txt")
    for name in ("torch", "torchvision"):
        assert ci[name] == dev[name].replace("+cu121", "+cpu")
    differ = {n for n in ci.keys() & dev.keys() if ci[n] != dev[n]}
    assert differ == {"torch", "torchvision"}  # otherwise: make lock-ci
    assert not [n for n in ci if n.startswith("nvidia-c")]
    # what the gateway tests import: without these they skip
    assert {"httpx", "prometheus-client", "evidently"} <= ci.keys()
