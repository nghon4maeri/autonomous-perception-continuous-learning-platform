"""The image of live fusion (configs/docker/fusion.Dockerfile): it holds what the program needs, and nothing else. Nothing is built here."""

import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DOCKER = REPO / "configs" / "docker"
_LOADED = """
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import scripts.run_live_fusion as program
rig = program.Rig.load(Path("configs/fusion/kitti_0926.yaml"))
rig.to_camera(), rig.live_config()
print(json.dumps({m: getattr(sys.modules[m], "__file__", None) for m in sys.modules}))
"""


@pytest.fixture(scope="module")
def loaded() -> dict[str, str | None]:
    out = subprocess.run([sys.executable, "-c", _LOADED], cwd=REPO, capture_output=True, text=True, check=True, timeout=60)
    return json.loads(out.stdout.splitlines()[-1])


def _allowed() -> list[str]:
    lines = (DOCKER / "fusion.Dockerfile.dockerignore").read_text().split("\n")
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*" and all(r.startswith("!") for r in rules[1:])  # an allow-list
    return [r[1:] for r in rules[1:]]


def _enters(file: str) -> bool:
    """As Docker reads the rules: ``*`` stays in one folder."""
    path = PurePosixPath(file)
    return any(PurePosixPath(rule).parent == path.parent and fnmatch(path.name, PurePosixPath(rule).name) for rule in _allowed())


def test_every_module_of_live_fusion_is_in_the_image(loaded):
    own = {str(Path(f).resolve().relative_to(REPO)) for f in loaded.values() if f and Path(f).resolve().is_relative_to(REPO)}
    assert "src/fusion/live.py" in own
    assert [f for f in own if not _enters(f)] == []
    assert not _enters("src/platform/serving/gateway.py")


def test_live_fusion_needs_no_large_library(loaded):
    assert not {"torch", "cv2", "mlflow", "ultralytics", "pandas", "boto3"} & loaded.keys()


def test_allow_list_names_code_and_schemas_only():
    assert all(r.endswith((".py", ".json")) or r == "requirements/fusion.txt" for r in _allowed())


def test_lock_file_has_the_tested_versions():
    def pins(name: str) -> dict[str, str]:
        return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^ ;\\\n]+)", (REPO / "requirements" / name).read_text(), re.M))

    image, ci = pins("fusion.txt"), pins("ci-cpu.txt")
    assert {"scipy", "confluent-kafka", "pydantic"} <= image.keys()
    assert {n: v for n, v in image.items() if ci.get(n) != v} == {}  # otherwise: make lock-fusion


def test_base_images_are_pinned():
    froms = re.findall(r"^FROM (\S+)", (DOCKER / "fusion.Dockerfile").read_text(), re.M)
    assert froms and all("@sha256:" in f for f in froms)


def test_kafka_is_open_to_this_machine_only():
    """It has no login."""
    services = yaml.safe_load((DOCKER / "kafka-compose.yml").read_text())["services"]
    ports = [port for service in services.values() for port in service.get("ports", [])]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
