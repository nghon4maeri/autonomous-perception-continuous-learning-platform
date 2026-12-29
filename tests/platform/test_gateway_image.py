"""The gateway image (configs/docker/gateway.Dockerfile): small, and only with what may be public. Nothing is built here."""

import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

import pytest

REPO = Path(__file__).resolve().parents[2]
DOCKER = REPO / "configs" / "docker"
_LOADED = """
import json, sys
sys.path.insert(0, ".")
import scripts.serve_gateway, scripts.run_camera_detector, cv2, onnxruntime, websockets
print(json.dumps({m: getattr(sys.modules[m], "__file__", None) for m in sys.modules}))
"""


@pytest.fixture(scope="module")
def loaded() -> dict[str, str | None]:
    import json

    pytest.importorskip("fastapi")
    out = subprocess.run([sys.executable, "-c", _LOADED], cwd=REPO, capture_output=True, text=True, check=True, timeout=60)
    return json.loads(out.stdout.splitlines()[-1])


def _allowed() -> list[str]:
    lines = (DOCKER / "gateway.Dockerfile.dockerignore").read_text().split("\n")
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*" and all(r.startswith("!") for r in rules[1:])  # an allow-list
    return [r[1:] for r in rules[1:]]


def test_gateway_does_not_load_the_training_libraries(loaded):
    assert not {"torch", "mlflow", "ultralytics", "pandas"} & loaded.keys()


def _enters(file: str) -> bool:
    """As Docker reads the rules: ``*`` stays in one folder."""
    path = PurePosixPath(file)
    return any(PurePosixPath(rule).parent == path.parent and fnmatch(path.name, PurePosixPath(rule).name) for rule in _allowed())


def test_every_module_of_the_gateway_is_in_the_image(loaded):
    own = {str(Path(f).resolve().relative_to(REPO)) for f in loaded.values() if f and Path(f).resolve().is_relative_to(REPO)}
    assert "src/platform/serving/gateway.py" in own
    assert [f for f in own if not _enters(f)] == []
    assert "scripts/run_camera_detector.py" in own and not _enters("src/fusion/live.py")


def test_allow_list_names_code_and_schemas_only():
    assert all(r.endswith((".py", ".json")) or r == "requirements/gateway.txt" for r in _allowed())


def test_lock_file_has_the_tested_versions():
    def pins(name: str) -> dict[str, str]:
        return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^ ;\\\n]+)", (REPO / "requirements" / name).read_text(), re.M))

    image, ci = pins("gateway.txt"), pins("ci-cpu.txt")
    assert "websockets" in image  # without it uvicorn answers 404 on /v1/ws
    assert image.pop("opencv-python-headless") == ci["opencv-python"]
    assert {n: v for n, v in image.items() if ci.get(n) != v} == {}  # otherwise: make lock-gateway


def test_base_images_are_pinned():
    froms = re.findall(r"^FROM (\S+)", (DOCKER / "gateway.Dockerfile").read_text(), re.M)
    assert froms and all("@sha256:" in f for f in froms)
