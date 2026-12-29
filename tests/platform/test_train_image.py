"""The steps of the pipeline and the training find every module in the training image (configs/docker/train.Dockerfile)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Imports a script as if only the packages of the lock files were installed.
PROGRAM = """
import importlib, sys
from importlib.metadata import packages_distributions

norm = lambda name: name.lower().replace("_", "-").replace(".", "-")
locked = set(sys.argv[2].split(","))
missing = {module for module, dists in packages_distributions().items() if not locked & {norm(d) for d in dists}}
own = {"src", "scripts", "datasets"}

class OnlyLocked:
    def find_spec(self, name, path=None, target=None):
        top = name.partition(".")[0]
        if top in missing and top not in own:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, OnlyLocked())
importlib.import_module(sys.argv[1])
"""


def locked() -> set[str]:
    names = set()
    for lock in ("train-cpu.txt", "pipeline.txt"):
        names |= {n.lower().replace("_", "-").replace(".", "-")
                  for n in re.findall(r"^([A-Za-z0-9_.-]+)==", (REPO / "requirements" / lock).read_text(), re.M)}
    return names


@pytest.mark.parametrize("script", [
    "retraining_step", "select_hard_cases", "auto_label", "gate_candidate", "train_detection", "label_queue", "train_teacher",
])
def test_every_import_is_in_the_image(script):
    ignored = (REPO / "configs/docker/train.Dockerfile.dockerignore").read_text()
    assert f"!scripts/{script}.py" in ignored
    done = subprocess.run([sys.executable, "-c", PROGRAM, f"scripts.{script}", ",".join(locked())], cwd=REPO, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-600:]


def test_the_two_images_differ_only_in_torch():
    def versions(name):
        text = (REPO / "requirements" / name).read_text()
        return {(n, v.split("+")[0]) for n, v in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", text, re.M) if not n.startswith("nvidia-")}

    cpu, cuda = versions("train-cpu.txt"), versions("train-cu121.txt")
    assert cpu <= cuda and {n for n, _ in cuda - cpu} <= {"triton"}
