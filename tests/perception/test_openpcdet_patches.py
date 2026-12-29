"""src/perception/detection/openpcdet_patches.py. The upstream files are not in this repo: the logic is tested on stand-ins;
set APCL_OPENPCDET to a clean clone of the pinned commit to check the real tables."""

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from src.perception.detection import openpcdet_patches as patches


@pytest.fixture
def clone(tmp_path, monkeypatch):
    for name, text in {"pcdet/__init__.py": "old package\n", "a.py": "import SharedArray\nx = np.int(1) + np.float32(2)\n"}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(patches, "REPLACED", {"pcdet/__init__.py": (hashlib.sha256(b"old package\n").hexdigest(), "new\n")})
    monkeypatch.setattr(patches, "EDITS", {"a.py": [("import SharedArray\n", "", 1)]})
    monkeypatch.setattr(patches, "NUMPY_ALIASES", {"a.py": 1})
    return tmp_path


def test_changes_are_applied_and_numpy_types_are_kept(clone):
    patches.apply(clone)
    assert (clone / "a.py").read_text() == "x = int(1) + np.float32(2)\n"
    assert (clone / "pcdet/__init__.py").read_text() == "new\n"
    assert (clone / "build_ops.py").read_text() == patches.BUILD_OPS


def test_other_upstream_text_stops_before_anything_is_written(clone):
    (clone / "pcdet/__init__.py").write_text("changed upstream\n")
    (clone / "a.py").write_text("x = 1\n")
    with pytest.raises(patches.PatchError) as error:
        patches.apply(clone)
    assert all(part in str(error.value) for part in ("not the expected file", "occurs 0 times", "0 numpy aliases"))
    assert (clone / "a.py").read_text() == "x = 1\n" and not (clone / "build_ops.py").exists()


def test_new_files_are_valid_python():
    for content in [patches.BUILD_OPS, *(content for _, content in patches.REPLACED.values())]:
        compile(content, "<patch>", "exec")


def test_seed_is_not_changed_in_an_unknown_train_script(clone):
    (clone / "tools").mkdir()
    (clone / "tools/train.py").write_text("seed = 666\n")
    with pytest.raises(patches.PatchError, match="occurs 1 times"):
        patches.set_seed(clone, 667)
    assert (clone / "tools/train.py").read_text() == "seed = 666\n"


@pytest.mark.skipif(not os.getenv("APCL_OPENPCDET"), reason="APCL_OPENPCDET: no clone of the pinned OpenPCDet")
def test_the_pinned_commit_takes_the_patches(tmp_path):
    root = tmp_path / "OpenPCDet"
    shutil.copytree(Path(os.environ["APCL_OPENPCDET"]), root)
    patches.apply(root)
    patches.set_seed(root, 667)
    for name in {*patches.REPLACED, *patches.EDITS, *patches.NUMPY_ALIASES, "tools/train.py"}:
        compile((root / name).read_text(), name, "exec")
