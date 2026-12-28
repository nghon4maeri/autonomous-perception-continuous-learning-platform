"""src/common/checkpoints.py"""

import json
import tarfile

import pytest

from src.common import checkpoints as cp


def _file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_without_the_variable_nothing_is_kept(monkeypatch):
    monkeypatch.delenv(cp.ENV, raising=False)
    assert cp.Checkpoints.from_env("k") is None


def test_newest_epoch_comes_back_on_another_machine(tmp_path, monkeypatch):
    monkeypatch.setenv(cp.ENV, str(tmp_path / "keep"))
    kept = cp.Checkpoints.from_env("k")
    assert kept.restore(tmp_path / "new") == 0
    last, best = _file(tmp_path / "old/last.pt", b"1"), _file(tmp_path / "old/best.pt", b"b")
    kept.save(1, [last, best])
    last.write_bytes(b"2")
    kept.save(2, [last, best])
    assert kept.restore(tmp_path / "new") == 2
    assert {p.name: p.read_bytes() for p in (tmp_path / "new").iterdir()} == {"last.pt": b"2", "best.pt": b"b"}
    assert json.loads((tmp_path / "keep" / cp.MARKER).read_text())["epoch"] == 2
    assert sorted(p.name for p in (tmp_path / "keep").iterdir()) == [cp.MARKER, cp.ARCHIVE]


def test_archive_of_another_training_or_a_part_of_one_is_refused(tmp_path):
    kept = cp.Checkpoints(tmp_path / "keep", cp.key_of({"seed": 42}))
    kept.save(3, [_file(tmp_path / "last.pt", b"x" * 50000)])
    with pytest.raises(ValueError, match="other settings"):
        cp.Checkpoints(tmp_path / "keep", cp.key_of({"seed": 43})).restore(tmp_path / "new")
    archive = tmp_path / "keep" / cp.ARCHIVE
    archive.write_bytes(archive.read_bytes()[:30000])
    assert cp.read_state(archive) is None
    with pytest.raises(ValueError, match="cut off"):
        kept.restore(tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_key_does_not_depend_on_the_order_of_the_settings():
    assert cp.key_of({"a": 1, "b": None}) == cp.key_of({"b": None, "a": 1}) != cp.key_of({"a": 2, "b": None})


def test_archive_holds_no_paths_of_this_machine(tmp_path):
    kept = cp.Checkpoints(tmp_path / "keep", "k")
    kept.save(1, [_file(tmp_path / "deep/last.pt", b"x")])
    with tarfile.open(tmp_path / "keep" / cp.ARCHIVE) as tar:
        assert tar.getnames() == ["last.pt", cp.STATE]
