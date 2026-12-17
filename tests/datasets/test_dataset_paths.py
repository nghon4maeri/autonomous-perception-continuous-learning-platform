from pathlib import Path

import pytest

from datasets.adapters.paths import ENV_VAR, resolve_dataset_root


def test_explicit_root_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "/elsewhere")
    assert resolve_dataset_root("kitti", tmp_path) == tmp_path


def test_env_layout(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert resolve_dataset_root("kitti") == tmp_path / "kitti" / "object"
    assert resolve_dataset_root("kitti_tracking") == tmp_path / "kitti" / "tracking"


def test_missing_env_raises_with_guidance(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match=ENV_VAR):
        resolve_dataset_root("kitti")


def test_unknown_dataset(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "/x")
    with pytest.raises(ValueError):
        resolve_dataset_root("oxford_robotcar")


def test_explicit_expands_user():
    assert resolve_dataset_root("kitti", "~/d") == Path("~/d").expanduser()
