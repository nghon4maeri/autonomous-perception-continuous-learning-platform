"""Tests for MLflow helpers — no live MLflow server required."""

import pytest

from src.platform.tracking.mlflow_helpers import (
    archive_run,
    hash_config_file,
    require_experiment_prefix,
)


class TestRequireExperimentPrefix:
    def test_valid_prefix(self):
        assert require_experiment_prefix("apcl/track-a/kitti-detection") == "apcl/track-a/kitti-detection"

    def test_bare_name_raises(self):
        with pytest.raises(ValueError, match="must start with 'apcl/'"):
            require_experiment_prefix("kitti-detection")

    def test_wrong_prefix_raises(self):
        with pytest.raises(ValueError, match="must start with 'apcl/'"):
            require_experiment_prefix("mlflow/kitti")

    def test_apcl_only_valid(self):
        assert require_experiment_prefix("apcl/track-b/nuscenes-tracking").startswith("apcl/")


class TestHashConfigFile:
    def test_hash_is_deterministic(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("model: yolov8n\nlr: 0.01\n")
        h1 = hash_config_file(cfg)
        h2 = hash_config_file(cfg)
        assert h1 == h2

    def test_hash_changes_with_content(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("model: yolov8n\n")
        h1 = hash_config_file(cfg)
        cfg.write_text("model: yolov8s\n")
        h2 = hash_config_file(cfg)
        assert h1 != h2

    def test_hash_is_hex_64_chars(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("key: value\n")
        h = hash_config_file(cfg)
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)
