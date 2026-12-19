"""Tests for MLflow helpers — no live MLflow server required."""

import pytest

from src.platform.tracking.mlflow_helpers import (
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


def test_artifact_root_env_keeps_artifacts_out_of_cwd(tmp_path, monkeypatch):
    import mlflow
    from mlflow.tracking import MlflowClient

    from src.platform.tracking.mlflow_helpers import start_apcl_run

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
    with start_apcl_run("apcl/track-a/kitti-detection", "r", track="A", dataset="kitti", split="train") as run:
        mlflow.log_text("x", "x.txt")
    uri = MlflowClient().get_run(run.info.run_id).info.artifact_uri
    assert uri.startswith((tmp_path / "art").as_uri())


class TestHardwareString:
    def test_ram_derived_from_meminfo(self, monkeypatch, tmp_path):
        from src.platform.tracking import mlflow_helpers as h

        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemTotal:       14680064 kB\nMemFree: 1 kB\n")  # 14.0 GiB
        monkeypatch.delenv("APCL_RAM_GB", raising=False)
        monkeypatch.setattr(h, "_MEMINFO_PATH", meminfo)
        assert "14GB RAM" in h._hardware_string()
        assert "16GB" not in h._hardware_string()

    def test_ram_floors_like_free_h(self, monkeypatch, tmp_path):
        """Real laptop: 15452196 kB = 14.74 GiB; `free -h` and the rules say 14GB, not 15GB."""
        from src.platform.tracking import mlflow_helpers as h

        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemTotal:       15452196 kB\n")
        monkeypatch.delenv("APCL_RAM_GB", raising=False)
        monkeypatch.setattr(h, "_MEMINFO_PATH", meminfo)
        assert "14GB RAM" in h._hardware_string()

    def test_fallback_matches_rules_when_meminfo_missing(self, monkeypatch, tmp_path):
        from src.platform.tracking import mlflow_helpers as h

        monkeypatch.delenv("APCL_RAM_GB", raising=False)
        monkeypatch.delenv("APCL_GPU_NAME", raising=False)
        monkeypatch.setattr(h, "_MEMINFO_PATH", tmp_path / "does-not-exist")
        assert h._hardware_string() == "RTX 4060 8GB VRAM, 14GB RAM, Ubuntu 24.04 native"

    def test_env_override_still_wins(self, monkeypatch):
        from src.platform.tracking import mlflow_helpers as h

        monkeypatch.setenv("APCL_RAM_GB", "32GB RAM")
        assert "32GB RAM" in h._hardware_string()


class TestPromotionGate:
    KW = dict(
        experiment_name="apcl/track-a/kitti-detection", source_run_id="r1",
        baseline_map50=0.500, candidate_map50=0.506, p99_latency_ms=9.0, latency_budget_ms=10.0,
        carla_pass=True,
    )

    def _fn(self):
        from src.platform.tracking.mlflow_helpers import create_promotion_run
        return create_promotion_run

    def _call(self, tmp_path, **over):
        rb = tmp_path / "rollback.yaml"
        rb.write_text("rollback: {}\n")
        return self._fn()(**{**self.KW, "rollback_artifact_path": str(rb), **over})

    def test_improvement_below_half_point_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="mAP50"):
            self._call(tmp_path, candidate_map50=0.504)

    def test_regression_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="mAP50"):
            self._call(tmp_path, candidate_map50=0.49)

    def test_latency_over_budget_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="latency"):
            self._call(tmp_path, p99_latency_ms=10.5)

    def test_carla_failure_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="CARLA"):
            self._call(tmp_path, carla_pass=False)

    def test_percent_units_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="fraction"):
            self._call(tmp_path, baseline_map50=50.0, candidate_map50=51.0)

    def test_missing_rollback_artifact_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="rollback"):
            self._call(tmp_path, rollback_artifact_path=str(tmp_path / "nope.yaml"))

    def test_nonpositive_budget_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="budget"):
            self._call(tmp_path, latency_budget_ms=0.0)

    def test_gate_passes_and_logs(self, tmp_path, monkeypatch):
        import mlflow
        from mlflow.tracking import MlflowClient

        monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
        uri = f"sqlite:///{tmp_path / 'm.db'}"
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
        monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
        mlflow.set_tracking_uri(uri)
        MlflowClient().create_experiment(
            "apcl/track-a/kitti-detection", artifact_location=(tmp_path / "art").as_uri()
        )
        run_id = self._call(tmp_path, candidate_map50=0.505)  # exactly +0.5 pp passes
        run = MlflowClient().get_run(run_id)
        assert run.data.tags["promotion"] == "true"
        assert run.data.metrics["map50_delta_pp"] == pytest.approx(0.5)
        assert run.data.metrics["p99_latency_ms"] == 9.0


def test_artifact_location_accepts_s3_root(monkeypatch):
    from src.platform.tracking.mlflow_helpers import _artifact_location

    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", "s3://apcl-mlflow/artifacts/")
    assert _artifact_location("apcl/track-c/kitti-drift") == (
        "s3://apcl-mlflow/artifacts/apcl__track-c__kitti-drift"
    )
