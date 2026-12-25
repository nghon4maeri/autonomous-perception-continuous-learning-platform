"""Tests for MLflow helpers — no live MLflow server required."""

import pytest

from src.platform.tracking.mlflow_helpers import (
    hash_config_file,
    require_experiment_prefix,
)


class TestRequireExperimentPrefix:
    def test_valid_prefix(self):
        assert (
            require_experiment_prefix("apcl/track-a/kitti-detection")
            == "apcl/track-a/kitti-detection"
        )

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
    with start_apcl_run(
        "apcl/track-a/kitti-detection", "r", track="A", dataset="kitti", split="train"
    ) as run:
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
        experiment_name="apcl/track-a/kitti-detection",
        source_run_id="r1",
        baseline_map50=0.500,
        candidate_map50=0.506,
        p99_latency_ms=9.0,
        latency_budget_ms=10.0,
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


# --- single writer: no direct sqlite on the repo store (server owns it) -------------------


def test_tracking_uri_rejects_direct_sqlite_on_repo_store(monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    # REPO_MLFLOW_DB is absolute, so "sqlite:///" + it is the four-slash absolute form
    for uri in (f"sqlite:///{REPO_MLFLOW_DB}", "sqlite:////" + str(REPO_MLFLOW_DB).lstrip("/")):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
        with pytest.raises(ValueError, match="http://localhost:5000"):
            resolve_tracking_uri()


def test_tracking_uri_rejects_repo_store_through_a_relative_or_dotted_path(monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    dotted = REPO_MLFLOW_DB.parent / ".." / "mlruns" / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{dotted}")
    with pytest.raises(ValueError):
        resolve_tracking_uri()
    monkeypatch.chdir(REPO_MLFLOW_DB.parents[1])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    with pytest.raises(ValueError):
        resolve_tracking_uri()


def test_tracking_uri_allows_server_temp_sqlite_and_explicit_override(tmp_path, monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_tracking_uri() == "http://localhost:5000"  # default = the tracking server
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'x.db'}")
    assert resolve_tracking_uri().endswith("x.db")  # tests / smoke stores elsewhere are fine
    # maintenance escape hatch while the server is stopped (documented in mlflow.md)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_MLFLOW_DB}")
    monkeypatch.setenv("APCL_ALLOW_DIRECT_SQLITE", "1")
    assert resolve_tracking_uri() == f"sqlite:///{REPO_MLFLOW_DB}"


def test_start_apcl_run_refuses_repo_sqlite(monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, start_apcl_run

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_MLFLOW_DB}")
    run = start_apcl_run(
        "apcl/track-c/smoke-x", "r", track="C", dataset="kitti", split="val", source="fixture"
    )
    with pytest.raises(ValueError, match="single writer"), run:
        pass  # pragma: no cover


def _start_smoke_run(name):
    from src.platform.tracking.mlflow_helpers import start_apcl_run

    return start_apcl_run(name, "r", track="C", dataset="kitti", split="val", source="fixture")


def test_run_uses_the_experiment_another_process_created_meanwhile(tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient

    uri, name = f"sqlite:///{tmp_path / 'm.db'}", "apcl/track-c/smoke-x"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    look_up, calls = MlflowClient.get_experiment_by_name, []

    def other_process_is_faster(self, wanted):
        calls.append(wanted)
        if len(calls) > 1:
            return look_up(self, wanted)
        self.create_experiment(wanted, artifact_location=str(tmp_path / "artifacts"))
        return None  # looked up just before the other process created it

    monkeypatch.setattr(MlflowClient, "get_experiment_by_name", other_process_is_faster)
    with _start_smoke_run(name) as run:
        pass
    assert run.info.experiment_id == look_up(MlflowClient(uri), name).experiment_id


def test_other_errors_while_creating_the_experiment_are_not_hidden(tmp_path, monkeypatch):
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    def refuse(self, *args, **kwargs):
        raise MlflowException("disk full")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    monkeypatch.setattr(MlflowClient, "create_experiment", refuse)
    with pytest.raises(MlflowException, match="disk full"), _start_smoke_run("apcl/track-c/smoke-x"):
        pass  # pragma: no cover


@pytest.mark.parametrize(
    "template",
    [
        "sqlite:///{db}?timeout=30",
        "sqlite+pysqlite:///{db}",
        "SQLITE:///{db}",
        "sqlite:///{db}?mode=ro&uri=true",
    ],
)
def test_tracking_uri_rejects_repo_store_spellings(template, monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", template.format(db=REPO_MLFLOW_DB))
    with pytest.raises(ValueError, match="single writer"):
        resolve_tracking_uri()


def test_tracking_uri_rejects_symlink_to_repo_store(tmp_path, monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    link = tmp_path / "alias.db"
    link.symlink_to(REPO_MLFLOW_DB)  # dangling is fine: resolve() follows it either way
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{link}")
    with pytest.raises(ValueError, match=str(REPO_MLFLOW_DB)):
        resolve_tracking_uri()


def test_tracking_uri_empty_env_falls_back_and_memory_is_allowed(monkeypatch):
    from src.platform.tracking.mlflow_helpers import DEFAULT_TRACKING_URI, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    assert resolve_tracking_uri() == DEFAULT_TRACKING_URI
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite://")
    assert resolve_tracking_uri() == "sqlite://"


def test_create_promotion_run_refuses_repo_sqlite(tmp_path, monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, create_promotion_run

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_MLFLOW_DB}")
    rollback = tmp_path / "rollback.md"
    rollback.write_text("rollback")
    with pytest.raises(ValueError, match="single writer"):
        create_promotion_run(
            experiment_name="apcl/track-a/kitti-detection",
            source_run_id="0" * 32,
            baseline_map50=0.50,
            candidate_map50=0.51,
            p99_latency_ms=10.0,
            latency_budget_ms=20.0,
            carla_pass=True,
            rollback_artifact_path=str(rollback),
        )


@pytest.mark.parametrize(
    "template",
    [
        "sqlite:///file:{db}?uri=true",
        "sqlite:///file://{db}?mode=ro&uri=true",
        "sqlite:///file://localhost{db}?uri=true",
        "sqlite:///file:{quoted}?uri=true",
    ],
)
def test_tracking_uri_rejects_sqlite_file_uri_forms(template, monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    quoted = str(REPO_MLFLOW_DB).replace("mlflow.db", "mlflow%2Edb")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", template.format(db=REPO_MLFLOW_DB, quoted=quoted))
    with pytest.raises(ValueError, match="single writer"):
        resolve_tracking_uri()


def test_tracking_uri_rejects_relative_sqlite_file_uri(monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.chdir(REPO_MLFLOW_DB.parents[1])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///file:mlruns/mlflow.db?uri=true")
    with pytest.raises(ValueError, match="single writer"):
        resolve_tracking_uri()


def test_tracking_uri_allows_file_uri_elsewhere(tmp_path, monkeypatch):
    from src.platform.tracking.mlflow_helpers import resolve_tracking_uri

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    uri = f"sqlite:///file:{tmp_path / 'other.db'}?uri=true"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    assert resolve_tracking_uri() == uri


def test_archive_run_refuses_repo_sqlite(monkeypatch):
    from src.platform.tracking.mlflow_helpers import REPO_MLFLOW_DB, archive_run

    monkeypatch.delenv("APCL_ALLOW_DIRECT_SQLITE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_MLFLOW_DB}")
    with pytest.raises(ValueError, match="single writer"):
        archive_run("0" * 32)


@pytest.mark.parametrize(
    "uri",
    [
        "sqlite:///file://otherhost/x.db?uri=true",
        "sqlite:///file::memory:?uri=true",
        "sqlite:///file:?mode=memory&uri=true",
    ],
)
def test_sqlite_file_uri_remote_or_memory_is_not_a_local_file(uri):
    from src.platform.tracking.mlflow_helpers import _sqlite_db_path

    assert _sqlite_db_path(uri) is None
