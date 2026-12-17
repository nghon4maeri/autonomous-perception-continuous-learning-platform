"""MLflow helpers enforcing APCL experiment naming and required parameter conventions.

Rules enforced (from mlflow-tracking rules):
- All experiment names must start with "apcl/"
- Required params (split_hash, seed, hardware, dataset_id, profile,
  model_config_hash) must be logged BEFORE training starts
- Never delete runs; archive with tag archived=true instead
- Promotion requires a separate run tagged promotion=true
"""

import hashlib
import logging
import os
import platform
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

_REQUIRED_PARAMS = frozenset(
    {"split_hash", "seed", "hardware", "dataset_id", "profile", "model_config_hash"}
)
_REQUIRED_TAGS = frozenset({"track", "dataset", "split"})


def require_experiment_prefix(name: str) -> str:
    """Raise if name doesn't start with 'apcl/', otherwise return it unchanged."""
    if not name.startswith("apcl/"):
        raise ValueError(
            f"Experiment name must start with 'apcl/' — got '{name}'. "
            "Format: apcl/{{track}}/{{dataset}}-{{task}}"
        )
    return name


def _hardware_string() -> str:
    """Build a human-readable hardware description string."""
    gpu_name = os.getenv("APCL_GPU_NAME", "RTX 4060 8GB VRAM")
    ram_gb = os.getenv("APCL_RAM_GB", "16GB RAM")
    os_desc = f"{platform.system()} {platform.release()}"
    return f"{gpu_name}, {ram_gb}, {os_desc}"


ARTIFACT_ROOT_ENV = "APCL_MLFLOW_ARTIFACT_ROOT"


def _artifact_location(experiment_name: str) -> str | None:
    """Artifact location for a new experiment, or None for MLflow's default.

    With a sqlite/file tracking URI MLflow puts artifacts under ``./mlruns`` of the current
    working directory. Setting ``$APCL_MLFLOW_ARTIFACT_ROOT`` (tests set it to a tmp dir)
    keeps artifacts next to the tracking store instead of in the repo.
    """
    root = os.getenv(ARTIFACT_ROOT_ENV)
    if not root:
        return None
    slug = experiment_name.replace("/", "__")
    return (Path(root).expanduser().resolve() / slug).as_uri()


def hash_config_file(config_path: str | Path) -> str:
    """Return SHA-256 hex digest of a config file."""
    data = Path(config_path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def log_required_params(
    split_hash: str,
    seed: int,
    dataset_id: str,
    profile: str,
    model_config_hash: str,
    hardware: str | None = None,
) -> None:
    """Log the six required APCL training params to the active MLflow run.

    Call this BEFORE training starts.
    """
    if mlflow.active_run() is None:
        raise RuntimeError("No active MLflow run — call start_apcl_run() first.")
    mlflow.log_params(
        {
            "split_hash": split_hash,
            "seed": seed,
            "hardware": hardware or _hardware_string(),
            "dataset_id": dataset_id,
            "profile": profile,
            "model_config_hash": model_config_hash,
        }
    )


_VALID_SOURCES = frozenset({"real", "carla", "fixture"})


def validate_source(source: str, experiment_name: str | None = None, allow_fixture: bool = False) -> str:
    """Validate the ``source`` tag. ``fixture`` (synthetic test data) is only allowed in
    smoke experiments (name contains '/smoke-') or with ``allow_fixture=True``."""
    if source not in _VALID_SOURCES:
        raise ValueError(f"tag 'source' must be 'real', 'carla' or 'fixture' — got '{source}'")
    if source == "fixture" and not (allow_fixture or "/smoke-" in (experiment_name or "")):
        raise ValueError(
            "source='fixture' is only allowed in smoke experiments "
            f"(name containing '/smoke-', e.g. apcl/track-a/smoke-detection) — got '{experiment_name}'"
        )
    return source


def log_required_tags(
    track: str,
    dataset: str,
    split: str,
    source: str = "real",
    experiment_name: str | None = None,
    allow_fixture: bool = False,
) -> None:
    """Log required APCL tags to the active MLflow run."""
    if track not in {"A", "B", "C"}:
        raise ValueError(f"tag 'track' must be 'A', 'B', or 'C' — got '{track}'")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"tag 'split' must be 'train', 'val', or 'test' — got '{split}'")
    validate_source(source, experiment_name, allow_fixture)
    mlflow.set_tags({"track": track, "dataset": dataset, "split": split, "source": source})


@contextmanager
def start_apcl_run(
    experiment_name: str,
    run_name: str,
    track: str,
    dataset: str,
    split: str,
    source: str = "real",
    tags: dict | None = None,
    allow_fixture: bool = False,
) -> Generator[mlflow.ActiveRun, None, None]:
    """Context manager that creates a validated APCL MLflow run.

    Usage::

        with start_apcl_run("apcl/track-a/kitti-detection", "yolov8n-baseline",
                             track="A", dataset="kitti", split="train") as run:
            log_required_params(split_hash=..., seed=42, ...)
            # training code
    """
    require_experiment_prefix(experiment_name)
    validate_source(source, experiment_name, allow_fixture)  # before any run/experiment is created

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(experiment_name, artifact_location=_artifact_location(experiment_name))
        logger.info("Created MLflow experiment: %s", experiment_name)

    with mlflow.start_run(experiment_id=client.get_experiment_by_name(experiment_name).experiment_id, run_name=run_name, tags=tags or {}) as run:
        log_required_tags(
            track=track, dataset=dataset, split=split, source=source,
            experiment_name=experiment_name, allow_fixture=allow_fixture,
        )
        yield run


def archive_run(run_id: str) -> None:
    """Archive a run instead of deleting it (mlflow-tracking rules: never delete)."""
    client = MlflowClient()
    client.set_tag(run_id, "archived", "true")
    logger.info("Run %s archived.", run_id)


def create_promotion_run(
    experiment_name: str,
    source_run_id: str,
    val_map: float,
    latency_ms: float,
    carla_pass: bool,
    rollback_artifact_path: str,
) -> str:
    """Create a separate promotion run per mlflow-tracking rules.

    Returns the new run_id.
    """
    require_experiment_prefix(experiment_name)
    if not carla_pass:
        raise ValueError("CARLA test did not pass — promotion gate failed.")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' does not exist.")

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="promotion",
        tags={"promotion": "true", "source_run_id": source_run_id},
    ) as run:
        mlflow.log_metrics({"val_map": val_map, "latency_ms": latency_ms})
        mlflow.log_param("carla_pass", str(carla_pass))
        mlflow.log_artifact(rollback_artifact_path)
        return run.info.run_id
