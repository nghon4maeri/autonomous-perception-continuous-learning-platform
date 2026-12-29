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
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "http://localhost:5000"
# The repo's real store. The MLflow server (configs/docker/mlflow-compose.yml) is its single
# writer: SQLite does not take several writing processes reliably, so clients go through http.
REPO_MLFLOW_DB = Path(__file__).resolve().parents[3] / "mlruns" / "mlflow.db"


def _sqlite_db_path(uri: str) -> Path | None:
    """The file a sqlite SQLAlchemy URI opens (any driver/case/query string), else None."""
    if not uri.strip().lower().startswith("sqlite"):  # a client of the server needs no SQLAlchemy
        return None
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ArgumentError

    try:
        url = make_url(uri)
    except ArgumentError:  # http://, file:, databricks, ... are not SQLAlchemy URLs
        return None
    if url.get_backend_name().lower() != "sqlite" or url.database in (None, "", ":memory:"):
        return None
    database = url.database
    if database.lower().startswith("file:"):
        # SQLite URI filename (pysqlite passes it to sqlite3 with uri=true): file:<path>,
        # file:///<path>, file://localhost/<path>; percent-escapes are decoded by SQLite.
        from urllib.parse import unquote

        rest = database[len("file:") :]
        if rest.startswith("//"):
            authority, _, path = rest[2:].partition("/")
            if authority not in ("", "localhost"):
                return None  # remote authority: SQLite refuses it
            rest = "/" + path
        database = unquote(rest.split("?", 1)[0].split("#", 1)[0])
        if database in ("", ":memory:"):
            return None
    # relative -> CWD; symlinks followed; no "~" expansion (SQLAlchemy does not expand it)
    return Path(database).resolve()


def resolve_tracking_uri() -> str:
    """$MLFLOW_TRACKING_URI or the tracking server; refuse a direct sqlite URI on the repo store.

    Other sqlite stores (pytest tmp dirs, smoke outputs) are allowed. While the server is stopped,
    maintenance can set APCL_ALLOW_DIRECT_SQLITE=1. A safety
    rail, not access control: hard links or copies of the DB are not detected.
    """
    return check_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)


def check_tracking_uri(uri: str) -> str:
    """``uri`` unchanged, or ValueError if it opens the repo store directly (see
    ``resolve_tracking_uri``); lets CLIs validate ``--mlflow-uri`` at startup."""
    db = _sqlite_db_path(uri)
    if db is not None and db == REPO_MLFLOW_DB.resolve():
        if os.getenv("APCL_ALLOW_DIRECT_SQLITE") == "1":
            logger.warning("APCL_ALLOW_DIRECT_SQLITE=1: opening %s directly (server stopped?)", db)
            return uri
        raise ValueError(
            f"{uri} opens the repo MLflow store {db} directly; the tracking server is its single "
            f"writer. Use MLFLOW_TRACKING_URI={DEFAULT_TRACKING_URI} (make dev-up), or set "
            "APCL_ALLOW_DIRECT_SQLITE=1 only while the server is stopped."
        )
    return uri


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


_MEMINFO_PATH = Path("/proc/meminfo")
_FALLBACK_HARDWARE = "RTX 4060 8GB VRAM, 14GB RAM, Ubuntu 24.04 native"


def _ram_gb_label() -> str | None:
    """Total RAM from /proc/meminfo as e.g. '14GB RAM'; None if unreadable.

    GiB truncated (not rounded) so it matches ``free -h``: 15452196 kB = 14.74 GiB -> '14GB'.
    """
    try:
        for line in _MEMINFO_PATH.read_text().splitlines():
            if line.startswith("MemTotal:"):
                kib = int(line.split()[1])
                return f"{kib // (1024 * 1024)}GB RAM"
    except (OSError, ValueError, IndexError):
        pass
    return None


def _hardware_string() -> str:
    """Hardware description for the ``hardware`` param.

    GPU/RAM may be overridden with $APCL_GPU_NAME / $APCL_RAM_GB. RAM otherwise comes from
    /proc/meminfo. If it cannot be read, the documented reference string is returned.
    $APCL_HARDWARE replaces the whole text on another machine (scripts/kaggle_entry.py).
    """
    if elsewhere := os.getenv("APCL_HARDWARE"):
        return elsewhere
    ram = os.getenv("APCL_RAM_GB") or _ram_gb_label()
    if ram is None:
        return _FALLBACK_HARDWARE
    gpu_name = os.getenv("APCL_GPU_NAME", "RTX 4060 8GB VRAM")
    return f"{gpu_name}, {ram}, Ubuntu 24.04 native"


ARTIFACT_ROOT_ENV = "APCL_MLFLOW_ARTIFACT_ROOT"


def _artifact_location(experiment_name: str) -> str | None:
    """Artifact location for a new experiment, or None for MLflow's default.

    With a sqlite/file tracking URI MLflow puts artifacts under ``./mlruns`` of the current
    working directory. Setting ``$APCL_MLFLOW_ARTIFACT_ROOT`` (tests set it to a tmp dir)
    keeps artifacts next to the tracking store instead of in the repo.

    An ``s3://bucket/prefix`` root (ADR-020: ``s3://apcl-mlflow/artifacts`` on SeaweedFS, with
    ``MLFLOW_S3_ENDPOINT_URL`` and AWS credentials in the environment) is used as is.
    """
    root = os.getenv(ARTIFACT_ROOT_ENV)
    if not root:
        return None
    slug = experiment_name.replace("/", "__")
    if root.startswith("s3://"):
        return f"{root.rstrip('/')}/{slug}"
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


def validate_source(
    source: str, experiment_name: str | None = None, allow_fixture: bool = False
) -> str:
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

    mlflow.set_tracking_uri(resolve_tracking_uri())

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            client.create_experiment(
                experiment_name, artifact_location=_artifact_location(experiment_name)
            )
            logger.info("Created MLflow experiment: %s", experiment_name)
        except MlflowException as e:  # another process created it since the look-up above
            if e.error_code != "RESOURCE_ALREADY_EXISTS":
                raise

    with mlflow.start_run(
        experiment_id=client.get_experiment_by_name(experiment_name).experiment_id,
        run_name=run_name,
        tags=tags or {},
    ) as run:
        log_required_tags(
            track=track,
            dataset=dataset,
            split=split,
            source=source,
            experiment_name=experiment_name,
            allow_fixture=allow_fixture,
        )
        yield run


def archive_run(run_id: str) -> None:
    """Archive a run instead of deleting it (mlflow-tracking rules: never delete)."""
    client = MlflowClient(tracking_uri=resolve_tracking_uri())
    client.set_tag(run_id, "archived", "true")
    logger.info("Run %s archived.", run_id)


MIN_MAP50_GAIN_PP = 0.5  # promotion gate: +0.5 absolute percentage points of mAP50


def _check_fraction(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{name} must be a fraction in [0, 1] (e.g. 0.505 for 50.5% mAP50), got {value!r}"
        )


def create_promotion_run(
    experiment_name: str,
    source_run_id: str,
    baseline_map50: float,
    candidate_map50: float,
    p99_latency_ms: float,
    latency_budget_ms: float,
    carla_pass: bool,
    rollback_artifact_path: str,
) -> str:
    """Create a separate promotion run, enforcing the promotion gate.

    Args:
        baseline_map50: production model mAP50 on the official KITTI val split, FRACTION 0-1.
        candidate_map50: candidate mAP50 on the same split/protocol, FRACTION 0-1.
        p99_latency_ms: candidate p99 latency (batch=1, FP16, RTX 4060, >=100 passes after
            10 warmup), milliseconds.
        latency_budget_ms: p99 budget for this model, milliseconds.

    Raises:
        ValueError: any criterion fails (mAP50 gain < +0.5 pp absolute, p99 over budget,
            CARLA not passed, rollback artifact missing) or inputs are out of range.

    Returns the new run_id.
    """
    require_experiment_prefix(experiment_name)
    _check_fraction("baseline_map50", baseline_map50)
    _check_fraction("candidate_map50", candidate_map50)
    if not latency_budget_ms > 0 or not p99_latency_ms > 0:
        raise ValueError(
            f"latency budget and p99 must be positive ms, got budget={latency_budget_ms!r}, "
            f"p99={p99_latency_ms!r}"
        )

    failures: list[str] = []
    delta_pp = round((candidate_map50 - baseline_map50) * 100.0, 9)
    if delta_pp < MIN_MAP50_GAIN_PP - 1e-9:
        failures.append(
            f"mAP50 gain {delta_pp:+.3f} pp is below the required +{MIN_MAP50_GAIN_PP} pp "
            f"(baseline {baseline_map50:.4f}, candidate {candidate_map50:.4f})"
        )
    if p99_latency_ms > latency_budget_ms:
        failures.append(
            f"p99 latency {p99_latency_ms:.2f} ms exceeds the budget {latency_budget_ms:.2f} ms"
        )
    if not carla_pass:
        failures.append("CARLA held-out scenario did not pass")
    if not Path(rollback_artifact_path).is_file():
        failures.append(f"rollback artifact not found: {rollback_artifact_path}")
    if failures:
        raise ValueError("promotion gate failed: " + "; ".join(failures))

    mlflow.set_tracking_uri(resolve_tracking_uri())

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' does not exist.")

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="promotion",
        tags={"promotion": "true", "source_run_id": source_run_id},
    ) as run:
        mlflow.log_artifact(rollback_artifact_path)  # rollback plan BEFORE promoting
        mlflow.log_metrics(
            {
                "baseline_map50": baseline_map50,
                "candidate_map50": candidate_map50,
                "map50_delta_pp": delta_pp,
                "p99_latency_ms": p99_latency_ms,
                "latency_budget_ms": latency_budget_ms,
            }
        )
        mlflow.log_param("carla_pass", str(carla_pass))
        return run.info.run_id
