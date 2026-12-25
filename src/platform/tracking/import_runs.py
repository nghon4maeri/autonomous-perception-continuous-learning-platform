"""Copy the runs of a training that could not reach the tracking server (e.g. on Kaggle) to that server.

A copy gets a new run id. The tag ``source_run_id`` holds the old one, ``origin`` says where the run was made. Start and
end time, params, metrics with their history, tags and artifacts are those of the original.
"""

from __future__ import annotations

import logging
from pathlib import Path

from mlflow.entities import Metric, Param, Run, RunTag
from mlflow.tracking import MlflowClient

from src.platform.tracking.mlflow_helpers import require_experiment_prefix

logger = logging.getLogger(__name__)

BATCH = 100  # limit of the MLflow API for params and tags of one request


def _copy(run: Run, source: MlflowClient, target: MlflowClient, experiment_id: str, artifacts: Path, origin: str) -> str:
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")} | {"origin": origin}
    new = target.create_run(experiment_id, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name).info.run_id
    try:
        params = [Param(k, v) for k, v in run.data.params.items()]
        metrics = [Metric(m.key, m.value, m.timestamp, m.step)
                   for key in run.data.metrics for m in source.get_metric_history(run.info.run_id, key)]
        for items, field in ((params, "params"), (metrics, "metrics")):
            for i in range(0, len(items), BATCH):
                target.log_batch(new, **{field: items[i : i + BATCH]})
        if artifacts.is_dir():
            target.log_artifacts(new, str(artifacts))
        target.log_batch(new, tags=[RunTag("source_run_id", run.info.run_id)])  # last: marks a complete copy
    except BaseException:
        target.set_terminated(new, status="FAILED")
        raise
    target.set_terminated(new, status=run.info.status, end_time=run.info.end_time)
    return new


def import_runs(store: Path, origin: str, tracking_uri: str) -> dict[str, str]:
    """``store``: folder with ``mlflow.db`` and ``artifacts/<experiment>/<run>/artifacts``. -> {old run id: new run id}

    Runs that were copied before are not copied again. A run that never ended (its process was killed) is left out.
    """
    if not (store / "mlflow.db").is_file():
        raise FileNotFoundError(store / "mlflow.db")
    source, target = MlflowClient(f"sqlite:///{store / 'mlflow.db'}"), MlflowClient(tracking_uri)
    result = {}
    for experiment in source.search_experiments():
        runs = source.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
        if not runs:
            continue
        name = require_experiment_prefix(experiment.name)
        existing = target.get_experiment_by_name(name)
        experiment_id = existing.experiment_id if existing else target.create_experiment(name)
        for run in runs:
            old = run.info.run_id
            if run.info.status == "RUNNING":
                logger.warning("run %s (%s) never ended and is not copied", old, run.info.run_name)
                continue
            copies = target.search_runs([experiment_id], f"tags.source_run_id = '{old}'")
            folder = store / "artifacts" / name.replace("/", "__") / old / "artifacts"
            result[old] = copies[0].info.run_id if copies else _copy(run, source, target, experiment_id, folder, origin)
    return result
