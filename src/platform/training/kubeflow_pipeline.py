"""The retraining pipeline for Kubeflow Pipelines: select -> label -> train (one TrainJob per seed) -> gate,
and in every case a message to Slack.

The label step exists only with a teacher (scripts/auto_label.py). Without one the selected frames get the labels of the
dataset, which is a demonstration: the gate refuses such a candidate.

Needs kfp and kfp-kubernetes 2.18.3, which do not install into the ``apcl`` environment (protobuf < 7), so only
scripts/run_retraining.py and scripts/schedule_retraining.py import this module. The steps themselves are in
scripts/retraining_step.py. The pipeline ends with a decision in MLflow; it never deploys anything. Without new hard
pictures it ends after the selection.
"""

# No `from __future__ import annotations`: KFP reads the real types of the component signatures.
from collections.abc import Callable, Sequence

from kfp import dsl, kubernetes

PIPELINE = "apcl-retraining"
DATA_CLAIM = "apcl-training-data"
MATCHES_CONFIG_MAP, MATCHES_FILE = "kitti-drive-overlap", "matches.json"
MLFLOW_SECRET, S3_SECRET, SLACK_SECRET = "mlflow-trainer", "s3-trainer", "slack-webhook"  # noqa: S105 - names, not values
EXPERIMENT = "apcl/track-c/kitti-retraining"  # of the selection and the gate (scripts/select_hard_cases.py, gate_candidate.py)
KFP_API = "http://ml-pipeline.kubeflow.svc.cluster.local:8888"
NOTHING = "none"  # what the selection hands on without new pictures (scripts/retraining_step.py)
STORAGE = "apcl-storage.svc.cluster.local"  # configs/kubernetes/storage
MLFLOW_URL, S3_URL = f"http://apcl-mlflow.{STORAGE}:5000", f"http://apcl-seaweedfs.{STORAGE}:9000"
USER = 10001  # of the image


def build(image: str, seeds: Sequence[int], teacher_run: str | None = None) -> Callable:
    """The pipeline function for one image. The image is fixed here because Kubernetes objects need it as a constant, and
    the teacher (its MLflow run) because it decides which steps there are."""
    command = ["python", "scripts/retraining_step.py"]
    this_run = dsl.PIPELINE_JOB_ID_PLACEHOLDER  # KFP fills it in only where it is the value of a parameter, not in the arguments below

    @dsl.container_component
    def select(
        pipeline: str, run_uid: str, dt: str, reference_dt: str, reference_run: str, current_run: str, baseline_runs: str, model: str,
        epochs: int, run_id: dsl.OutputPath(str), sha256: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(image=image, command=command, args=[
            "select", "--pipeline", pipeline, "--run-uid", run_uid, "--dt", dt, "--reference-dt", reference_dt, "--reference-run", reference_run,
            "--current-run", current_run, "--label-source", "auto" if teacher_run else "dataset_gt",
            "--baseline-runs", baseline_runs, "--seeds", ",".join(map(str, seeds)), "--model", model,
            "--epochs", epochs, "--matches", f"/matches/{MATCHES_FILE}", "--run-id-out", run_id, "--sha256-out", sha256,
        ])  # fmt: skip

    @dsl.container_component
    def label(
        pipeline: str, run_uid: str, teacher: str, queue_run: str, queue_sha256: str, run_id: dsl.OutputPath(str),
        sha256: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(image=image, command=command, args=[
            "label", "--pipeline", pipeline, "--run-uid", run_uid, "--teacher-run", teacher, "--queue-run", queue_run,
            "--queue-sha256", queue_sha256, "--run-id-out", run_id, "--sha256-out", sha256,
        ])  # fmt: skip

    @dsl.container_component
    def train(
        pipeline: str, run_uid: str, model: str, experiment: str, epochs: int, seed: int, deadline_s: int,
        flywheel_run: str, flywheel_sha256: str, run_id: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(image=image, command=command, args=[
            "train", "--pipeline", pipeline, "--run-uid", run_uid, "--image", image, "--model", model, "--experiment", experiment,
            "--epochs", epochs, "--seed", seed, "--deadline-s", deadline_s,
            "--flywheel-run", flywheel_run, "--flywheel-sha256", flywheel_sha256, "--run-id-out", run_id,
        ])  # fmt: skip

    @dsl.container_component
    def gate(pipeline: str, run_uid: str, baseline_runs: str, candidate_runs: str, decision: dsl.OutputPath(str)):
        return dsl.ContainerSpec(image=image, command=command, args=[
            "gate", "--pipeline", pipeline, "--run-uid", run_uid, "--baseline-runs", baseline_runs, "--candidate-runs", candidate_runs,
            "--decision-out", decision,
        ])  # fmt: skip

    @dsl.container_component
    def notify(pipeline: str, run_uid: str):
        return dsl.ContainerSpec(image=image, command=command, args=[
            "notify", "--pipeline", pipeline, "--run-uid", run_uid, "--experiment", EXPERIMENT, "--kfp-url", KFP_API,
        ])  # fmt: skip

    def prepare(task: dsl.PipelineTask, cpu: str, memory: str, *, dataset: bool = False) -> dsl.PipelineTask:
        task.set_caching_options(False)  # every step writes to MLflow, and the logs of a day can still grow
        task.set_cpu_request(cpu).set_cpu_limit(cpu).set_memory_request(memory).set_memory_limit(memory)
        task.set_env_variable("MLFLOW_TRACKING_URI", MLFLOW_URL)
        kubernetes.use_secret_as_env(
            task, MLFLOW_SECRET, {"username": "MLFLOW_TRACKING_USERNAME", "password": "MLFLOW_TRACKING_PASSWORD"}
        )
        kubernetes.set_image_pull_policy(task, "Never")  # built inside minikube by scripts/build_train_image.sh
        kubernetes.set_security_context(task, run_as_user=USER, run_as_group=USER, run_as_non_root=True)
        kubernetes.empty_dir_mount(task, volume_name="work", mount_path="/work", size_limit="1Gi")
        if dataset:
            task.set_env_variable("APCL_DATA_ROOT", "/apcl-data")
            kubernetes.mount_pvc(task, pvc_name=DATA_CLAIM, mount_path="/apcl-data")
        return task

    def learn(chosen: dsl.PipelineTask, pipeline: str, baseline_runs: str, model: str, experiment: str, epochs: int, deadline_s: int) -> None:
        """What follows a selection with new pictures."""
        frames = chosen
        if teacher_run:  # on the CPU: the GPU belongs to the trainings, and a few hundred frames take minutes
            frames = prepare(label(
                pipeline=pipeline, run_uid=this_run, teacher=teacher_run, queue_run=chosen.outputs["run_id"],
                queue_sha256=chosen.outputs["sha256"],
            ), "2", "3Gi", dataset=True)  # fmt: skip

        trained = []
        for seed in seeds:
            task = prepare(train(
                pipeline=pipeline, run_uid=this_run, model=model, experiment=experiment, epochs=epochs, seed=seed, deadline_s=deadline_s,
                flywheel_run=frames.outputs["run_id"], flywheel_sha256=frames.outputs["sha256"],
            ), "250m", "512Mi").set_display_name(f"train seed {seed}")  # fmt: skip
            if trained:
                task.after(trained[-1])  # one GPU
            trained.append(task)

        candidates = ",".join(str(t.outputs["run_id"]) for t in trained)
        prepare(gate(
            pipeline=pipeline, run_uid=this_run, baseline_runs=baseline_runs, candidate_runs=candidates
        ), "2", "2Gi", dataset=True)  # fmt: skip

    @dsl.pipeline(name=PIPELINE)
    def retraining(
        dt: str, reference_run: str, current_run: str, baseline_runs: str, model: str, experiment: str,
        epochs: int, deadline_s: int, pipeline: str = "", reference_dt: str = "",
    ):
        message = prepare(notify(pipeline=pipeline, run_uid=this_run), "500m", "512Mi")
        kubernetes.use_secret_as_env(message, SLACK_SECRET, {"url": "APCL_SLACK_WEBHOOK_URL"})
        with dsl.ExitHandler(message, name="retraining"):
            chosen = prepare(select(
                pipeline=pipeline, run_uid=this_run, dt=dt, reference_dt=reference_dt, reference_run=reference_run, current_run=current_run,
                baseline_runs=baseline_runs, model=model, epochs=epochs,
            ), "1", "1536Mi", dataset=True)  # fmt: skip
            chosen.set_env_variable("MINIO_ENDPOINT", S3_URL)
            kubernetes.use_secret_as_env(chosen, S3_SECRET, {"secret_key": "APCL_S3_TRAINER_SECRET_KEY"})
            kubernetes.use_config_map_as_volume(chosen, MATCHES_CONFIG_MAP, mount_path="/matches")
            with dsl.If(chosen.outputs["run_id"] != NOTHING, name="new pictures"):
                learn(chosen, pipeline, baseline_runs, model, experiment, epochs, deadline_s)

    return retraining
