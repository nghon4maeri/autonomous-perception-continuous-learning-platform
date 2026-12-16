# APCL MLOps Pipeline Skill

## When to Use

Activate for Track C platform work in `src/platform/` or `configs/`:
- Writing MLflow experiment logging code
- Implementing MinIO data operations (Bronze/Silver/Gold promotion)
- Writing Kafka producers or consumers
- Defining Kubeflow pipeline components
- Configuring Evidently drift monitoring
- Debugging training pipeline failures

## How It Works

**MLflow experiment lifecycle:**
1. `mlflow.set_experiment("apcl/<track>/<task>")` — always use `apcl/` prefix
2. `with mlflow.start_run() as run:` — always use context manager
3. Log required params FIRST: `split_hash`, `seed`, `hardware`, `dataset_id`
4. Log model config hash: `mlflow.log_param("model_config_hash", ...)`
5. Log metrics per epoch: `mlflow.log_metric("val_mAP", mAP, step=epoch)`
6. Log artifacts: ONNX model, evaluation results JSON
7. Record run ID for reproducibility

**MinIO Bronze → Silver → Gold promotion:**
1. **Bronze** (apcl-raw): ingest raw dataset files — write once, never overwrite; use versioned object keys
2. **Silver promotion** (apcl-silver): requires `validate_sensor_frame(frame) == []` with zero issues
3. **Gold promotion** (apcl-gold): requires evaluation gate — model trained on Gold must pass quality gate
4. **Models** (apcl-models): registered model versions with MLflow model registry

**Kafka producer/consumer:**
- Topics: `apcl.sensor.camera`, `apcl.sensor.lidar`, `apcl.inference.results`
- Always set `enable.auto.commit = False` and commit manually after processing
- Use schema registry or message schema validation before consuming

## Domain Knowledge

**Service startup:**
```bash
# Start Kafka
docker compose -f configs/docker/kafka-compose.yml up -d
# Start MinIO
docker compose -f configs/docker/minio-compose.yml up -d
# Start MLflow
docker compose -f configs/docker/mlflow-compose.yml up -d
# Kubernetes (only when needed — 7.2GB RAM available)
minikube start --driver=docker --cpus=6 --memory=8192
```

**MLflow required params (every training run):**
| Param | Value |
|---|---|
| `split_hash` | `adapter.compute_split_hash()` |
| `seed` | integer, e.g., 42 |
| `hardware` | `"RTX 4060 8GB VRAM, 16GB RAM, Ubuntu 24.04 WSL2"` |
| `dataset_id` | from `adapter.dataset_id` |
| `profile` | `"local-dev"` / `"local-gpu"` / `"cloud-scale"` |

**Memory constraint:**
- Never run CARLA + Kafka + Kubernetes + training simultaneously
- 7.2GB RAM available after OS overhead
- Full nuScenes (700 scenes) + Waymo simultaneously → OOM → use `local-dev` profile (5 sequences cap)

## Engineering Standards

- MLflow experiment prefix is ALWAYS `apcl/` — never use bare experiment names
- `split_hash` MUST be logged before model training begins
- Bronze data is IMMUTABLE — never `put_object` to overwrite an existing Bronze key; create new versioned key
- Silver promotion REQUIRES `validate_sensor_frame()` → empty issues list
- Model promotion requires passing the quality gate: val mAP improvement + latency within budget + CARLA test
- Rollback plan must be documented before every model deployment
- Kubeflow pipeline requires `minikube start` first — check cluster status before submitting

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| MLflow experiment not found | Wrong prefix or not created | `mlflow.set_experiment("apcl/<name>")` creates it |
| MinIO `NoSuchBucket` | Buckets not initialized | Run bucket initialization script from `scripts/` |
| Kafka consumer lag growing | Consumer too slow or partition count too low | Scale consumer group or increase partitions |
| Kubeflow pipeline fails to submit | Cluster not running | `minikube status` → `minikube start` if needed |
| Bronze data overwritten | Bug in write path | Add version suffix: `{key}/v{timestamp}` |

## Testing Requirements

- Test MLflow run logs `split_hash` as a param
- Test MinIO Bronze write is idempotent (second write creates new version, doesn't overwrite)
- Test Silver promotion: frame with validation issues is REJECTED
- Test Kafka producer/consumer round-trip: message in → message out within 1s
- Test model promotion gate: model without mAP improvement is blocked

## Acceptance Criteria

- MLflow experiment is under `apcl/` prefix with all required params logged
- Bronze data verified immutable after first write
- Silver pipeline rejects frames with `validate_sensor_frame()` issues
- Kafka round-trip test passes
- Training run is reproducible: same `split_hash` + `seed` + `hardware` → same val mAP (within noise)
