# APCL Platform — Claude Code Project Guide

**Project:** Autonomous Perception & Continuous Learning Platform  
**Domain:** Computer Vision · Robotics · Autonomous Systems · MLOps · Distributed AI  
**Type:** End-to-end ML platform for autonomous vehicles and mobile robots

---

## Project Architecture

The platform has three engineering tracks that build on each other:

**Track A — Computer Vision & Perception** (`src/perception/`)
- 2D detection (YOLOv8/v11), instance segmentation (SAM 2.1)
- 3D object detection, BEV representation
- Multi-object tracking (ByteTrack, OC-SORT, BoT-SORT)
- Model optimization and inference benchmarking

**Track B — Robotics & Sensor Fusion** (`src/fusion/`, `src/ros2/`)
- ROS 2 nodes (rclpy and rclcpp)
- Camera-LiDAR integration and calibration
- EKF-based sensor fusion
- Object tracking with uncertainty estimation

**Track C — Data Engineering, MLOps & Platform** (`src/platform/`, `configs/`)
- Kafka-based streaming data ingestion
- Dataset management with MinIO (Bronze/Silver/Gold layers)
- MLflow experiment tracking and model registry
- Drift monitoring with Evidently
- Kubeflow Pipelines for continuous retraining
- Kubernetes deployment (KServe, Istio, Kueue)

---

## Development Environment

**OS:** Ubuntu 24.04.4 LTS (WSL2)  
**Python:** 3.12.4 (Anaconda base — activate `apcl` conda env when it exists)  
**GPU:** NVIDIA RTX 4060 Laptop 8GB VRAM — `nvidia-smi` must be available before GPU inference  
**PyTorch:** 2.5.1+cu121 (CUDA 12.1 build — GPU passthrough required)

**Critical constraint:** Never start CARLA + Kafka + Kubernetes + model training simultaneously. Only 7.2 GB RAM available.

**Docker:** 29.4.2 (running)  
**Kubernetes:** kubectl + helm + minikube installed — cluster NOT running by default  
**ROS 2:** Jazzy — NOT YET INSTALLED (see docs/development/ENVIRONMENT_AUDIT.md Section 8)

See `docs/development/ENVIRONMENT_AUDIT.md` for full audit including missing deps and install order.

---

## Key Tools and Commands

```bash
# Start Kafka (local dev only)
docker compose -f configs/docker/kafka-compose.yml up -d

# Start MinIO
docker compose -f configs/docker/minio-compose.yml up -d

# Start MLflow
docker compose -f configs/docker/mlflow-compose.yml up -d

# Start local Kubernetes (only when needed)
minikube start --driver=docker --cpus=6 --memory=8192 --disk-size=20g

# Run all tests (dataset tests require no download)
pytest tests/datasets/ -v
pytest tests/perception/ -v

# Lint
ruff check src/

# Quality gate (run before every commit)
ruff check src/ && python -m pytest tests/ -x
```

---

## Installed Claude Code Integrations

### Plugins (user scope)
- `context7@claude-plugins-official` — fetches current API docs (FastAPI, Kubernetes, etc.)
- `nvidia-skills@nvidia-official` — NVIDIA skill discovery
- `nvidia-tao-toolkit@nvidia-official` — 82 vision AI training skills (YOLO, detection, segmentation)
- `ros2-engineering@ros2-engineering-skills` — ROS 2 architecture, QoS, tf2, Nav2 guidance
- `roboflow@roboflow` — Computer vision workflow and dataset management

### ECC (Everything Claude Code) — Integration Planned
- **ECC v2.2.3** at https://github.com/affaan-m/ECC — NOT YET INSTALLED
- Recommended install: `claude plugin add https://github.com/affaan-m/ECC.git --scope project`
- Selected ECC agents: planner, architect, code-reviewer, security-reviewer, python-reviewer, pytorch-build-resolver, mle-reviewer, performance-optimizer, tdd-guide, build-error-resolver, cpp-reviewer
- Selected ECC commands: /plan, /code-review, /build-fix, /tdd, /security-scan, /quality-gate, /checkpoint, /learn
- See `docs/development/ECC_AUDIT.md` for full audit and `docs/development/ECC_INTEGRATION.md` for install steps

### APCL Custom Skills (project scope, `.claude/skills/apcl-*/`)
- `apcl-computer-vision` — 2D detection (YOLO), segmentation (SAM 2.1), tracking (ByteTrack, OC-SORT)
- `apcl-3d-perception` — LiDAR processing, 3D detection, BEV representation
- `apcl-sensor-fusion` — Camera-LiDAR calibration, EKF, CARLA→ROS transform
- `apcl-ros2-engineering` — ROS 2 Jazzy nodes, QoS, tf2, Kafka bridge (ROS 2 not yet installed)
- `apcl-mlops-pipeline` — MLflow, MinIO Bronze/Silver/Gold, Kafka, Kubeflow
- `apcl-dataset-engineering` — DatasetAdapter interface, manifests, split validation
- `apcl-kubernetes-gpu-deployment` — KServe, Istio, GPU resource limits, minikube
- `apcl-model-benchmarking` — mAP, AMOTA, latency benchmarks on RTX 4060
- `apcl-carla-scenario-validation` — CARLA scenario recording, coordinate transforms
- `apcl-research-experiment-design` — experiment spec, hypothesis, ablation, reproducibility

### APCL Custom Agents (project scope, `.claude/agents/apcl-*.md`)
- `apcl-cv-engineer` — Track A: src/perception/
- `apcl-robotics-engineer` — Track B: src/ros2/
- `apcl-sensor-fusion-engineer` — src/fusion/, coordinate frame authority
- `apcl-mlops-engineer` — Track C: src/platform/, configs/
- `apcl-platform-engineer` — configs/kubernetes/, configs/docker/, .github/
- `apcl-qa-validation-engineer` — tests/, model promotion gate

### APCL Rules (project scope, `.claude/rules/apcl/`)
- `dataset-integrity.md` — split rules, validation rules, Oxford RobotCar prohibition
- `coordinate-frames.md` — per-dataset frame conventions, CARLA→ROS transform
- `hardware-constraints.md` — RTX 4060 / 16GB RAM service combinations, CUDA status
- `mlflow-tracking.md` — experiment naming, required params, model promotion

### External Skills (project scope, `~/.claude/skills/`) — do NOT modify
- `nvidia-skill-finder` — finds relevant NVIDIA skills for the current task
- `triton-onnx-model-repository` — Triton Inference Server config for ONNX/PyTorch
- `warp-eval` — GPU-accelerated simulation and robotics

### MCP Servers
- `kubernetes` — Kubernetes cluster management (active after `minikube start`)
- claude.ai Google Drive/Docs/Sheets/Slides — connected
- GitHub MCP — NOT YET CONFIGURED (requires PAT — see ENVIRONMENT_AUDIT.md Section E)
- Roboflow — NOT YET CONFIGURED (requires OAuth — see ENVIRONMENT_AUDIT.md Section B)

---

## Repository Structure (target)

```
.
├── CLAUDE.md                        # This file
├── README.md
├── configs/
│   ├── docker/                      # Docker Compose profiles
│   ├── kubernetes/                  # Helm charts and manifests
│   └── mlflow/                      # MLflow server config
├── datasets/
│   ├── README.md                    # Dataset catalogue and adapter guide
│   ├── registry.yaml                # Master dataset registry
│   ├── manifests/                   # Per-dataset YAML metadata
│   ├── schemas/                     # JSON Schema for manifests and sensor frames
│   ├── adapters/                    # Python adapters (schema, base, validation, per-dataset)
│   ├── splits/                      # Generated split YAML files (gitignored)
│   ├── processed/                   # Silver-tier processed data (gitignored)
│   └── metadata/                    # Cached dataset statistics (gitignored)
├── docs/
│   ├── development/
│   │   └── ENVIRONMENT_AUDIT.md     # Phase 0+1 audit
│   └── data/                        # Dataset strategy docs
│       ├── DATASET_STRATEGY.md
│       ├── DATASET_COMPARISON.md
│       ├── DATASET_LICENSES.md
│       ├── DATASET_DOWNLOAD_PLAN.md
│       ├── DATASET_SPLIT_POLICY.md
│       └── DATA_PIPELINE.md
├── src/
│   ├── perception/                  # Track A
│   │   ├── detection/               # 2D/3D object detection
│   │   ├── segmentation/            # Instance segmentation
│   │   ├── tracking/                # Multi-object tracking
│   │   └── bev/                     # BEV representation
│   ├── fusion/                      # Track B
│   │   ├── calibration/             # Camera-LiDAR calibration
│   │   ├── ekf/                     # Extended Kalman Filter
│   │   └── risk/                    # TTC and risk assessment
│   ├── ros2/                        # ROS 2 packages
│   │   ├── perception_node/
│   │   ├── fusion_node/
│   │   └── ingestion_node/
│   └── platform/                    # Track C
│       ├── ingestion/               # Kafka producers/consumers
│       ├── monitoring/              # Drift detection (Evidently)
│       ├── training/                # Kubeflow pipeline definitions
│       └── serving/                 # KServe model serving configs
├── tests/
│   ├── perception/
│   ├── fusion/
│   └── platform/
└── scripts/                         # Dev utility scripts
```

---

## Datasets

See `datasets/README.md` for the full catalogue and adapter interface.  
See `docs/data/` for strategy, comparison, licenses, download plan, split policy, and pipeline docs.

| ID | Tier | Status | Tasks |
|---|---|---|---|
| `kitti` | primary | available | detection, tracking |
| `nuscenes` | primary | registration_required | detection, tracking, prediction |
| `bdd100k` | primary | registration_required | detection, tracking, segmentation |
| `carla` | synthetic | available | detection, tracking, segmentation |
| `waymo` | primary | approval_required | detection, segmentation |
| `argoverse2` | primary | registration_required | detection, motion_forecasting |
| `tartanair` | synthetic | available | odometry, slam |
| `oxford_robotcar` | deprecated | **UNAVAILABLE** | withdrawn 2026-10-22 — do not use |

Start with CARLA-generated data to avoid downloading large datasets early.

---

## Dataset Handling Rules

**Data leakage prevention — these rules are non-negotiable:**

- **NEVER split datasets at the frame level.** Always split at the sequence/scene/drive level. Individual frames within a sequence share temporal context, camera pose, lighting, and background — splitting them across train/val/test leaks all of these.
- **NEVER mix frames from the same sequence across train and val/test splits.** One sequence goes entirely to one split.
- **NEVER use a sequence's future frames as training context for earlier frames in that sequence.** Temporal order must be respected within a sequence.
- **NEVER use the same synthetic CARLA run_id in both train and val.** Treat each run as a sequence.
- **ALWAYS use official benchmark splits when they exist** (KITTI detection, nuScenes, Waymo, Argoverse 2). Do not create custom random splits for datasets that have official ones — it makes benchmarking meaningless.
- **Log the split hash to MLflow** via `adapter.compute_split_hash()` for every training run. This enables exact split reproduction.

**Download and access rules:**

- Do NOT automatically download large datasets. Confirm with the user and verify credentials first.
- Do NOT fabricate dataset statistics, benchmark numbers, storage sizes, or license terms.
- Do NOT use Oxford RobotCar data or plan its download — the dataset was withdrawn on 2026-10-22.
- Waymo and Argoverse 2 require registration/approval before download — do not attempt automated download.
- Always verify download URLs at the official source before use; never hardcode unverified URLs.

**Storage and pipeline rules:**

- Raw data goes to MinIO `apcl-raw` bucket (Bronze layer) — immutable after ingestion.
- Processed data goes to `apcl-silver` (normalized, validated) and `apcl-gold` (training-ready).
- Never overwrite Bronze data; create a new versioned object instead.
- Always run `validate_sensor_frame()` before writing to Silver.

**Adapter usage rules:**

- Use `profile="local-dev"` during development — it caps at 5 sequences to avoid memory issues.
- Never run nuScenes full + Waymo + training simultaneously on RTX 4060 (8 GB VRAM, 16 GB RAM).
- CARLA adapter assumes left-handed Unreal Engine coordinates; apply the CARLA→ROS transform before fusion with real-world datasets.

---

## Conventions

- Python: `ruff` for linting, `pytest` for tests, `pydantic` for data models
- C++: C++17, CMake, `ament_cmake` for ROS 2 packages
- Kafka topics: `apcl.sensor.camera`, `apcl.sensor.lidar`, `apcl.inference.results`
- MinIO buckets: `apcl-raw`, `apcl-silver`, `apcl-gold`, `apcl-models`
- MLflow experiment prefix: `apcl/`
- Docker Compose profiles: `dev` (lightweight), `full` (all services)

---

## Safety Rules

- Do NOT start CARLA and the full Kubernetes stack simultaneously — use Docker Compose profiles
- Do NOT install CUDA toolkit without first checking NVIDIA driver version on Windows host
- Do NOT upgrade system packages without testing in an isolated environment first
- Do NOT grant Kubernetes MCP server cluster-admin — use a scoped ServiceAccount
- Always run GPU inference tests with `nvidia-smi` available, never blindly assume CUDA is working
