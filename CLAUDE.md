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

# Run perception tests
pytest tests/perception/ -v

# Lint
ruff check src/
```

---

## Installed Claude Code Integrations

### Plugins (user scope)
- `context7@claude-plugins-official` — fetches current API docs (FastAPI, Kubernetes, etc.)
- `nvidia-skills@nvidia-official` — NVIDIA skill discovery
- `nvidia-tao-toolkit@nvidia-official` — 82 vision AI training skills (YOLO, detection, segmentation)
- `ros2-engineering@ros2-engineering-skills` — ROS 2 architecture, QoS, tf2, Nav2 guidance

### Skills (project scope, `~/.claude/skills/`)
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
├── docs/
│   └── development/
│       └── ENVIRONMENT_AUDIT.md     # Phase 0+1 audit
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

| Dataset | Purpose | Location |
|---|---|---|
| KITTI | 2D/3D detection, Camera-LiDAR calibration | MinIO: `apcl-data/kitti/` |
| nuScenes | Multi-modal sensor, temporal perception | MinIO: `apcl-data/nuscenes/` |
| Waymo Open | 3D detection, LiDAR perception | MinIO: `apcl-data/waymo/` |
| Argoverse 2 | Motion forecasting, replay | MinIO: `apcl-data/argoverse2/` |

Start with CARLA-generated data to avoid downloading large datasets early.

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
