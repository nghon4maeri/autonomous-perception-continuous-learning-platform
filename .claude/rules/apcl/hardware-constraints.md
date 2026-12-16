# APCL Hardware Constraint Rules

The APCL development environment has hard limits. Exceeding them causes OOM crashes or system hangs.

## System Specifications

- **GPU:** NVIDIA RTX 4060 Laptop, 8GB VRAM
- **RAM:** 16GB total (~7.2GB available after OS and background services)
- **OS:** Ubuntu 24.04.4 LTS (WSL2)
- **CUDA:** Requires Windows host NVIDIA WSL2 driver — currently NOT working (`torch.cuda.is_available()` = False)

## Simultaneous Service Limits

**NEVER start all of these at once:**
- CARLA simulation server (~4–6GB RAM)
- Kafka + ZooKeeper (~1–2GB RAM)
- Kubernetes (minikube) (~2–4GB RAM)
- Model training (~3–8GB VRAM + 2–4GB RAM)

**Safe combinations:**
- CARLA only (no Kafka, no K8s, no training)
- Kafka + MLflow + MinIO (no CARLA, no K8s)
- Kubernetes + inference serving (no CARLA, no training)
- Dataset development (all services stopped)

## GPU Rules

- Always check `nvidia-smi` availability before GPU inference — WSL2 passthrough may fail silently
- Always check `torch.cuda.is_available()` and log the result before training
- If CUDA not available: log a warning and fall back to CPU (never crash silently)
- Peak VRAM budget: 7.5GB (leave 0.5GB for CUDA overhead)
- Never run two GPU-requiring workloads simultaneously

## Dataset Profile Rules

- Always use `profile="local-dev"` during development — this caps adapters at 5 sequences
- Never load full nuScenes (700 scenes) + Waymo simultaneously — OOM
- For benchmarking the full dataset, use `profile="local-gpu"` only when CUDA is confirmed working

## Kubernetes Rules

- Kubernetes cluster is **NOT running by default** — start only when needed
- Start command: `minikube start --driver=docker --cpus=6 --memory=8192 --disk-size=20g`
- Stop when done: `minikube stop` (frees ~2–4GB RAM)
- Never leave minikube running during CARLA sessions
