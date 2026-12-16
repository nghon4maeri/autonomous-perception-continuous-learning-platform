# APCL Kubernetes GPU Deployment Skill

## When to Use

Activate for infrastructure work in `configs/kubernetes/`:
- Writing Kubernetes manifests for model serving with KServe
- Configuring Triton Inference Server on Kubernetes
- Setting up Istio routing for inference endpoints
- Debugging GPU pod scheduling on minikube RTX 4060
- Configuring Kubernetes RBAC with minimum permissions
- Writing Helm charts for APCL services

## How It Works

1. **Dry-run first**: always `kubectl apply --dry-run=client -f <manifest.yaml>` before applying
2. **GPU resource limit**: set `nvidia.com/gpu: "1"` in both requests and limits (RTX 4060: 1 GPU max)
3. **KServe InferenceService**: specify runtime (`triton`), storage URI (MinIO `apcl-models` bucket), and resource requirements
4. **Istio routing**: create `VirtualService` and `DestinationRule` for inference traffic; verify sidecar injection with namespace label `istio-injection=enabled`
5. **Secrets**: create `kubectl create secret generic apcl-minio-creds --from-literal=...` — never use ConfigMap for credentials
6. **Probes**: every inference pod must have `livenessProbe` (HTTP `/v2/health/live`) and `readinessProbe` (HTTP `/v2/health/ready`) configured

## Domain Knowledge

**APCL Kubernetes namespace:** `apcl`

**KServe InferenceService template:**
```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: apcl-detector
  namespace: apcl
spec:
  predictor:
    model:
      modelFormat:
        name: triton
      storageUri: s3://apcl-models/detector/v1
      resources:
        limits:
          nvidia.com/gpu: "1"
          memory: 6Gi
        requests:
          nvidia.com/gpu: "1"
          memory: 4Gi
```

**RTX 4060 constraints:**
- Maximum 1 GPU per node in minikube
- 8GB VRAM — set memory limit to 6–7Gi to leave room for CUDA overhead
- Never schedule two GPU-requiring pods simultaneously on the same node

**NVIDIA Container Toolkit:**
- Required for GPU passthrough in minikube
- Check: `kubectl describe node | grep nvidia.com/gpu`
- If missing: `minikube addons enable nvidia-gpu` or install nvidia-device-plugin DaemonSet

**Istio:**
- Label namespace: `kubectl label namespace apcl istio-injection=enabled`
- Verify sidecar: `kubectl describe pod <name> | grep istio-proxy`

## Engineering Standards

- **Never** use `ClusterRole: cluster-admin` — use scoped `Role` + `RoleBinding` in `apcl` namespace
- Always set CPU and memory limits (unbounded requests starve other workloads)
- GPU limit: `nvidia.com/gpu: "1"` maximum (RTX 4060 is single GPU)
- Credentials must be in `Secret` objects — never `ConfigMap`
- Every inference pod requires `livenessProbe` and `readinessProbe`
- Always `--dry-run=client` before `kubectl apply`
- Document resource requirements in comments: `# 6Gi = model (4GB) + CUDA overhead (2GB)`
- Test locally with minikube before proposing cloud deployment changes

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Pod stuck in `Pending` | GPU device plugin not running | Check `kubectl get pods -n kube-system | grep nvidia` |
| Pod `CrashLoopBackOff` with CUDA error | CUDA toolkit mismatch in container | Use CUDA container image matching host driver |
| Model download fails at startup | MinIO credentials wrong or bucket policy | Check Secret values and MinIO bucket policy |
| Pod OOM killed | Model too large for memory limit | Reduce limit if VRAM fits, or use quantized model |
| Istio sidecar not injected | Namespace not labeled | `kubectl label namespace apcl istio-injection=enabled` |

## Testing Requirements

- Validate manifest: `kubectl apply --dry-run=client -f <manifest>` exits 0
- Test pod starts: `kubectl wait --for=condition=Ready pod/<name> --timeout=120s`
- Test inference endpoint: `curl http://<svc>/v2/health/live` returns HTTP 200
- Test GPU visible: `kubectl exec <pod> -- nvidia-smi` shows RTX 4060
- Test secret not exposed: `kubectl get secret apcl-minio-creds -o yaml` has encrypted data

## Acceptance Criteria

- KServe InferenceService reaches `Ready: True` state
- Inference endpoint responds with HTTP 200 on health check
- GPU is correctly allocated (pod shows `nvidia.com/gpu: 1`)
- No `cluster-admin` role in any RBAC manifest
- All credentials in Kubernetes Secrets (verified — not in ConfigMaps)
