# APCL Model Benchmarking Skill

## When to Use

Activate when measuring or comparing model performance:
- Running inference latency benchmarks on RTX 4060
- Computing mAP, AMOTA, ATE, FPS for detection/tracking evaluation
- Comparing candidate models for deployment decisions
- Detecting performance regression in CI
- Reporting benchmark results for research or documentation

## How It Works

**Latency benchmark protocol:**
1. Load model to CUDA (if available), set `model.eval()`
2. Warm up: run 10 forward passes (discard results)
3. Measure: run 100 forward passes, record per-iteration time with `torch.cuda.synchronize()` before stopping timer
4. Report: **median** (not mean — median is robust to GC pauses) and 95th percentile
5. Always benchmark at **batch=1** for deployment latency; also report throughput at optimal batch
6. Record GPU memory peak: `torch.cuda.max_memory_allocated() / 1e9` GB

**mAP evaluation:**
1. Run inference on the full val set (never test set during development)
2. Collect predictions: `[frame_id, class_id, score, x1, y1, x2, y2]`
3. Use dataset-official evaluation tool — do NOT reimplement PASCAL VOC mAP or nuScenes NDS
4. Log metrics to MLflow: `mlflow.log_metric("val_mAP_50", mAP, step=0)`

## Domain Knowledge

**Timing code (PyTorch):**
```python
import torch, time, statistics

model.eval()
times = []
with torch.no_grad():
    for i in range(110):  # 10 warmup + 100 measured
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(input_tensor)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if i >= 10:
            times.append((t1 - t0) * 1000)  # ms

latency_ms = statistics.median(times)
p95_ms = sorted(times)[94]
```

**RTX 4060 targets:**
| Metric | Target | Hard Limit |
|---|---|---|
| Latency (batch=1, 1280×720, fp16) | <50ms | 100ms |
| Throughput | >20 FPS | 10 FPS |
| Peak VRAM | <6GB | 7.5GB |
| mAP regression | 0% | -2% |

**Evaluation per dataset:**
- KITTI: official evaluation kit, `kitti_eval.cpp` or Python wrapper; mAP at IoU 0.7 (Car), 0.5 (Pedestrian), 0.5 (Cyclist)
- nuScenes: `nuscenes-devkit` `NuScenesEval`; NDS + mAP + TP metrics; test split requires server submission
- BDD100K: BDD100K official eval server; mAP@0.5
- Waymo: official metrics with 3D mAP/mAPH at LEVEL_1/LEVEL_2

**MLflow required benchmark params:**
- `hardware`: `"RTX 4060 8GB VRAM, 16GB RAM, Ubuntu 24.04 WSL2"`
- `batch_size`: integer
- `input_resolution`: e.g., `"1280x720"`
- `precision`: `"fp16"` or `"fp32"`
- `model_id`: model checkpoint or ONNX path hash

## Engineering Standards

- ALWAYS log benchmark results to MLflow with hardware tag
- NEVER report results without specifying batch size and input resolution
- Use official evaluation scripts — never reimplement metrics
- Random seed must be fixed before evaluation: `torch.manual_seed(42); np.random.seed(42)`
- Evaluate on val set ONLY during development (test set is for final paper submission)
- "SOTA" claims require side-by-side comparison with published baseline using identical evaluation protocol
- Report confidence interval or variance if running multiple seeds

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Latency highly variable | Other GPU processes running | Kill other GPU processes; check `nvidia-smi` |
| mAP much lower than expected | Wrong evaluation protocol | Verify IoU threshold and class mapping match official eval |
| Timing includes data loading | Timer placed outside DataLoader | Move timer to after data transfer to GPU |
| OOM during full val set | Accumulating outputs in memory | Flush predictions to disk every N frames |
| Warmup not done | First runs include CUDA JIT compilation | Always do ≥10 warmup iterations |

## Testing Requirements

- Benchmark produces consistent latency: variance across runs <10% (re-run 3 times)
- mAP from custom eval script matches official tool on 10-sample subset
- Benchmark results are logged to MLflow with all required params
- Peak VRAM reported and within RTX 4060 limit

## Acceptance Criteria

- Latency ≤50ms at batch=1, fp16, 1280×720 on RTX 4060
- mAP within 2% of published baseline using official evaluation script
- All metrics logged to MLflow with hardware tag
- Benchmark is reproducible (same result on second run with same seed and hardware)
