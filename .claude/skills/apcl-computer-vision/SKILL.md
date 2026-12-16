# APCL Computer Vision Skill

## When to Use

Activate for any work in `src/perception/detection/`, `src/perception/segmentation/`, or `src/perception/tracking/`:
- Implementing or debugging YOLO v8/v11 detection pipelines
- Writing SAM 2.1 instance segmentation code
- Implementing ByteTrack, OC-SORT, or BoT-SORT multi-object tracking
- Evaluating detection/tracking metrics (mAP, MOTA, AMOTA)
- Exporting models to ONNX for KServe deployment
- Benchmarking inference latency on RTX 4060

## How It Works

1. **Model setup**: verify output tensor shape matches dataset class count from `adapter.class_names()`
2. **Device check**: confirm CUDA is available (`torch.cuda.is_available()`) before loading to GPU; fall back to CPU with warning
3. **Preprocessing audit**: confirm normalization/resize pipeline matches the training-time config (not just inference-time defaults)
4. **NMS check**: verify IoU threshold and score threshold are set for the target use case
5. **Inference**: run single-frame forward pass to validate output format before full evaluation
6. **ONNX export**: `torch.onnx.export(model, dummy_input, "model.onnx", opset_version=17)` then reload and validate output matches PyTorch outputs within 1e-5
7. **Latency benchmark**: 10 warmup iterations, then median over 100 iterations at batch=1

## Domain Knowledge

**Detection metrics:**
- mAP@0.5: mean Average Precision at IoU threshold 0.5
- mAP@0.5:0.95: COCO-style, averaged over IoU 0.5–0.95 (step 0.05)
- Difficulty levels (KITTI): easy / moderate / hard based on truncation, occlusion, height

**Tracking metrics:**
- MOTA = 1 − (FN + FP + IDs) / GT (nuScenes: AMOTA averages over recall thresholds)
- ByteTrack: two-stage association — high-score detections first, then low-score second round with existing tracks
- OC-SORT: orbital motion model compensates for missed detections by maintaining virtual trajectory

**Class taxonomy:**
- KITTI: Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc, DontCare
- nuScenes: 10 classes (car, truck, bus, trailer, construction_vehicle, pedestrian, motorcycle, bicycle, traffic_cone, barrier)
- NEVER hardcode — always read from `adapter.class_names()`

## Engineering Standards

- Class count must come from `adapter.class_names()` — never hardcode
- Log model config hash to MLflow: `mlflow.log_param("model_config_hash", hash_config(cfg))`
- Inference latency target: **<50ms per frame** on RTX 4060 at fp16, 1280×720 input
- ONNX export is **required** before KServe deployment (Triton backend: onnxruntime or tensorrt)
- mAP regression: new code must not degrade val mAP by more than 2% from baseline
- DontCare class (KITTI): exclude from mAP calculation — these are ignored regions

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Wrong output tensor shape | Class count mismatch | Re-check `adapter.class_names()` count vs model head |
| Very low mAP despite correct architecture | Preprocessing mismatch | Verify normalize mean/std match training config |
| Tracking ID explosion (IDs grow unbounded) | No track cleanup / high FP rate | Tune max_age and min_hits in tracker config |
| RTX 4060 OOM during training | Batch too large or image too big | Reduce batch_size or use 640×640 input |
| ONNX export fails on custom op | Non-standard op in model | Add custom ONNX op or replace with standard equivalent |

## Testing Requirements

- Test inference with single synthetic frame (all zeros, correct dtype/shape)
- Test ONNX export: export → reload → compare outputs (`np.allclose(pt_out, onnx_out, atol=1e-5)`)
- Test output tensor shape: `[batch, num_classes + 5, anchors]` for YOLO-style
- Test NMS output: each detection has `[x1, y1, x2, y2, score, class_id]`
- Test ByteTrack output: each track has persistent integer ID across frames

## Acceptance Criteria

- Model loads without error on CUDA (if available) or CPU
- Single-frame inference produces detections with correct class IDs
- mAP on KITTI val within 2% of published baseline for the chosen model
- ONNX export succeeds and re-loaded model produces identical outputs
- Inference latency <50ms at fp16 on RTX 4060 (batch=1, 1280×720)
