# APCL Dataset Engineering Skill

## When to Use

Activate for any work in `datasets/`:
- Writing a new dataset adapter implementing `DatasetAdapter`
- Creating or modifying dataset manifests in `datasets/manifests/`
- Designing train/val/test split strategies
- Running dataset validation pipelines
- Debugging `validate_sensor_frame()` failures
- Adding new datasets to `datasets/registry.yaml`

## How It Works

**Implementing a new adapter:**
1. Subclass `DatasetAdapter` from `datasets/adapters/base.py`
2. Implement abstract properties: `dataset_id`, `dataset_version`, `class_names`
3. Implement abstract methods: `list_sequences()`, `num_frames(seq_id)`, `iter_frames(seq_id)`, `get_calibration(seq_id)`
4. Apply compute profile cap: `local-dev` → 5 sequences max
5. Yield `SensorFrame` objects with all required fields set
6. Test against `tests/datasets/test_adapters.py` before merging

**Validation pipeline:**
1. Load frame from adapter: `frame = next(adapter.iter_frames(seq_id))`
2. Validate: `issues = validate_sensor_frame(frame)` — must return `[]`
3. Strict mode for Silver promotion: `validate_sensor_frame(frame, strict=True)` — raises `ValidationError` on any issue
4. Log split hash to MLflow: `mlflow.log_param("split_hash", adapter.compute_split_hash())`

**Sequence-level split design:**
- Identify all sequence IDs in the dataset
- Assign each sequence to exactly ONE split (train, val, or test)
- Use official splits when they exist — never create custom random splits for KITTI/nuScenes/Waymo/AV2
- Hash the split assignment: `adapter.compute_split_hash()` for reproducibility

## Domain Knowledge

**Canonical schema quick reference:**
```python
SensorFrame(
    dataset_id="kitti",
    sequence_id="000000",
    frame_id="000000",
    timestamp=1234567890.0,
    cameras={"cam2": CameraData(image_uri="file:///...", width=1242, height=375)},
    lidar=LiDARData(point_cloud_uri="file:///...", point_cloud_format="kitti_bin"),
    annotations=[Annotation(class_id=0, class_name="Car",
                            bbox_2d=BoundingBox2D(x_min=10, y_min=20, x_max=100, y_max=80),
                            bbox_3d=BoundingBox3D(..., coordinate_frame="camera"))],
)
```

**Official splits:**
- KITTI detection: train=3712 frames, val=7481 (scene-level, official)
- nuScenes: 700/150/150 (train/val/test) scenes — use `create_splits_scenes()` from devkit
- BDD100K: 70K/10K/20K (train/val/test) images
- Waymo, Argoverse 2: use official benchmark splits — do NOT create custom ones

**Withdrawn dataset:**
- Oxford RobotCar: **WITHDRAWN 2026-10-22** — do not add, do not use, do not download

**Supported LiDAR formats:** `kitti_bin`, `pcd`, `npy`, `numpy_structured`, `nuscenes_pcd`, `waymo_range_image`, `feather`

## Engineering Standards

- Split at **sequence level** ONLY — never frame level (temporal leakage prevention)
- Never mix frames from the same sequence across splits
- Never use Oxford RobotCar — withdrawn 2026-10-22
- `bbox_3d.coordinate_frame` must ALWAYS be explicitly set
- `tracking_id` must be a string (not int)
- `image_uri` must use `file://...` scheme — never raw paths
- `profile="local-dev"` during development — caps at 5 sequences to prevent RTX 4060 OOM
- Every CARLA run_id is a unique sequence — never reuse across train and val

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `validate_sensor_frame()` flags `coordinate_frame` | `bbox_3d.coordinate_frame = None` | Set explicitly: `coordinate_frame="camera"` |
| `validate_sensor_frame()` flags `degenerate bbox_2d` | x_max ≤ x_min | Clip to image bounds before creating `BoundingBox2D` |
| `compute_split_hash()` non-deterministic | `list_sequences()` returns unordered set | Sort sequences before hashing |
| Adapter returns frames out of order | No sort in `iter_frames()` | Sort by `frame_id` or `timestamp` within sequence |
| `test_manifest_passes_schema_validation` fails | Missing required manifest field | Check all required fields: id, name, version, tier, source_url, license, sensors, annotation_types, tasks, access_requirements, coordinate_frame |

## Testing Requirements

- `list_sequences()` returns non-empty `List[str]`
- `iter_frames(seq_id)` yields `SensorFrame` instances
- `validate_sensor_frame(frame)` returns `[]` for every yielded frame
- `compute_split_hash()` is deterministic (call twice on fresh instances, compare)
- Manifest passes `validate_manifest_yaml()` with no issues
- Registry references manifest id (test in `test_manifests.py`)

## Acceptance Criteria

- New adapter passes all tests in `tests/datasets/test_adapters.py`
- New manifest passes all tests in `tests/datasets/test_manifests.py`
- Split hash logged to MLflow in first training run using the adapter
- No Oxford RobotCar data in any split
- Full test suite: `pytest tests/datasets/ -v` → 65+ tests passing
