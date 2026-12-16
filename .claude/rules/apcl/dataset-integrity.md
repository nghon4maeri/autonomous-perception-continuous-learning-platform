# APCL Dataset Integrity Rules

These rules are NON-NEGOTIABLE for all APCL dataset operations. Data leakage destroys model evaluation validity.

## Split Rules

- **NEVER split at the frame level.** Always split at the sequence/scene/drive level. Frames within a sequence share temporal context, camera pose, lighting, and background — splitting them across train/val/test leaks all of these.
- **NEVER mix frames from the same sequence across train and val/test splits.** One sequence goes entirely to exactly one split.
- **NEVER use a sequence's future frames as training context for earlier frames.** Temporal order must be respected.
- **NEVER use the same synthetic CARLA run_id in both train and val.** Each run is a unique sequence.
- **ALWAYS use official benchmark splits when they exist** — KITTI detection, nuScenes, Waymo, Argoverse 2. Creating custom random splits makes benchmarking meaningless.

## Validation Rules

- **ALWAYS call** `validate_sensor_frame(frame)` before writing to Silver tier — zero issues required.
- **ALWAYS log** `adapter.compute_split_hash()` to MLflow before model training begins.
- `bbox_3d.coordinate_frame` must be explicitly set for every 3D annotation.
- `tracking_id` must be a string.
- `image_uri` must use the `file://` scheme.

## Oxford RobotCar

Oxford RobotCar was **WITHDRAWN on 2026-10-22**. It is no longer available.
- Do NOT plan any download of Oxford RobotCar.
- Do NOT add Oxford RobotCar to any pipeline.
- Do NOT reference Oxford RobotCar benchmarks as reproducible.
- Use CARLA synthetic data as a substitute for controlled scenario experiments.

## Development Profiles

- Use `profile="local-dev"` during development — caps at 5 sequences to prevent RTX 4060 OOM.
- Never run full nuScenes + Waymo loading simultaneously on the 16GB RAM system.
