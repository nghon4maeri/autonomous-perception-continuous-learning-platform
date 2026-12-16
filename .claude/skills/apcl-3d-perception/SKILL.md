# APCL 3D Perception Skill

## When to Use

Activate for any work involving LiDAR point clouds or 3D bounding boxes:
- Implementing 3D object detection (PointPillars, CenterPoint, BEVFusion)
- Writing point cloud preprocessing (voxelization, pillarization, range projection)
- Building BEV (Bird's Eye View) representation modules
- Evaluating 3D detection metrics (3D mAP, NDS, ATE/ASE/AOE)
- Fusing LiDAR and camera features (multi-modal 3D detection)

## How It Works

1. **Format identification**: confirm point cloud format via `frame.lidar.point_cloud_format` — `kitti_bin` (N×4 float32), `pcd`, `npy`, `nuscenes_pcd`, `waymo_range_image`, `feather`
2. **Coordinate frame verification**: check `frame.annotations[i].bbox_3d.coordinate_frame` — this must match the frame expected by the model
3. **Point cloud loading**: for kitti_bin, `pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)` (x, y, z, intensity)
4. **Range filtering**: apply range filter matching model's voxel grid extent (e.g., x: [-50, 50], y: [-50, 50], z: [-5, 3])
5. **Voxelization**: check voxel size matches model config (PointPillars: 0.16m typical)
6. **BEV grid**: confirm resolution (0.1–0.2m), spatial extent, and channel count match model head input
7. **3D bbox evaluation**: use dataset-official evaluation scripts — do NOT reimplement metrics

## Domain Knowledge

**Coordinate frames by dataset:**
- KITTI: LiDAR in Velodyne frame (X=forward, Y=left, Z=up); annotations in **camera frame** (X=right, Y=down, Z=forward); transform: Tr_velo2cam + R_rect
- nuScenes: LiDAR and annotations both in **ego frame** at annotation timestamp
- CARLA: left-handed Unreal Engine (X=forward, Y=right, Z=up) — apply Y-sign flip for ROS interop
- Waymo: annotations in **vehicle frame** (X=forward, Y=left, Z=up)

**kitti_bin format:**
- N×4 float32: `[x, y, z, intensity]`
- Intensity range: [0.0, 1.0] (some variants: [0, 255] — check before normalizing)

**BEV grid construction:**
- Grid resolution determines spatial precision; 0.05m is high-res but memory-intensive
- RTX 4060 fits roughly 1M voxels before OOM at fp32 — test on `local-dev` profile first

**nuScenes evaluation metrics:**
- NDS = 0.5 × mAP + 0.5 × (1−mATE + 1−mASE + 1−mAOE + 1−mAVE + 1−mAAE) / 5
- Requires velocity fields (velocity_x, velocity_y) in Annotation for AVE metric

## Engineering Standards

- `bbox_3d.coordinate_frame` must ALWAYS be explicitly set — never leave as None
- Document coordinate frame in every function that produces or consumes 3D bboxes
- Apply CARLA→ROS transform before fusing CARLA data with real-world datasets
- Velocity fields (`velocity_x`, `velocity_y`) required for nuScenes NDS evaluation
- LiDAR format must be in `validate_sensor_frame()` approved list (`valid_formats` in `validation.py`)
- Never exceed RTX 4060's 8GB VRAM — validate peak memory before full training

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| 3D boxes appear in wrong position | Coordinate frame mismatch | Check which frame the model expects vs which frame bboxes are in |
| All LiDAR detections near origin | Wrong range filter | Verify range parameters match dataset coordinate frame |
| CARLA objects appear mirrored | Missing Y-sign flip | Apply `ros_y = -carla_y` transform |
| OOM during voxelization | Too many points or too fine voxels | Reduce range or increase voxel size |
| NDS lower than expected | Velocity not set in Annotation | Set `velocity_x` and `velocity_y` for nuScenes |

## Testing Requirements

- Test LiDARData point cloud loads and has shape (N, 4)
- Test `bbox_3d.coordinate_frame` is not None on every annotation from each adapter
- Test BEV projection is non-empty for valid KITTI frame
- Test CARLA→ROS transform: a point at (1, 1, 0) in CARLA → (1, -1, 0) in ROS
- Test range filter removes points outside expected bounds

## Acceptance Criteria

- 3D bbox predictions appear in correct position when overlaid on LiDAR visualization
- `validate_sensor_frame()` passes (no issues) for every frame from every adapter
- NDS/mAP within 2% of published baseline on nuScenes val mini
- CARLA-sourced data fuses correctly with real-world data after coordinate transform
