# APCL Sensor Fusion Skill

## When to Use

Activate for Camera-LiDAR calibration or EKF sensor fusion work in `src/fusion/`:
- Implementing or debugging camera-LiDAR projection
- Validating calibration matrices from dataset adapters
- Writing or debugging Extended Kalman Filter state estimation
- Implementing multi-sensor data association
- Computing uncertainty estimates and covariance propagation
- Building time-to-collision or risk assessment modules

## How It Works

**Camera-LiDAR projection (KITTI):**
1. Load calibration: `P2` (3×4), `R_rect` (3×3), `Velo2Cam` (4×4) via `adapter.get_calibration(seq_id)`
2. Filter LiDAR points in front of camera: `pts[:, 0] > 0` (positive Z in camera frame)
3. Project: `pts_hom → R_rect @ Velo2Cam @ pts_hom → P2 @ rect_pts`
4. Clip to image bounds: keep only pixels where `0 ≤ u < W` and `0 ≤ v < H`
5. Visualize depth coloring for sanity check

**EKF state estimation:**
1. Define state vector `x = [x, y, vx, vy, yaw]` (5-DoF) — document which coordinate frame
2. Define process noise `Q` (5×5) and measurement noise `R` (depends on sensor)
3. Predict: `x_pred = F @ x; P_pred = F @ P @ F.T + Q`
4. Update: `K = P_pred @ H.T @ inv(H @ P_pred @ H.T + R); x = x_pred + K @ (z - H @ x_pred)`
5. Assert `P` remains positive definite after every update (check eigenvalues > 0)

**CARLA → ROS coordinate transform:**
- CARLA (Unreal Engine, left-handed): X=forward, Y=right, Z=up
- ROS (right-handed): X=forward, Y=left, Z=up
- Transform: `ros_y = -carla_y`, `ros_yaw = -carla_yaw`

## Domain Knowledge

**KITTI calibration files:**
- `P2`: 3×4 camera projection matrix for left color camera
- `R_rect`: 3×3 rectification rotation (make stereo coplanar)
- `Velo2Cam`: 4×4 Velodyne LiDAR to reference camera extrinsic
- Full projection: `u_hom = P2 @ R_rect_4x4 @ Velo2Cam @ pts_hom`

**Timestamp synchronization:**
- Camera-LiDAR sync tolerance: ≤100ms (100ms ≈ 2.8m at 100km/h)
- Log sync delta when |Δt| > 10ms — flag potential data quality issue
- nuScenes: each sample has explicit `timestamp_us` per sensor — use this for sync

**EKF convergence:**
- If `P` grows unbounded: measurement noise `R` is too small relative to `Q`
- If `P` stays near-zero and tracking is noisy: `Q` is too small
- Never invert a singular matrix — use `np.linalg.lstsq` or pseudoinverse as fallback

**intrinsic_matrix format (APCL schema):**
- Must be 3×3: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`
- Validated by `validate_sensor_frame()` — will flag wrong shape

## Engineering Standards

- Never hardcode calibration matrices — always read from `adapter.get_calibration(seq_id)`
- `intrinsic_matrix` must be 3×3 (enforced by `validate_sensor_frame`)
- EKF covariance `P` must pass positive-definite check after every update
- Apply CARLA→ROS transform before ANY fusion with real-world data
- Document coordinate frame in every function signature and docstring
- Timestamp difference must be logged when |Δt| > 10ms

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| LiDAR points projected outside image | Range filter not applied, or wrong extrinsic | Filter `z > 0` first; check Velo2Cam sign |
| EKF covariance grows unbounded | R too small | Increase measurement noise R |
| Objects appear mirrored (CARLA) | Missing Y-sign flip | Apply `ros_y = -carla_y` |
| Systematic projection error (~10px) | Stale or wrong calibration | Re-read calibration from adapter, verify P2 |
| `validate_sensor_frame` flags intrinsic | 2×2 or non-square matrix passed | Ensure `[[fx,0,cx],[0,fy,cy],[0,0,1]]` format |

## Testing Requirements

- Test LiDAR→camera projection: projected points are within `[0, W) × [0, H)` after filtering
- Test `intrinsic_matrix` shape: must be `(3, 3)` — use `validate_sensor_frame(frame)` and assert `issues == []`
- Test EKF: `P` has all positive eigenvalues after 10 prediction+update steps
- Test CARLA transform: point `(1.0, 2.0, 0.5)` CARLA → `(1.0, -2.0, 0.5)` ROS
- Test calibration loading: `adapter.get_calibration(seq_id)` returns dict with `P2` and `Velo2Cam` keys

## Acceptance Criteria

- LiDAR points project correctly onto camera image (visually verified on KITTI sample)
- EKF tracker maintains stable state for >100 consecutive frames without divergence
- CARLA→ROS transform tested and documented
- `validate_sensor_frame()` returns empty list for all fusion output frames
