# APCL Coordinate Frame Rules

Coordinate frame errors are silent and catastrophic — they cause 3D boxes to appear in wrong positions, sensor fusion to produce garbage, and EKF to diverge. Follow these rules exactly.

## Frame Conventions by Dataset

| Dataset | Annotation Frame | LiDAR Frame | Notes |
|---|---|---|---|
| KITTI | camera (X=right, Y=down, Z=forward) | Velodyne (X=forward, Y=left, Z=up) | Apply `Velo2Cam` + `R_rect` to transform |
| nuScenes | ego frame at annotation timestamp | ego frame | Each sensor has its own extrinsic to ego |
| CARLA | Unreal Engine left-handed (X=forward, **Y=right**, Z=up) | Same as world | Apply Y-sign flip for ROS interop |
| Waymo | vehicle frame (X=forward, Y=left, Z=up) | Vehicle frame | |
| ROS 2 | right-handed (X=forward, **Y=left**, Z=up) | — | Standard REP-103 |

## CARLA → ROS Transform (Required Before Any Fusion)

CARLA uses Unreal Engine's left-handed coordinate system. Always apply this transform before fusing CARLA data with real-world sensors:

```python
ros_x = carla_x
ros_y = -carla_y          # Y-axis sign flip
ros_z = carla_z
ros_yaw = -carla_yaw      # Yaw sign flip
```

**Never** mix CARLA and ROS frames without this transform.

## Documentation Rules

- Document the coordinate frame in every function signature that produces or consumes 3D bboxes.
- `bbox_3d.coordinate_frame` must ALWAYS be set explicitly — never leave as `None`.
- `validate_sensor_frame()` enforces 3×3 intrinsic_matrix — always pass the full camera matrix.

## EKF State Vector

- Document which coordinate frame the EKF state vector components are in.
- Velocity components (vx, vy) must be in the same frame as position (x, y).
- After every EKF update, verify covariance `P` is positive definite (all eigenvalues > 0).

## Intrinsic Matrix Format

All cameras must use the 3×3 intrinsic matrix format:
```
[[fx,  0, cx],
 [ 0, fy, cy],
 [ 0,  0,  1]]
```
This is enforced by `validate_sensor_frame()`. Two-row matrices or other shapes will be flagged.
