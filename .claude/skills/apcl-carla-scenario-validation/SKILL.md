# APCL CARLA Scenario Validation Skill

## When to Use

Activate for CARLA simulation work:
- Generating synthetic training or evaluation data with CARLA
- Writing scenario scripts for edge-case validation
- Validating perception models on controlled scenarios (night, rain, fog, dense traffic)
- Debugging CARLA coordinate frame issues when fusing with real-world data
- Recording CARLA data in APCL format for use with `CARLAAdapter`

> **Hardware constraint:** NEVER run CARLA + Kubernetes + Kafka + training simultaneously.
> CARLA alone uses ~4–6GB RAM. Total available: ~7.2GB.

## How It Works

**CARLA data recording:**
1. Connect: `client = carla.Client("localhost", 2000); world = client.get_world()`
2. Set scenario: weather preset, actor count, spawn points, random seed (`world.set_weather(...)`)
3. Attach sensors: RGB camera, LiDAR, IMU, GNSS — save to `datasets/{scenario}/run_{id}/`
4. Per frame: save `rgb/XXXXXXXX.png`, LiDAR (or labels), `labels/XXXXXXXX.json`
5. Save `metadata.json` at run root: `{scenario, weather, seed, camera: {width, height}}`
6. Validate every frame: `validate_sensor_frame(frame, strict=True)` before writing to Silver

**CARLA → ROS coordinate transform:**
- CARLA: left-handed Unreal Engine (X=forward, **Y=right**, Z=up)
- ROS: right-handed (X=forward, **Y=left**, Z=up)
- Apply: `ros_y = -carla_y`, `ros_yaw = -carla_yaw`
- This transform is REQUIRED before fusing CARLA actors with real-world sensors

**CARLAAdapter usage:**
```python
from datasets.adapters.carla.adapter import CARLAAdapter
adapter = CARLAAdapter(root=Path("datasets/"), split="train", profile="local-dev")
for seq_id in adapter.list_sequences():  # "night_rain/run_001"
    for frame in adapter.iter_frames(seq_id):
        assert frame.extra.get("weather") is not None
```

## Domain Knowledge

**CARLA actor classes:** Vehicle, Walker, TrafficLight, TrafficSign, Static, Dynamic, Other

**Scenario taxonomy for APCL:**
- `night_rain/run_001` — darkness + rain, medium traffic
- `dense_fog/run_001` — visibility <50m
- `high_traffic/run_001` — >50 vehicles
- `edge_cases/run_001` — unusual actor behaviors

**CARLA run as a sequence:**
- Each `{scenario}/run_{id}` is treated as one sequence
- NEVER use the same run_id in both train and val
- Run ID format: `run_{NNN}` where NNN is zero-padded integer

**Coordinate system note:**
- CARLA uses Unreal Engine's left-handed coordinate system
- Vehicle heading: a vehicle pointing "forward" in CARLA has yaw=0 meaning East in UE world coordinates
- Apply transform consistently — mixing CARLA and ROS frames without transform causes objects to appear mirrored

**Expected data volume:**
- 30fps, 1920×1080 RGB + 100K LiDAR points/frame ≈ ~15MB/frame
- Keep run lengths short (<100 frames) during `local-dev` profile to avoid disk exhaustion

## Engineering Standards

- Each CARLA run_id is a unique sequence — NEVER reuse across train and val
- Always set random seed before CARLA scenario (`random.seed(42)`)
- Record `metadata.json` with: `scenario`, `weather`, `seed`, `camera.width`, `camera.height`
- Validate every recorded frame: `validate_sensor_frame(frame, strict=True)` before Silver ingestion
- Tag all CARLA runs in MLflow: `mlflow.set_tag("source", "carla")`, `mlflow.set_tag("synthetic", "true")`
- Apply CARLA→ROS transform BEFORE any fusion with real-world datasets

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| CARLA server connection refused | Server not running | Start CARLA server on port 2000 first |
| Actor spawn fails | Spawn point collision | Reduce actor count or use `try_spawn_actor` with retry |
| LiDAR returns empty point cloud | Sensor attachment error | Check sensor blueprint and attachment transform |
| Objects appear mirrored after fusion | Missing CARLA→ROS transform | Apply `ros_y = -carla_y` to all CARLA actor positions |
| System OOM | CARLA + other services running simultaneously | Stop Kafka/K8s/training before starting CARLA |

## Testing Requirements

- `CARLAAdapter.list_sequences()` returns recorded run directories
- `validate_sensor_frame()` passes for every recorded frame
- `metadata.json` contains `scenario`, `weather`, `seed`, `camera` fields
- CARLA→ROS transform: point `(1.0, 2.0, 0.5)` CARLA → `(1.0, -2.0, 0.5)` ROS
- No CARLA run_id appears in both train and val splits

## Acceptance Criteria

- CARLA data recording pipeline runs and produces valid SensorFrame objects
- `validate_sensor_frame()` passes (strict mode) for all recorded frames
- CARLAAdapter reads recorded data correctly through the APCL adapter interface
- CARLA→ROS transform tested and documented
- Synthetic data tagged in MLflow with `source=carla`
