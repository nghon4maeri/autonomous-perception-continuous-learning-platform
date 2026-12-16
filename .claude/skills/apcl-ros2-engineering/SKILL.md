# APCL ROS 2 Engineering Skill

## When to Use

Activate for any work in `src/ros2/`:
- Writing rclpy or rclcpp nodes for perception, fusion, or ingestion
- Defining or debugging QoS profiles
- Configuring tf2 transforms and frame trees
- Writing ROS 2 launch files
- Bridging Kafka ↔ ROS 2 topics
- Debugging message flow or subscriber silence

> **Important:** ROS 2 Jazzy is NOT YET INSTALLED. Verify installation before testing:
> `ros2 --version` — if this fails, see `docs/development/ENVIRONMENT_AUDIT.md` Section 8 for install instructions.

## How It Works

1. **QoS selection**: choose profile based on message semantics:
   - Sensor data (camera, LiDAR, radar): `BestEffort + Volatile + depth=10`
   - Control / critical commands: `Reliable + TransientLocal + depth=10`
   - TF transforms: `BestEffort + Volatile + depth=100`
   - Services: `Reliable + TransientLocal + depth=10`
2. **Node structure**: use lifecycle nodes (`LifecycleNode`) for perception nodes — supports graceful startup/shutdown
3. **Clock usage**: always use `self.get_clock().now()` — never `time.time()` or `datetime.now()`
4. **Shutdown handler**: register `self.on_shutdown(callback)` to clean up resources
5. **Kafka bridge**: publish to ROS 2 topics from Kafka consumer; use `apcl.sensor.*` Kafka topics → `/apcl/sensor/*` ROS 2 topics
6. **tf2 lookup**: use a 5–10 second buffer; handle `TransformException` gracefully with logged warning

## Domain Knowledge

**APCL topic naming convention:**
- `/apcl/perception/detection` — 2D/3D detection results
- `/apcl/perception/tracking` — multi-object tracks
- `/apcl/fusion/ekf_state` — EKF-estimated object states
- `/apcl/sensor/camera/{cam_id}` — raw camera images
- `/apcl/sensor/lidar/points` — LiDAR point clouds
- `/apcl/ingestion/kafka_bridge/status` — Kafka bridge health

**QoS mismatch:**
- A publisher with `Reliable` and subscriber with `BestEffort` → subscriber receives messages
- A publisher with `BestEffort` and subscriber with `Reliable` → **silent failure** (no error, no messages)
- Always document QoS in every node's docstring

**tf2 frame conventions:**
- `map` → `odom` → `base_link` → `sensor_frames`
- Sensor frames: `camera_link`, `lidar_link`, `imu_link`
- APCL frame prefix: `apcl_` for custom frames

**Kafka ↔ ROS 2 bridge:**
- Kafka topic `apcl.sensor.camera` → ROS 2 `/apcl/sensor/camera/{cam_id}`
- Kafka topic `apcl.sensor.lidar` → ROS 2 `/apcl/sensor/lidar/points`
- Bridge node: `src/ros2/ingestion_node/`

## Engineering Standards

- Node namespace must start with `/apcl/`
- QoS profile must be documented in node class docstring
- Never use wall clock time — always `self.get_clock().now()`
- Every node must handle SIGTERM: implement `on_shutdown` callback that calls `destroy_node()`
- Every published message must have `header.stamp` and `header.frame_id` set
- QoS mismatch is a silent failure — always verify with `ros2 topic info -v <topic>`

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Subscriber never receives messages | QoS mismatch | Run `ros2 topic info -v` to compare publisher/subscriber QoS |
| tf2 `TransformException` | Wrong frame name or stale transform | Check frame spelling; verify transform publisher is running |
| Node crashes on SIGTERM | No shutdown handler | Add `self.on_shutdown(self._cleanup)` |
| Kafka bridge drops messages | Consumer group offset lag | Check `kafka-consumer-groups.sh --describe` |
| Clock drift between nodes | Using system clock instead of ROS clock | Replace all `time.time()` with `self.get_clock().now()` |

## Testing Requirements

- Test node starts cleanly (`rclpy.init()` → `create_node()` → `destroy_node()`)
- Test QoS configuration matches expected `QoSProfile` fields
- Test that published messages have `header.stamp` set (non-zero)
- Test shutdown: node terminates cleanly when `destroy_node()` is called
- Test Kafka→ROS bridge: message published to Kafka arrives on ROS 2 topic

## Acceptance Criteria

- Node starts and shuts down without errors
- QoS profile is compatible with intended subscribers (verified with `ros2 topic info -v`)
- All messages have correct frame_id and timestamp
- Kafka bridge passes round-trip test (message in → message out on ROS 2)
- ROS 2 Jazzy must be installed before any runtime testing
