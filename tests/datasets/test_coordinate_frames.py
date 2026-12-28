"""Phase 0.2 — coordinate_frame enum, validator enforcement and CARLA→ROS transform.

Rules: coordinate-frames rules, the design notes P0-5.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest

from datasets.adapters.schema import (
    Annotation,
    BoundingBox3D,
    CameraData,
    CoordinateFrame,
    LiDARData,
    RadarData,
    SensorFrame,
)
from datasets.adapters.validation import validate_sensor_frame


def _frame(**kw) -> SensorFrame:
    base = dict(
        dataset_id="kitti",
        sequence_id="0001",
        frame_id="000000",
        timestamp=0.0,
        cameras={"cam2": CameraData(image_uri="file:///tmp/x.png", width=10, height=10)},
    )
    base.update(kw)
    return SensorFrame(**base)


def _box(frame) -> BoundingBox3D:
    return BoundingBox3D(1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.1, coordinate_frame=frame)


class TestCoordinateFrameEnum:
    def test_members_match_proposal(self):
        assert {f.value for f in CoordinateFrame} == {
            "camera", "lidar", "radar", "ego", "base_link", "odom", "map", "carla_world",
        }

    def test_is_str_enum(self):
        assert CoordinateFrame.LIDAR == "lidar"
        assert CoordinateFrame("camera") is CoordinateFrame.CAMERA


class TestValidatorFrameChecks:
    @pytest.mark.parametrize("frame", ["camera", "lidar", "ego", CoordinateFrame.MAP])
    def test_valid_bbox_frame_passes(self, frame):
        f = _frame(annotations=[Annotation(class_id=0, class_name="Car", bbox_3d=_box(frame))])
        assert validate_sensor_frame(f) == []

    @pytest.mark.parametrize("frame", ["Lidar", "velodyne", "world", "vehicle", "ros", ""])
    def test_unknown_bbox_frame_flagged(self, frame):
        f = _frame(annotations=[Annotation(class_id=0, class_name="Car", bbox_3d=_box(frame))])
        issues = validate_sensor_frame(f)
        assert any("coordinate_frame" in i for i in issues), issues

    def test_none_bbox_frame_flagged(self):
        f = _frame(annotations=[Annotation(class_id=0, class_name="Car", bbox_3d=_box(None))])
        assert any("coordinate_frame" in i for i in validate_sensor_frame(f))

    def test_carla_world_rejected_after_ingestion(self):
        f = _frame(annotations=[
            Annotation(class_id=0, class_name="Car", bbox_3d=_box("carla_world"))
        ])
        assert any("carla_world" in i for i in validate_sensor_frame(f))

    def test_carla_world_allowed_when_ingestion_frames_allowed(self):
        f = _frame(annotations=[
            Annotation(class_id=0, class_name="Car", bbox_3d=_box("carla_world"))
        ])
        assert validate_sensor_frame(f, allow_ingestion_frames=True) == []

    def test_unknown_lidar_frame_flagged(self):
        lidar = LiDARData(point_cloud_uri="file:///tmp/x.bin", point_cloud_format="kitti_bin",
                          coordinate_frame="velodyne")
        assert any("lidar.coordinate_frame" in i for i in validate_sensor_frame(_frame(lidar=lidar)))

    def test_unknown_radar_frame_flagged(self):
        radar = {"front": RadarData(radar_uri="file:///tmp/r.pcd", coordinate_frame="RADAR")}
        assert any("coordinate_frame" in i for i in validate_sensor_frame(_frame(radar=radar)))


class TestCarlaToRos:
    def test_known_answer(self):
        from datasets.adapters.transforms import carla_to_ros_bbox

        carla = BoundingBox3D(10.0, 3.0, 0.5, 4.0, 2.0, 1.5, 90.0,
                              coordinate_frame=CoordinateFrame.CARLA_WORLD)
        ros = carla_to_ros_bbox(carla, yaw_in_degrees=True)
        assert ros.center_x == pytest.approx(10.0)
        assert ros.center_y == pytest.approx(-3.0)       # Y sign flip
        assert ros.center_z == pytest.approx(0.5)
        assert ros.yaw == pytest.approx(-math.pi / 2)    # deg→rad, then sign flip
        assert (ros.length, ros.width, ros.height) == (4.0, 2.0, 1.5)
        assert ros.coordinate_frame == CoordinateFrame.MAP

    def test_rejects_non_carla_input(self):
        from datasets.adapters.transforms import carla_to_ros_bbox

        with pytest.raises(ValueError):
            carla_to_ros_bbox(_box("lidar"))

    def test_radians_input(self):
        from datasets.adapters.transforms import carla_to_ros_bbox

        carla = BoundingBox3D(1.0, -2.0, 0.0, 1.0, 1.0, 1.0, 0.3,
                              coordinate_frame=CoordinateFrame.CARLA_WORLD)
        ros = carla_to_ros_bbox(carla, yaw_in_degrees=False)
        assert (ros.center_y, ros.yaw) == pytest.approx((2.0, -0.3))


class TestAdaptersEmitCanonicalFrames:
    def test_carla_adapter_emits_map_frame_in_radians(self):
        from datasets.adapters.carla.adapter import CARLAAdapter

        root = Path(tempfile.mkdtemp())
        seq = root / "town01" / "run_001"
        (seq / "rgb").mkdir(parents=True)
        (seq / "labels").mkdir(parents=True)
        (seq / "rgb" / "00000000.png").write_bytes(b"")
        (seq / "labels" / "00000000.json").write_text(json.dumps({"actors": [
            {"type": "Vehicle", "id": 5, "location": {"x": 10.0, "y": 3.0, "z": 0.5},
             "extent": {"x": 2.0, "y": 1.0, "z": 0.75}, "rotation": {"yaw": 90.0}},
        ]}))
        frame = next(CARLAAdapter(root, split="train").iter_frames("town01/run_001"))
        box = frame.annotations[0].bbox_3d
        assert box.coordinate_frame == CoordinateFrame.MAP
        assert box.center_y == pytest.approx(-3.0)
        assert box.yaw == pytest.approx(-math.pi / 2)
        assert validate_sensor_frame(frame) == []


class TestCarlaAdapterSafety:
    def _seq(self, actors, with_lidar=False):
        root = Path(tempfile.mkdtemp())
        seq = root / "town01" / "run_001"
        (seq / "rgb").mkdir(parents=True)
        (seq / "labels").mkdir(parents=True)
        (seq / "rgb" / "00000000.png").write_bytes(b"")
        if with_lidar:
            (seq / "lidar").mkdir()
            (seq / "lidar" / "00000000.bin").write_bytes(b"\x00" * 16)
        (seq / "labels" / "00000000.json").write_text(json.dumps({"actors": actors}))
        from datasets.adapters.carla.adapter import CARLAAdapter
        return next(CARLAAdapter(root, split="train").iter_frames("town01/run_001"))

    def test_actor_without_geometry_keeps_annotation_without_bbox(self):
        frame = self._seq([{"type": "Vehicle", "id": 9, "location": {"x": 1.0}}])
        assert len(frame.annotations) == 1
        ann = frame.annotations[0]
        assert ann.bbox_3d is None
        assert ann.tracking_id == "9"

    def test_converted_scan_is_lidar_and_passes(self):
        import os

        import numpy as np

        from datasets.adapters.carla.adapter import CARLAAdapter
        from datasets.adapters.carla.lidar import convert_run
        from datasets.adapters.kitti.lidar import load_kitti_bin
        from scripts.convert_carla_lidar import main

        root = Path(tempfile.mkdtemp())
        run = root / "town01" / "run_001"
        for name in ("rgb", "lidar"):
            (run / name).mkdir(parents=True)
        (run / "rgb" / "00000000.png").write_bytes(b"")
        (run / "metadata.json").write_text(json.dumps({"lidar_position": [0.5, 0.3, 1.9]}))
        raw = run / "lidar" / "00000000.bin"
        points = np.array([[10, 3, -1, 0.5], [5, -2, 0, 0.1]], dtype="<f4")
        raw.write_bytes(points.tobytes())

        assert main(["--root", str(root)]) == 0
        lidar = next(CARLAAdapter(root, split="train").iter_frames("town01/run_001")).lidar
        frame = next(CARLAAdapter(root, split="train").iter_frames("town01/run_001"))
        assert validate_sensor_frame(frame) == []
        assert lidar.coordinate_frame == CoordinateFrame.LIDAR
        assert [row[3] for row in lidar.extrinsic_matrix] == [0.5, 0.3, 1.9, 1.0]
        assert load_kitti_bin(lidar.point_cloud_uri) == pytest.approx(points * [1, -1, 1, 1])
        assert raw.read_bytes() == points.tobytes()  # the recording is never changed
        assert convert_run(run) == 0

        # copied by hand, still left-handed: not taken for a converted one
        (run / "lidar_ros" / raw.name).write_bytes(raw.read_bytes())
        assert next(CARLAAdapter(root, split="train").iter_frames("town01/run_001")).lidar.coordinate_frame == CoordinateFrame.CARLA_WORLD
        assert convert_run(run) == 1

        # recorded again: the old copy does not belong to it any more
        raw.write_bytes(points[:1].tobytes())
        assert next(CARLAAdapter(root, split="train").iter_frames("town01/run_001")).lidar.coordinate_frame == CoordinateFrame.CARLA_WORLD
        assert convert_run(run) == 1
        os.utime(raw, (2e9, 2e9))
        assert next(CARLAAdapter(root, split="train").iter_frames("town01/run_001")).lidar.coordinate_frame == CoordinateFrame.CARLA_WORLD

    def test_broken_scan_is_refused(self):
        from datasets.adapters.carla.lidar import to_right_handed

        with pytest.raises(ValueError, match="whole number of points"):
            to_right_handed(b"\x00" * 17)

    def test_unconverted_carla_lidar_blocked_from_silver(self):
        # CARLA point clouds are still left-handed → must not pass as a normal "lidar" frame
        frame = self._seq([], with_lidar=True)
        assert frame.lidar is not None
        assert frame.lidar.coordinate_frame == CoordinateFrame.CARLA_WORLD
        assert any("carla_world" in i for i in validate_sensor_frame(frame))
        assert validate_sensor_frame(frame, allow_ingestion_frames=True) == []
