"""Tests for the canonical sensor schema and validation utilities.

These tests do NOT require any dataset to be downloaded.
They verify schema correctness, validation logic, and adapter contracts.
"""

import pytest

from datasets.adapters.schema import (
    Annotation,
    BoundingBox2D,
    BoundingBox3D,
    CameraData,
    GPSData,
    IMUData,
    LiDARData,
    SensorFrame,
    SensorType,
)
from datasets.adapters.validation import (
    ValidationError,
    validate_annotation,
    validate_sensor_frame,
    validate_manifest_yaml,
    validate_sequence_split_integrity,
)


# ---------------------------------------------------------------------------
# Schema construction
# ---------------------------------------------------------------------------

def make_valid_frame(**overrides) -> SensorFrame:
    defaults = dict(
        dataset_id="test_dataset",
        sequence_id="seq_001",
        frame_id="000000",
        timestamp=1234567890.0,
        cameras={"front": CameraData(image_uri="file:///data/img.jpg", width=1280, height=720)},
    )
    defaults.update(overrides)
    return SensorFrame(**defaults)


class TestSensorFrameConstruction:
    def test_minimal_valid_frame(self):
        frame = make_valid_frame()
        assert frame.dataset_id == "test_dataset"
        assert frame.lidar is None
        assert frame.annotations == []
        assert frame.radar == {}
        assert frame.imu is None

    def test_bbox2d_dimensions(self):
        b = BoundingBox2D(x_min=10, y_min=20, x_max=110, y_max=120)
        assert b.width == 100
        assert b.height == 100

    def test_bbox3d_fields(self):
        b = BoundingBox3D(
            center_x=1.0, center_y=2.0, center_z=0.5,
            length=4.5, width=2.0, height=1.6,
            yaw=0.3, coordinate_frame="ego",
        )
        assert b.velocity_x is None
        assert b.velocity_y is None

    def test_sensor_frame_with_lidar(self):
        frame = make_valid_frame(
            lidar=LiDARData(
                point_cloud_uri="file:///data/pc.bin",
                point_cloud_format="kitti_bin",
            )
        )
        assert frame.lidar is not None
        assert frame.lidar.point_cloud_format == "kitti_bin"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidateSensorFrame:
    def test_valid_frame_no_issues(self):
        frame = make_valid_frame()
        issues = validate_sensor_frame(frame)
        assert issues == []

    def test_empty_dataset_id(self):
        frame = make_valid_frame(dataset_id="")
        issues = validate_sensor_frame(frame)
        assert any("dataset_id" in i for i in issues)

    def test_negative_timestamp(self):
        frame = make_valid_frame(timestamp=-1.0)
        issues = validate_sensor_frame(frame)
        assert any("timestamp" in i for i in issues)

    def test_no_sensors_raises_issue(self):
        frame = make_valid_frame(cameras={})
        issues = validate_sensor_frame(frame)
        assert any("no camera" in i.lower() for i in issues)

    def test_strict_mode_raises(self):
        frame = make_valid_frame(dataset_id="")
        with pytest.raises(ValidationError):
            validate_sensor_frame(frame, strict=True)

    def test_camera_zero_width(self):
        frame = make_valid_frame(
            cameras={"front": CameraData(image_uri="file:///img.jpg", width=0, height=720)}
        )
        issues = validate_sensor_frame(frame)
        assert any("width" in i for i in issues)

    def test_camera_bad_intrinsic_shape(self):
        frame = make_valid_frame(
            cameras={"front": CameraData(
                image_uri="file:///img.jpg", width=1280, height=720,
                intrinsic_matrix=[[1, 0], [0, 1]]  # wrong shape
            )}
        )
        issues = validate_sensor_frame(frame)
        assert any("3×3" in i for i in issues)

    def test_degenerate_bbox2d(self):
        frame = make_valid_frame(
            annotations=[Annotation(
                class_id=0, class_name="car",
                bbox_2d=BoundingBox2D(x_min=100, y_min=100, x_max=50, y_max=50)
            )]
        )
        issues = validate_sensor_frame(frame)
        assert any("degenerate" in i for i in issues)

    def test_zero_dimension_bbox3d(self):
        frame = make_valid_frame(
            annotations=[Annotation(
                class_id=0, class_name="car",
                bbox_3d=BoundingBox3D(
                    center_x=0, center_y=0, center_z=0,
                    length=0.0, width=2.0, height=1.6,
                    yaw=0.0, coordinate_frame="ego"
                )
            )]
        )
        issues = validate_sensor_frame(frame)
        assert any("length" in i for i in issues)

    def test_unknown_lidar_format(self):
        frame = make_valid_frame(
            cameras={},
            lidar=LiDARData(
                point_cloud_uri="file:///pc.xyz",
                point_cloud_format="xyz_unknown",
            )
        )
        issues = validate_sensor_frame(frame)
        assert any("point_cloud_format" in i for i in issues)


class TestSplitIntegrity:
    def test_empty_split(self):
        issues = validate_sequence_split_integrity([], "train")
        assert any("empty" in i.lower() for i in issues)

    def test_duplicate_sequence(self):
        issues = validate_sequence_split_integrity(["seq1", "seq2", "seq1"], "train")
        assert any("duplicate" in i.lower() for i in issues)

    def test_valid_split(self):
        issues = validate_sequence_split_integrity(["seq1", "seq2", "seq3"], "train")
        assert issues == []


class TestManifestValidation:
    def test_valid_manifest(self):
        manifest = {
            "id": "kitti", "name": "KITTI", "version": "1.0", "tier": 1,
            "source_url": "https://www.cvlibs.net/datasets/kitti/",
            "license": "CC BY-NC-SA 3.0",
            "sensors": ["camera", "lidar", "gps_imu"],
            "annotation_types": ["bbox_2d", "bbox_3d"],
            "tasks": ["object_detection", "tracking"],
            "access_requirements": "free_download",
            "coordinate_frame": "camera",
        }
        issues = validate_manifest_yaml(manifest)
        assert issues == []

    def test_manifest_missing_required_field(self):
        manifest = {"id": "kitti", "name": "KITTI"}
        issues = validate_manifest_yaml(manifest)
        assert len(issues) > 0
        assert any("version" in i for i in issues)

    def test_manifest_sensors_not_list(self):
        manifest = {
            "id": "kitti", "name": "KITTI", "version": "1.0", "tier": 1,
            "source_url": "https://example.com", "license": "CC",
            "sensors": "camera",  # should be a list
            "annotation_types": [], "tasks": [],
            "access_requirements": "free", "coordinate_frame": "camera",
        }
        issues = validate_manifest_yaml(manifest)
        assert any("list" in i for i in issues)
