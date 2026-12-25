"""KITTI point cloud loader and 3D box conversion between the label (camera) frame and the ego (Velodyne) frame."""

from __future__ import annotations

import math

import numpy as np
import pytest

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter
from datasets.adapters.kitti.boxes import ego_box_to_kitti, kitti_box_to_ego
from datasets.adapters.kitti.lidar import load_kitti_bin
from datasets.adapters.schema import BoundingBox3D, CoordinateFrame
from datasets.adapters.uri import to_file_uri
from src.fusion.tracker import Detection3D
from tests.datasets.test_kitti_calib_extrinsic import CX, FX, P2_03, _calib

# Axes only, no rectification and no lever arm: camera (right, down, forward) = velodyne (-y, -z, x).
SIMPLE = {
    "P2": [[FX, 0.0, CX, 0.0], [0.0, FX, 100.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    "R0_rect": np.eye(3).tolist(),
    "Tr_velo_to_cam": [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
}


def camera_box(x=2.0, y=1.0, z=20.0, yaw=0.3, frame=CoordinateFrame.CAMERA):
    return BoundingBox3D(x, y, z, length=4.0, width=1.8, height=1.5, yaw=yaw, coordinate_frame=frame)


def test_loader_reads_points_in_file_order(tmp_path):
    points = np.arange(12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "scan 1.bin"
    points.tofile(path)
    loaded = load_kitti_bin(to_file_uri(path))
    assert loaded.dtype == np.float32 and loaded.flags.writeable
    np.testing.assert_array_equal(loaded, points)


def test_loader_rejects_paths_and_truncated_files(tmp_path):
    path = tmp_path / "000000.bin"
    path.write_bytes(b"\0" * 20)
    with pytest.raises(ValueError, match="whole number"):
        load_kitti_bin(to_file_uri(path))
    with pytest.raises(ValueError, match="file://"):
        load_kitti_bin(str(path))


def test_loader_reads_what_the_adapter_points_at(tmp_path):
    velodyne = tmp_path / "training" / "velodyne"
    velodyne.mkdir(parents=True)
    np.ones((5, 4), dtype=np.float32).tofile(velodyne / "000000.bin")
    (tmp_path / "ImageSets").mkdir()
    (tmp_path / "ImageSets" / "train.txt").write_text("000000\n")
    (tmp_path / "ImageSets" / "val.txt").write_text("000001\n")
    frame = next(KITTIDetectionAdapter(root=tmp_path, split="train").iter_frames("000000"))
    assert load_kitti_bin(frame.lidar.point_cloud_uri).shape == (5, 4)


@pytest.mark.parametrize(("ry", "yaw"), [(0.0, -math.pi / 2), (-math.pi / 2, 0.0), (math.pi / 2, math.pi),
                                         (math.pi, math.pi / 2)])
def test_axes_and_yaw(ry, yaw):
    box = kitti_box_to_ego(camera_box(yaw=ry), SIMPLE)
    assert (box.center_x, box.center_y, box.center_z) == pytest.approx((20.0, -2.0, -1.0))
    assert (box.length, box.width, box.height) == (4.0, 1.8, 1.5)
    assert math.remainder(box.yaw - yaw, math.tau) == pytest.approx(0.0, abs=1e-12)
    assert box.coordinate_frame == CoordinateFrame.EGO
    Detection3D("Car", 0.9, box)  # the fusion tracker accepts it


def test_labels_are_in_camera_0_not_camera_2():
    """A point on the image: projecting the label with P2 == going to ego and back into camera 2."""
    calib = _calib()
    assert P2_03 != 0
    box = kitti_box_to_ego(camera_box(), calib)
    p2 = np.array(calib["P2"])
    expected = p2 @ [2.0, 1.0, 20.0, 1.0]
    r0, tr = np.eye(4), np.eye(4)
    r0[:3, :3], tr[:3, :] = calib["R0_rect"], calib["Tr_velo_to_cam"]
    in_cam0 = r0 @ tr @ [box.center_x, box.center_y, box.center_z, 1.0]
    np.testing.assert_allclose(in_cam0[:3], [2.0, 1.0, 20.0], atol=1e-5)  # not moved by the camera 2 baseline
    np.testing.assert_allclose(p2 @ in_cam0, expected, atol=1e-2)


@pytest.mark.parametrize("ry", [-3.1, -math.pi / 2, -0.4, 0.0, 1.2, 3.1])
def test_round_trip_with_a_real_calibration(ry):
    original = camera_box(x=-7.3, y=1.7, z=33.0, yaw=ry)
    ego = kitti_box_to_ego(original, _calib())
    back = ego_box_to_kitti(ego, _calib())
    assert (back.center_x, back.center_y, back.center_z) == pytest.approx((-7.3, 1.7, 33.0), abs=1e-9)
    assert math.remainder(back.yaw - ry, math.tau) == pytest.approx(0.0, abs=1e-9)
    assert back.coordinate_frame == CoordinateFrame.CAMERA
    assert math.remainder(ego.yaw + ry + math.pi / 2, math.tau) == pytest.approx(0.0, abs=0.02)  # small tilt only


def test_wrong_frame_or_calibration_is_refused():
    with pytest.raises(ValueError, match="camera frame"):
        kitti_box_to_ego(camera_box(frame=CoordinateFrame.EGO), SIMPLE)
    with pytest.raises(ValueError, match="ego or LiDAR"):
        ego_box_to_kitti(camera_box(), SIMPLE)
    with pytest.raises(ValueError, match="calibration"):
        kitti_box_to_ego(camera_box(), {"P2": SIMPLE["P2"]})
