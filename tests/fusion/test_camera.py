import math

import numpy as np
import pytest

from datasets.adapters.kitti.calib import kitti_extrinsics
from datasets.adapters.schema import CameraData
from src.fusion.calibration.camera import Camera

# camera axes (X right, Y down, Z forward) seen from the ego frame (X forward, Y left, Z up)
AXES = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def make_camera(x=0.0, y=0.0, z=0.0, focal=700.0):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = AXES, (x, y, z)
    return Camera(np.array([[focal, 0, 600], [0, focal, 180], [0, 0, 1]]), pose, 1200, 360)


def test_known_points_land_on_known_pixels():
    pixels, depth, inside = make_camera(x=0.5).project([[10.5, 0, 0], [10.5, 1, 0], [10.5, 0, 1], [10.5, 20, 0], [-5, 0, 0]])
    assert np.allclose(pixels[:3], [[600, 180], [530, 180], [600, 110]])  # left is a smaller u, up is a smaller v
    assert np.allclose(depth, [10, 10, 10, 10, -5.5])
    assert inside.tolist() == [True, True, True, False, False]
    assert np.isnan(pixels[4]).all()


def test_direction_is_the_way_back():
    camera, point = make_camera(1.6, 0.1, 1.2), np.array([20.0, -4.0, 0.5])
    (u, v), = camera.project(point)[0]
    way = point - camera.to_ego[:3, 3]
    assert np.allclose(camera.direction(u, v), way / np.linalg.norm(way))


def test_same_pixels_as_the_projection_matrix_of_kitti():
    p2 = np.array([[721.5, 0, 609.6, 44.86], [0, 721.5, 172.9, 0.216], [0, 0, 1, 0.0027]])
    velo_to_cam = np.hstack([AXES.T, [[-0.004], [-0.076], [-0.27]]])
    to_ego, _ = kitti_extrinsics({"P2": p2.tolist(), "R0_rect": np.eye(3).tolist(), "Tr_velo_to_cam": velo_to_cam.tolist()})
    camera = Camera.from_frame(CameraData("file:///x.png", 1242, 375, p2[:, :3].tolist(), None, to_ego))
    points = np.array([[10, 2, -1], [35, -8, 0.5]], dtype=float)
    expected = p2 @ np.vstack([np.vstack([velo_to_cam, [0, 0, 0, 1]]) @ np.hstack([points, np.ones((2, 1))]).T])
    assert np.allclose(camera.project(points)[0], (expected[:2] / expected[2]).T)


def test_pixel_noise_as_an_angle():
    assert make_camera(focal=700).angle_std(7) == pytest.approx(math.atan(0.01))


def test_mirrored_or_missing_calibration_is_refused():
    pose = np.eye(4)
    pose[1, 1] = -1  # left-handed axes of CARLA
    with pytest.raises(ValueError, match="mirrored"):
        Camera(np.diag([700.0, 700, 1]), pose, 10, 10)
    with pytest.raises(ValueError, match="no calibration"):
        Camera.from_frame(CameraData("file:///x.png", 10, 10))
    with pytest.raises(ValueError, match="focal"):
        Camera(np.zeros((3, 3)), np.eye(4), 10, 10)
