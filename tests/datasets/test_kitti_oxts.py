"""Position of the KITTI vehicle from made-up GPS/IMU lines."""

import numpy as np
import pytest

from datasets.adapters.kitti.oxts import EARTH_RADIUS_M, ego_motion, load_ego_motion, read_oxts

IMU_TO_VELO = np.array([[1, 0, 0, -0.8], [0, 1, 0, 0.3], [0, 0, 1, -0.8], [0, 0, 0, 1.0]])


def lines(places, yaw, velocity=(0.0, 0.0), pitch=0.0):
    """``places``: meters east and north of a point in Karlsruhe. ``velocity``: north, east."""
    rows = np.zeros((len(places), 30))
    lat0, lon0 = 49.0, 8.4
    per_degree = EARTH_RADIUS_M * np.pi / 180
    rows[:, 0] = [lat0 + n / per_degree for _, n in places]
    rows[:, 1] = [lon0 + e / per_degree / np.cos(np.radians(lat0)) for e, _ in places]
    rows[:, 2], rows[:, 4], rows[:, 5], rows[:, 6:8] = 110, pitch, yaw, velocity
    return rows


def test_driving_north_is_forward():
    poses, velocity = ego_motion(lines([(0, 0), (0, 5), (0, 10)], np.pi / 2, (10, 0)), IMU_TO_VELO)
    np.testing.assert_allclose(poses[0], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(poses[:, :3, 3], [[0, 0, 0], [5, 0, 0], [10, 0, 0]], atol=0.01)
    np.testing.assert_allclose(velocity, [[10, 0]] * 3, atol=1e-6)


def test_left_turn_moves_the_sensor_around_the_gps_box():
    yaw = np.array([0, np.pi / 2])
    poses, velocity = ego_motion(lines([(0, 0), (0, 0)], yaw, (3, 0)), np.array(IMU_TO_VELO) * [[1, 1, 1, 1], [1, 1, 1, 0], [1] * 4, [1] * 4])
    np.testing.assert_allclose(poses[1, :2, 0], [0, 1], atol=1e-6)  # looks left now
    np.testing.assert_allclose(poses[1, :2, 3], [-0.8, 0.8], atol=1e-6)  # the Velodyne is 0.8 m before the box
    np.testing.assert_allclose(velocity[0], [0, 3], atol=1e-6)  # north is left of a vehicle that looks east


def test_odom_is_level_when_the_drive_starts_on_a_slope():
    poses, _ = ego_motion(lines([(0, 0)], 1.0, pitch=0.1), np.eye(4))
    assert poses[0, 2, 0] == pytest.approx(-np.sin(0.1)) and poses[0, 1, 0] == pytest.approx(0, abs=1e-9)


def test_files_are_read_and_checked(tmp_path):
    for folder in ("oxts", "calib"):
        (tmp_path / "training" / folder).mkdir(parents=True)
    path, calib = tmp_path / "training/oxts/0001.txt", tmp_path / "training/calib/0001.txt"
    path.write_text("\n".join(" ".join(map(str, r)) for r in lines([(0, 0), (1, 0)], 0)) + " \n")
    calib.write_text("Tr_imu_velo " + " ".join(map(str, IMU_TO_VELO[:3].ravel())))
    poses, velocity = load_ego_motion(tmp_path, "0001")
    assert poses.shape == (2, 4, 4) and velocity.shape == (2, 2) and poses[1, 0, 3] == pytest.approx(1, abs=0.01)
    calib.write_text("")
    with pytest.raises(ValueError, match="no Tr_imu_velo"):
        load_ego_motion(tmp_path, "0001")
    for text in ("", "1 2 3", " ".join(["nan"] * 30)):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_oxts(path)
