"""Task 1.6: KITTI extrinsics (4x4, sensor -> ego=Velodyne) and robust calib parsing."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from datasets.adapters.kitti.adapter import (
    KITTIDetectionAdapter,
    KITTITrackingAdapter,
    kitti_extrinsics,
    parse_kitti_calib_file,
)
from datasets.adapters.schema import CameraData, CoordinateFrame, LiDARData, SensorFrame
from datasets.adapters.validation import validate_sensor_frame
from tests.datasets.test_adapters import write_fake_png
from tests.datasets.test_kitti_intrinsic import (
    _detection_root,
    _tracking_root,
)

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
P2_03 = -0.0597 * FX  # fx * t_x with t_x = -0.0597 m (cam2 is left of cam0 -> negative)
TX = P2_03 / FX
P2 = [FX, 0.0, CX, P2_03, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]
R0 = [float(v) for v in ["9.999239e-01", "9.837760e-03", "-7.445048e-03", "-9.869795e-03", "9.999421e-01", "-4.278459e-03", "7.402527e-03", "4.351614e-03", "9.999631e-01"]]  # real KITTI values (rigid to ~1e-7)
TR = [float(v) for v in ["7.533745e-03", "-9.999714e-01", "-6.166020e-04", "-4.069766e-03", "1.480249e-02", "7.280733e-04", "-9.998902e-01", "-7.631618e-02", "9.998621e-01", "7.523790e-03", "1.480755e-02", "-2.717806e-01"]]


def _line(key, vals, colon=True):
    return f"{key}{':' if colon else ''} " + " ".join(repr(v) for v in vals) + "\n"


def det_calib(colon=True):
    return (_line("P2", P2, colon) + _line("R0_rect", R0, colon)
            + _line("Tr_velo_to_cam", TR, colon))


def trk_calib(colon=False):
    return (_line("P2", P2, colon) + _line("R_rect", R0, colon)
            + _line("Tr_velo_cam", TR, colon) + _line("Tr_imu_velo", TR, colon))


def _rows(vals, n):
    return [vals[i * n:(i + 1) * n] for i in range(len(vals) // n)]


def _calib():
    return {"P2": _rows(P2, 4), "R0_rect": _rows(R0, 3), "Tr_velo_to_cam": _rows(TR, 4)}


def _expected_velo_to_cam2():
    r0 = np.eye(4)
    r0[:3, :3] = np.array(_rows(R0, 3))
    tr = np.eye(4)
    tr[:3, :] = np.array(_rows(TR, 4))
    tx = np.eye(4)
    tx[0, 3] = TX
    return tx @ r0 @ tr


def test_extrinsics_exact_values():
    cam2_to_ego, lidar_to_ego = kitti_extrinsics(_calib())
    assert lidar_to_ego == np.eye(4).tolist()
    assert np.array(cam2_to_ego).shape == (4, 4)
    np.testing.assert_allclose(cam2_to_ego, np.linalg.inv(_expected_velo_to_cam2()), atol=1e-12)
    assert cam2_to_ego[3] == [0.0, 0.0, 0.0, 1.0]


def test_round_trip_velo_cam2_velo():
    cam2_to_ego, _ = kitti_extrinsics(_calib())
    p = np.array([12.3, -4.5, 0.7, 1.0])
    p_cam2 = _expected_velo_to_cam2() @ p
    np.testing.assert_allclose(np.array(cam2_to_ego) @ p_cam2, p, atol=1e-9)


def test_p2_projection_matches_k_times_cam2_point():
    """P2 . R0 . Tr . p must equal K . (T_velo->cam2_rect . p) -> pins sign of t_x."""
    calib = _calib()
    cam2_to_ego, _ = kitti_extrinsics(calib)
    p = np.array([20.0, 3.0, -0.5, 1.0])
    p2 = np.array(calib["P2"])
    r0 = np.eye(4)
    r0[:3, :3] = np.array(calib["R0_rect"])
    tr = np.eye(4)
    tr[:3, :] = np.array(calib["Tr_velo_to_cam"])
    uvw = p2 @ r0 @ tr @ p
    pix_p2 = uvw[:2] / uvw[2]
    k = p2[:, :3]
    pc = np.linalg.inv(np.array(cam2_to_ego)) @ p  # velo -> cam2 via our extrinsic
    uvw2 = k @ pc[:3]
    np.testing.assert_allclose(uvw2[:2] / uvw2[2], pix_p2, atol=1e-6)
    # by hand: u = fx*x/z + cx with x including +t_x
    pc0 = r0 @ tr @ p
    u = FX * (pc0[0] + TX) / pc0[2] + CX
    v = FY * pc0[1] / pc0[2] + CY
    np.testing.assert_allclose(pix_p2, [u, v], atol=1e-6)


@pytest.mark.parametrize("missing", ["P2", "R0_rect", "Tr_velo_to_cam"])
def test_missing_key_gives_none_camera_and_warns(caplog, missing):
    calib = _calib()
    del calib[missing]
    with caplog.at_level(logging.WARNING):
        cam2_to_ego, lidar_to_ego = kitti_extrinsics(calib)
    assert cam2_to_ego is None
    assert lidar_to_ego == np.eye(4).tolist()
    assert missing in caplog.text


def test_validation_rejects_bad_extrinsics():
    cam = CameraData(image_uri="file:///a.png", width=10, height=10)
    cam.extrinsic_matrix = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]  # post-init bypass
    lidar = LiDARData(point_cloud_uri="file:///a.bin", point_cloud_format="kitti_bin",
                      coordinate_frame=CoordinateFrame.LIDAR,
                      extrinsic_matrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]])
    frame = SensorFrame(dataset_id="d", sequence_id="s", frame_id="f", timestamp=0.0,
                        cameras={"cam2": cam}, lidar=lidar)
    issues = validate_sensor_frame(frame)
    assert any("camera[cam2]" in i and "extrinsic" in i for i in issues)
    assert any("lidar" in i and "extrinsic" in i for i in issues)


def test_validation_accepts_good_extrinsics_and_none():
    eye = np.eye(4).tolist()
    cam = CameraData(image_uri="file:///a.png", width=10, height=10, extrinsic_matrix=eye)
    lidar = LiDARData(point_cloud_uri="file:///a.bin", point_cloud_format="kitti_bin",
                      coordinate_frame=CoordinateFrame.LIDAR, extrinsic_matrix=None)
    frame = SensorFrame(dataset_id="d", sequence_id="s", frame_id="f", timestamp=0.0,
                        cameras={"cam2": cam}, lidar=lidar)
    assert validate_sensor_frame(frame) == []


@pytest.mark.parametrize("colon", [True, False])
def test_detection_adapter_sets_4x4_extrinsics(tmp_path, colon):
    root = _detection_root(tmp_path, det_calib(colon))
    frame = next(KITTIDetectionAdapter(root, split="train", profile="local-dev")
                 .iter_frames("000000"))
    assert frame.lidar.extrinsic_matrix == np.eye(4).tolist()
    np.testing.assert_allclose(frame.cameras["cam2"].extrinsic_matrix,
                               kitti_extrinsics(_calib())[0], atol=1e-12)
    assert validate_sensor_frame(frame) == []


@pytest.mark.parametrize("colon", [False, True])
def test_tracking_calib_parsed_and_extrinsics_computed(tmp_path, colon):
    root = _tracking_root(tmp_path, trk_calib(colon))
    ad = KITTITrackingAdapter(root, split="val", profile="local-dev")
    calib = ad.get_calibration("0017")
    assert np.array(calib["R0_rect"]).shape == (3, 3)
    assert np.array(calib["Tr_velo_to_cam"]).shape == (3, 4)
    assert np.array(calib["Tr_imu_to_velo"]).shape == (3, 4)
    assert "Tr_velo_cam" not in calib and "R_rect" not in calib
    frame = next(ad.iter_frames("0017"))
    assert frame.lidar.extrinsic_matrix == np.eye(4).tolist()
    np.testing.assert_allclose(frame.cameras["cam2"].extrinsic_matrix,
                               kitti_extrinsics(_calib())[0], atol=1e-12)
    assert validate_sensor_frame(frame) == []


def test_garbage_line_warns_with_line_number(tmp_path, caplog):
    p = tmp_path / "c.txt"
    p.write_text(_line("P2", P2) + "this is garbage\n" + "P3: 1 2 3\n" + "K: a b c\n")
    with caplog.at_level(logging.WARNING):
        calib = parse_kitti_calib_file(p)
    assert "P2" in calib
    assert "line 2" in caplog.text and "line 3" in caplog.text and "line 4" in caplog.text


def test_tracking_test_split_reads_testing_dir(tmp_path):
    root = tmp_path
    for d in ("image_02/0003", "calib"):
        (root / "testing" / d).mkdir(parents=True)
    write_fake_png(root / "testing" / "image_02" / "0003" / "000000.png")
    write_fake_png(root / "testing" / "image_02" / "0003" / "000001.png")
    (root / "testing" / "calib" / "0003.txt").write_text(trk_calib(False))
    ad = KITTITrackingAdapter(root, split="test", profile="local-dev")
    assert ad.num_frames("0003") == 2
    assert "P2" in ad.get_calibration("0003")
