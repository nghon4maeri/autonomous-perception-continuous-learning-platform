"""Review fixes for task 1.6: full P2 translation, singular guard, schema shape,
rigidity validation, key-alias conflicts."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from datasets.adapters.kitti.adapter import (
    KITTIDetectionAdapter,
    kitti_extrinsics,
    parse_kitti_calib_file,
)
from datasets.adapters.schema import CameraData, CoordinateFrame, LiDARData, RadarData, SensorFrame
from datasets.adapters.validation import validate_sensor_frame
from tests.datasets.test_kitti_calib_extrinsic import TR, _calib, _line, _rows
from tests.datasets.test_kitti_intrinsic import _detection_root

REAL_P2 = [721.5377, 0.0, 609.5593, 44.85728, 0.0, 721.5377, 172.854, 0.2163791,
           0.0, 0.0, 1.0, 0.002745884]


def _h(m3x4):
    h = np.eye(4)
    h[:3, :] = np.array(m3x4)
    return h


def test_full_translation_from_p2_matches_projection_at_short_range():
    calib = _calib()
    calib["P2"] = _rows(REAL_P2, 4)
    cam2_to_ego, _ = kitti_extrinsics(calib)
    r0 = np.eye(4)
    r0[:3, :3] = np.array(calib["R0_rect"])
    tr = _h(calib["Tr_velo_to_cam"])
    p2 = np.array(calib["P2"])
    for p in ([3.0, 0.2, -0.5, 1.0], [2.5, -1.0, 0.3, 1.0]):
        p = np.array(p)
        uvw = p2 @ r0 @ tr @ p
        ref = uvw[:2] / uvw[2]
        pc = np.linalg.inv(np.array(cam2_to_ego)) @ p
        uvw2 = p2[:, :3] @ pc[:3]
        np.testing.assert_allclose(uvw2[:2] / uvw2[2], ref, atol=1e-6)


def test_t_x_only_formula_would_be_wrong_for_real_p2():
    """Documents why t = inv(K) @ P2[:,3] is used (P2[0,3]/P2[0,0] is off by ~2 mm)."""
    k = np.array(_rows(REAL_P2, 4))[:, :3]
    t = np.linalg.solve(k, np.array(REAL_P2)[[3, 7, 11]])
    assert abs(t[0] - REAL_P2[3] / REAL_P2[0]) > 1e-3
    assert abs(t[2]) > 0


@pytest.mark.parametrize("which", ["R0_rect", "Tr_velo_to_cam"])
def test_singular_rotation_returns_none_with_warning(caplog, which):
    calib = _calib()
    calib[which] = [[0.0] * len(r) for r in calib[which]]
    with caplog.at_level(logging.WARNING):
        cam2, lidar = kitti_extrinsics(calib)
    assert cam2 is None and lidar == np.eye(4).tolist()
    assert which in caplog.text


def test_all_zero_r_rect_does_not_crash_iter_frames(tmp_path, caplog):
    text = (_line("P2", REAL_P2) + _line("R0_rect", [0.0] * 9) + _line("Tr_velo_to_cam", TR))
    root = _detection_root(tmp_path, text)
    with caplog.at_level(logging.WARNING):
        frame = next(KITTIDetectionAdapter(root, split="train", profile="local-dev")
                     .iter_frames("000000"))
    assert frame.cameras["cam2"].extrinsic_matrix is None
    assert frame.lidar.extrinsic_matrix == np.eye(4).tolist()


def test_nonfinite_rotation_returns_none(caplog):
    calib = _calib()
    calib["R0_rect"][0][0] = float("nan")
    with caplog.at_level(logging.WARNING):
        assert kitti_extrinsics(calib)[0] is None


@pytest.mark.parametrize("cls,kw", [
    (CameraData, dict(image_uri="file:///a", width=1, height=1)),
    (LiDARData, dict(point_cloud_uri="file:///a", point_cloud_format="kitti_bin")),
    (RadarData, dict(radar_uri="file:///a")),
])
def test_schema_rejects_non_4x4_extrinsic(cls, kw):
    with pytest.raises(ValueError, match="4"):
        cls(**kw, extrinsic_matrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    with pytest.raises(ValueError):
        cls(**kw, extrinsic_matrix=[[1, 0, 0, 0]] * 4 + [[0, 0, 0, 1]])
    cls(**kw, extrinsic_matrix=np.eye(4).tolist())
    cls(**kw, extrinsic_matrix=None)


def _frame_with_cam_ext(mat):
    cam = CameraData(image_uri="file:///a.png", width=10, height=10)
    cam.extrinsic_matrix = mat  # bypass __post_init__ shape check; validation must still catch it
    return SensorFrame(dataset_id="d", sequence_id="s", frame_id="f", timestamp=0.0,
                       cameras={"cam2": cam},
                       lidar=LiDARData(point_cloud_uri="file:///a.bin",
                                       point_cloud_format="kitti_bin",
                                       coordinate_frame=CoordinateFrame.LIDAR))


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:3, 3] = [1.0, 2.0, 3.0]
    return m


@pytest.mark.parametrize("mat", [
    np.diag([1.0, -1.0, 1.0, 1.0]),
    np.diag([2.0, 2.0, 2.0, 1.0]),
    np.array([[1.0, 0.1, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]),  # shear
])
def test_validation_rejects_non_rigid(mat):
    issues = validate_sensor_frame(_frame_with_cam_ext(mat.tolist()))
    assert any("camera[cam2]" in i and "not a rigid transform" in i for i in issues)


def test_validation_accepts_rotation_and_its_transpose():
    m = _rot_z(0.7)
    inv = np.eye(4)
    inv[:3, :3] = m[:3, :3].T  # transposed rotation (the inverse) is also rigid
    inv[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    assert validate_sensor_frame(_frame_with_cam_ext(m.tolist())) == []
    assert validate_sensor_frame(_frame_with_cam_ext(inv.tolist())) == []


def test_kitti_cam2_extrinsic_is_rigid_with_real_calib():
    calib = _calib()
    calib["P2"] = _rows(REAL_P2, 4)
    cam2, _ = kitti_extrinsics(calib)
    assert validate_sensor_frame(_frame_with_cam_ext(cam2)) == []


def _write(tmp_path, body):
    p = tmp_path / "c.txt"
    p.write_text(body)
    return p


def test_alias_conflict_keeps_first_and_warns(tmp_path, caplog):
    body = (_line("Tr_velo_cam", TR, False)
            + _line("Tr_velo_to_cam", [v + 1 for v in TR]))
    with caplog.at_level(logging.WARNING):
        calib = parse_kitti_calib_file(_write(tmp_path, body))
    assert calib["Tr_velo_to_cam"] == _rows(TR, 4)
    assert "line 1" in caplog.text and "line 2" in caplog.text


def test_alias_equal_values_accepted_silently(tmp_path, caplog):
    body = _line("Tr_velo_cam", TR, False) + _line("Tr_velo_to_cam", TR)
    with caplog.at_level(logging.WARNING):
        calib = parse_kitti_calib_file(_write(tmp_path, body))
    assert calib["Tr_velo_to_cam"] == _rows(TR, 4)
    assert caplog.text == ""
