"""The LiDAR detector without trained weights: its arithmetic, its frames and what it refuses."""

import math

import numpy as np
import pytest
import torch
import yaml

from src.common.types import CoordinateFrame
from src.fusion.calibration.camera import Camera
from src.perception.detection.pointpillars import (
    SENSOR_HEIGHT_M,
    Found,
    PointPillars,
    ego_boxes,
    without_overlap,
)

CAMERA = Camera(
    np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]]),
    np.array([[0, 0, 1, 0.0], [-1, 0, 0, 0], [0, -1, 0, 1.65], [0, 0, 0, 1]]), 1200, 360)


def config(places=3, features=("x", "y", "z", "intensity")):
    anchors = [("Car", [3.9, 1.6, 1.5], -1.75), ("Pedestrian", [0.8, 0.6, 1.7], -0.6)]
    return {
        "CLASS_NAMES": ["Car", "Pedestrian"],
        "DATA_CONFIG": {
            "POINT_CLOUD_RANGE": [0, -8, -3, 16, 8, 1], "POINT_FEATURE_ENCODING": {"used_feature_list": list(features)},
            "DATA_PROCESSOR": [
                {"NAME": "transform_points_to_voxels", "VOXEL_SIZE": [0.5, 0.5, 4], "MAX_POINTS_PER_VOXEL": places}],
        },
        "MODEL": {
            "NAME": "PointPillar", "VFE": {"NAME": "PillarVFE"}, "MAP_TO_BEV": {"NAME": "PointPillarScatter"},
            "BACKBONE_2D": {"NAME": "BaseBEVBackbone"},
            "DENSE_HEAD": {"NAME": "AnchorHeadSingle", "DIR_OFFSET": 0.78539, "ANCHOR_GENERATOR_CONFIG": [
                {"class_name": n, "anchor_sizes": [size], "anchor_rotations": [0, 1.57], "anchor_bottom_heights": [low]}
                for n, size, low in anchors]},
            "POST_PROCESSING": {
                "SCORE_THRESH": 0.1, "NMS_CONFIG": {"NMS_THRESH": 0.01, "NMS_PRE_MAXSIZE": 4096, "NMS_POST_MAXSIZE": 500}},
        },
    }


def padded(model, scan, places):
    """The published way to encode the pillars: a table with free places filled up with zeros."""
    low, size = np.array([0, -8, -3.0]), np.array([0.5, 0.5, 4])
    cells = {}
    for point in scan:
        cell = tuple(np.floor((point[:3] - low) / size).astype(int))
        if all(0 <= c < n for c, n in zip(cell, (32, 32, 1), strict=True)):
            cells.setdefault(cell, []).append(point)
    picture = np.zeros((64, 32, 32), dtype=np.float32)
    encoder = model.vfe.pfn_layers[0]
    for cell, points in cells.items():
        kept = np.array(points[:places])
        table = np.zeros((places, 10), dtype=np.float32)
        middle = (np.array(cell) + 0.5) * size + low
        table[: len(kept)] = np.c_[kept, kept[:, :3] - kept[:, :3].mean(0), kept[:, :3] - middle]
        with torch.no_grad():
            picture[:, cell[1], cell[0]] = torch.relu(encoder.norm(encoder.linear(torch.from_numpy(table)))).amax(0).numpy()
    return picture


def test_pillars_are_encoded_as_in_training():
    torch.manual_seed(0)
    model, rng = PointPillars(config()), np.random.default_rng(0)
    encoder = model.vfe.pfn_layers[0]
    encoder.norm.bias.data.uniform_(-1, 1)  # so that a free place counts in the maximum
    scan = np.c_[rng.uniform([-1, -9, -4], [17, 9, 2], (3000, 3)), rng.uniform(0, 1, 3000)].astype(np.float32)
    with torch.no_grad():
        picture = model._from_above(torch.from_numpy(scan))[0].numpy()
    assert np.abs(picture).sum() > 0
    np.testing.assert_allclose(picture, padded(model, scan, 3), atol=1e-4)


def only(model, anchor, code=(0, 0, 0, 0, 0, 0, 0), back=0):
    """The network answers the same everywhere: ``anchor`` is there, moved by ``code``."""
    head = model.dense_head
    for layer in (head.conv_cls, head.conv_box, head.conv_dir_cls):
        layer.weight.data.zero_()
    head.conv_cls.bias.data.fill_(-9)
    head.conv_cls.bias.data[anchor * 2 + anchor // 2] = 2.0  # two classes, two directions of each
    head.conv_box.bias.data[:] = torch.tensor(code, dtype=torch.float32).repeat(4)
    head.conv_dir_cls.bias.data[:] = torch.tensor([1.0 - back, back]).repeat(4)


@pytest.mark.parametrize("back", [0, 1])
def test_boxes_come_from_the_anchors(back):
    model = PointPillars(config())
    only(model, 3, code=(0.5, 0, 0.1, math.log(2), 0, 0, 0.2), back=back)
    found = model.detect(np.zeros((0, 4)))  # no point at all is a scan too
    assert set(found.names) == {"Pedestrian"} and found.scores == pytest.approx(1 / (1 + math.exp(-2)))
    first = found.boxes[0]
    assert first[:3] == pytest.approx([0.5, -8, -0.6 + 0.85 + 0.17], abs=1e-5)  # 0.5 of the diagonal of 0.8 x 0.6
    assert first[3:6] == pytest.approx([1.6, 0.6, 1.7])
    assert first[6] == pytest.approx(1.77 + back * math.pi, abs=1e-5)


def test_boxes_do_not_overlap_and_the_best_stays():
    boxes = np.array([
        [10, 0, 0, 4, 2, 1.5, 0], [10, 0.5, 0, 4, 2, 1.5, 0.3], [10, 2.1, 0, 4, 2, 1.5, 0],
        [14.5, 0, 0, 4, 2, 1.5, math.pi / 2], [16.0, 0, 0, 4, 2, 1.5, 0]])
    assert without_overlap(boxes, 0.01) == [0, 2, 3]
    assert without_overlap(boxes, 0.99) == [0, 1, 2, 3, 4]
    assert without_overlap(np.zeros((0, 7)), 0.01) == []


def test_scan_and_boxes_change_the_frame():
    class Model:
        def detect(self, scan):
            self.scan = scan
            return Found(np.array([[10, 1, -0.9, 4, 2, 1.5, 4.0], [20, 0, -0.9, 1, 1, 1.7, 0]]), np.array([0.9, 0.5]), ("Car", "Tram"))

    model = Model()
    points = np.array([[10, 0, 1.0, 0.3], [-10, 0, 1, 0.3], [10, 30, 1, 0.3]])  # ahead, behind, beside the picture
    before = points.copy()
    (car,) = ego_boxes(model, points, CAMERA, {"Car": "car"})
    np.testing.assert_allclose(model.scan, [[10, 0, 1 - SENSOR_HEIGHT_M, 0.3]])
    np.testing.assert_array_equal(points, before)
    assert (car.class_name, car.confidence, car.box.coordinate_frame) == ("car", 0.9, CoordinateFrame.EGO)
    assert car.box.center_z == pytest.approx(SENSOR_HEIGHT_M - 0.9) and car.box.yaw == pytest.approx(4 - math.tau)
    (car,) = ego_boxes(model, points, CAMERA, {"Car": "car"}, road_z=-SENSOR_HEIGHT_M)  # as in KITTI: the ego frame is at the sensor
    np.testing.assert_allclose(model.scan, points[:1])
    assert car.box.center_z == pytest.approx(-0.9)


def test_model_without_intensity_does_not_see_it():
    torch.manual_seed(0)
    model, rng = PointPillars(config(features="xyz")), np.random.default_rng(0)
    model.min_score = 0.0
    scan = np.c_[rng.uniform([0, -8, -3], [16, 8, 1], (500, 3)), np.zeros(500)]
    dark = model.detect(scan)
    scan[:, 3] = 1
    np.testing.assert_array_equal(dark.boxes, model.detect(scan).boxes)


def test_weights_must_fit_the_config(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config()))
    model = PointPillars(config())
    state = model.state_dict() | {"global_step": torch.zeros(1)}  # OpenPCDet stores it, and no anchors
    torch.save({"model_state": state}, tmp_path / "weights.pth")
    loaded = PointPillars.load(tmp_path / "weights.pth", tmp_path / "config.yaml")
    assert torch.equal(loaded.dense_head.conv_box.weight, model.dense_head.conv_box.weight) and not loaded.training
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config(features="xyz")))
    with pytest.raises(RuntimeError, match="size mismatch"):
        PointPillars.load(tmp_path / "weights.pth", tmp_path / "config.yaml")


def test_refuses_what_it_cannot_compute():
    other = config()
    other["MODEL"]["VFE"]["NAME"] = "MeanVFE"
    with pytest.raises(ValueError, match="MeanVFE"):
        PointPillars(other)
    other = config()
    other["DATA_CONFIG"]["DATA_PROCESSOR"][0]["VOXEL_SIZE"] = [0.5, 0.5, 2]
    with pytest.raises(ValueError, match="2 layers"):
        PointPillars(other)
    other = config()
    other["MODEL"]["DENSE_HEAD"]["ANCHOR_GENERATOR_CONFIG"].reverse()
    with pytest.raises(ValueError, match="order of the classes"):
        PointPillars(other)
    other = config()
    other["MODEL"]["DENSE_HEAD"]["DIR_LIMIT_OFFSET"] = 0.5
    with pytest.raises(ValueError, match="DIR_LIMIT_OFFSET"):
        PointPillars(other)
    with pytest.raises(ValueError, match="ring"):
        PointPillars(config(features=("x", "y", "z", "ring")))
    model = PointPillars(config())
    for scan in (np.zeros((5, 3)), np.array([[1.0, 0, np.nan, 0]])):
        with pytest.raises(ValueError, match="finite x, y, z"):
            model.detect(scan)
