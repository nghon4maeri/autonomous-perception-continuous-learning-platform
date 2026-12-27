"""Finds cars, pedestrians and cyclists in one LiDAR scan with a PointPillars model trained by scripts/train_det3d.py.

Same computation as PointPillar of OpenPCDet (Apache-2.0, https://github.com/open-mmlab/OpenPCDet), but only with torch and
OpenCV: OpenPCDet has CUDA code that must be compiled on every machine. Layer names are the ones of OpenPCDet, so its
weights load as they are.

Frames: ``PointPillars`` works in the frame of its training data, the KITTI Velodyne (X forward, Y left, Z up, origin at
the sensor, 1.73 m above the road). ``ego_boxes`` takes and gives the ego frame of the vehicle.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame
from src.fusion.calibration.camera import Camera
from src.fusion.tracker import Detection3D

SENSOR_HEIGHT_M = 1.73  # of the Velodyne of KITTI above the road
CHANNELS = 64
LAYERS = ((64, 3, 1), (128, 5, 2), (256, 5, 4))  # channels, convolutions after the first one, factor back to one size
UP_CHANNELS = 128
BOX, DIRECTIONS = 7, 2
WITH_INTENSITY = ("x", "y", "z", "intensity")
MODEL_NAMES = {"NAME": "PointPillar", "VFE": "PillarVFE", "MAP_TO_BEV": "PointPillarScatter", "BACKBONE_2D": "BaseBEVBackbone",
               "DENSE_HEAD": "AnchorHeadSingle"}


@dataclass(frozen=True)
class Found:
    """``boxes`` (n, 7): x, y, z of the center, length, width, height, yaw. Highest score first."""

    boxes: np.ndarray
    scores: np.ndarray
    names: tuple[str, ...]


class _Points(nn.Module):
    """One vector for every pillar, from its points."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(features, CHANNELS, bias=False)
        self.norm = nn.BatchNorm1d(CHANNELS, eps=1e-3)

    def forward(self, features: torch.Tensor, pillar: torch.Tensor, count: torch.Tensor, places: int) -> torch.Tensor:
        x = torch.relu(self.norm(self.linear(features)))
        out = x.new_full((len(count), CHANNELS), -torch.inf).scatter_reduce_(0, pillar[:, None].expand_as(x), x, "amax")
        # In training a pillar with free places was filled up with zeros, and the zeros took part in the maximum.
        empty = torch.relu(self.norm(self.linear(features.new_zeros(1, features.shape[1]))))
        return torch.where((count < places)[:, None], torch.maximum(out, empty), out)


class _Encoder(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.pfn_layers = nn.ModuleList([_Points(features)])


def _layer(convolution: nn.Module, channels: int) -> list[nn.Module]:
    return [convolution, nn.BatchNorm2d(channels, eps=1e-3), nn.ReLU()]


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks, self.deblocks = nn.ModuleList(), nn.ModuleList()
        before = CHANNELS
        for channels, more, up in LAYERS:
            block = [nn.ZeroPad2d(1), *_layer(nn.Conv2d(before, channels, 3, stride=2, bias=False), channels)]
            for _ in range(more):
                block += _layer(nn.Conv2d(channels, channels, 3, padding=1, bias=False), channels)
            self.blocks.append(nn.Sequential(*block))
            back = nn.ConvTranspose2d(channels, UP_CHANNELS, up, stride=up, bias=False)
            self.deblocks.append(nn.Sequential(*_layer(back, UP_CHANNELS)))
            before = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for block, deblock in zip(self.blocks, self.deblocks, strict=True):
            x = block(x)
            out.append(deblock(x))
        return torch.cat(out, dim=1)


class _Head(nn.Module):
    def __init__(self, anchors: int, classes: int) -> None:
        super().__init__()
        channels = UP_CHANNELS * len(LAYERS)
        self.conv_cls = nn.Conv2d(channels, anchors * classes, 1)
        self.conv_box = nn.Conv2d(channels, anchors * BOX, 1)
        self.conv_dir_cls = nn.Conv2d(channels, anchors * DIRECTIONS, 1)


class PointPillars(nn.Module):
    """``config``: the pointpillar_apcl.yaml that the training stored."""

    def __init__(self, config: Mapping) -> None:
        super().__init__()
        model = config["MODEL"]
        names = {key: model[key] if key == "NAME" else model[key]["NAME"] for key in MODEL_NAMES}
        if names != MODEL_NAMES:
            raise ValueError(f"only {MODEL_NAMES} is supported, the config has {names}")
        voxels = next(p for p in config["DATA_CONFIG"]["DATA_PROCESSOR"] if p["NAME"] == "transform_points_to_voxels")
        head, after = model["DENSE_HEAD"], model["POST_PROCESSING"]
        measured = config["DATA_CONFIG"].get("POINT_FEATURE_ENCODING", {}).get("used_feature_list", WITH_INTENSITY)
        if tuple(measured) not in (WITH_INTENSITY, WITH_INTENSITY[:3]):
            raise ValueError(f"a point has x, y, z and maybe the intensity, the config wants {measured}")
        self.measured = len(measured)
        self.names: tuple[str, ...] = tuple(config["CLASS_NAMES"])
        self.area = tuple(float(v) for v in config["DATA_CONFIG"]["POINT_CLOUD_RANGE"])  # from x, y, z to x, y, z
        self.pillar = tuple(float(v) for v in voxels["VOXEL_SIZE"])
        self.places = int(voxels["MAX_POINTS_PER_VOXEL"])
        self.grid = tuple(round((self.area[i + 3] - self.area[i]) / self.pillar[i]) for i in range(3))
        if self.grid[2] != 1:
            raise ValueError(f"a pillar must have the whole height, the config has {self.grid[2]} layers")
        self.turn = float(head["DIR_OFFSET"])
        self.min_score, self.max_overlap = float(after["SCORE_THRESH"]), float(after["NMS_CONFIG"]["NMS_THRESH"])
        self.most_before, self.most = int(after["NMS_CONFIG"]["NMS_PRE_MAXSIZE"]), int(after["NMS_CONFIG"]["NMS_POST_MAXSIZE"])

        kinds = head["ANCHOR_GENERATOR_CONFIG"]
        if tuple(k["class_name"] for k in kinds) != self.names or any(
                k.get("align_center") or len(k["anchor_bottom_heights"]) != 1 for k in kinds):
            raise ValueError("the anchors must be in the order of the classes, at one height each, and not in the middle of their cell")
        if head.get("DIR_LIMIT_OFFSET", 0) != 0:
            raise ValueError(f"DIR_LIMIT_OFFSET must be 0, the config has {head['DIR_LIMIT_OFFSET']}")
        anchors = self._anchors(kinds)
        self.register_buffer("anchors", anchors.reshape(-1, BOX), persistent=False)
        self.vfe, self.backbone_2d = _Encoder(self.measured + 6), _Backbone()
        self.dense_head = _Head(anchors.shape[2], len(self.names))
        self.eval()

    @classmethod
    def load(cls, weights: Path, config: Path, device: str | torch.device = "cpu") -> PointPillars:
        """``weights``: the weights.pth of a training, which has only tensors."""
        model = cls(yaml.safe_load(Path(config).read_text()))
        state = torch.load(weights, map_location="cpu", weights_only=True)["model_state"]
        state.pop("global_step", None)
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    def _anchors(self, kinds: Sequence[Mapping]) -> torch.Tensor:
        """(rows, columns, anchors at one place, 7)"""
        columns, rows = self.grid[0] // 2, self.grid[1] // 2
        x = torch.linspace(self.area[0], self.area[3], columns)
        y = torch.linspace(self.area[1], self.area[4], rows)
        shapes = torch.tensor([
            [low + size[2] / 2, *size, yaw] for kind in kinds for low in kind["anchor_bottom_heights"]
            for size in kind["anchor_sizes"] for yaw in kind["anchor_rotations"]
        ])
        where = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).flip(-1)
        n = len(shapes)
        return torch.cat([where[:, :, None].expand(-1, -1, n, -1), shapes.expand(rows, columns, -1, -1)], -1)

    def _from_above(self, points: torch.Tensor) -> torch.Tensor:
        """The picture from above, (1, channels, rows, columns)."""
        low, size = points.new_tensor(self.area[:3]), points.new_tensor(self.pillar)
        cell = torch.floor((points[:, :3] - low) / size).long()
        inside = ((cell >= 0) & (cell < cell.new_tensor(self.grid))).all(1)
        points, cell = points[inside], cell[inside]
        picture = points.new_zeros(CHANNELS, self.grid[1] * self.grid[0])
        if len(points):
            index, order = torch.sort(cell[:, 1] * self.grid[0] + cell[:, 0], stable=True)
            used, pillar, count = torch.unique_consecutive(index, return_inverse=True, return_counts=True)
            first = torch.cumsum(count, 0) - count
            kept = torch.arange(len(index), device=index.device) - first[pillar] < self.places  # the first ones of the scan
            points, cell, pillar, count = points[order][kept], cell[order][kept], pillar[kept], count.clamp(max=self.places)
            mean = points.new_zeros(len(count), 3).index_add_(0, pillar, points[:, :3]) / count[:, None]
            middle = (cell + 0.5) * size + low
            features = torch.cat([points, points[:, :3] - mean[pillar], points[:, :3] - middle], 1)
            picture[:, used] = self.vfe.pfn_layers[0](features, pillar, count, self.places).T
        return picture.view(1, CHANNELS, self.grid[1], self.grid[0])

    @torch.inference_mode()
    def detect(self, scan: np.ndarray) -> Found:
        """``scan`` (n, 4): x, y, z in the KITTI Velodyne frame and the intensity from 0 to 1, which not every model uses.

        Give only the points that the camera sees: KITTI has labels for these alone, so the model never learned the rest.
        """
        if scan.ndim != 2 or scan.shape[1] != 4 or not np.isfinite(scan).all():
            raise ValueError(f"a scan needs finite x, y, z and intensity of every point, got the shape {scan.shape}")
        points = torch.from_numpy(np.array(scan[:, : self.measured], dtype=np.float32)).to(self.anchors.device)
        x, head = self.backbone_2d(self._from_above(points)), self.dense_head
        raw = head.conv_cls(x)[0].permute(1, 2, 0).reshape(len(self.anchors), -1)
        scores, kinds = torch.sigmoid(raw).max(1)
        keep = torch.nonzero(scores >= self.min_score)[:, 0]
        keep = keep[torch.argsort(scores[keep], descending=True, stable=True)[: self.most_before]]
        code = head.conv_box(x)[0].permute(1, 2, 0).reshape(-1, BOX)[keep]
        back = head.conv_dir_cls(x)[0].permute(1, 2, 0).reshape(-1, DIRECTIONS)[keep].argmax(1)

        anchor = self.anchors[keep]
        diagonal = torch.linalg.vector_norm(anchor[:, 3:5], dim=1, keepdim=True)
        yaw = code[:, 6:] + anchor[:, 6:] - self.turn
        yaw = yaw - torch.floor(yaw / math.pi) * math.pi + self.turn + math.pi * back[:, None]
        boxes = torch.cat([
            code[:, :2] * diagonal + anchor[:, :2], code[:, 2:3] * anchor[:, 5:6] + anchor[:, 2:3],
            torch.exp(code[:, 3:6]) * anchor[:, 3:6], yaw,
        ], 1).cpu().numpy()
        best = without_overlap(boxes, self.max_overlap)[: self.most]
        return Found(
            boxes[best], scores[keep].cpu().numpy()[best], tuple(self.names[k] for k in kinds[keep].cpu().numpy()[best])
        )


def without_overlap(boxes: np.ndarray, most: float) -> list[int]:
    """Indices of the boxes, best first, that share at most ``most`` (IoU from above) with every better one that is kept."""
    outlines = [((float(b[0]), float(b[1])), (float(b[3]), float(b[4])), math.degrees(b[6])) for b in boxes]
    areas, reach = boxes[:, 3] * boxes[:, 4], np.hypot(boxes[:, 3], boxes[:, 4]) / 2
    left, kept = np.ones(len(boxes), dtype=bool), []
    for i in range(len(boxes)):
        if not left[i]:
            continue
        kept.append(i)
        left[i] = False
        near = np.hypot(boxes[:, 0] - boxes[i, 0], boxes[:, 1] - boxes[i, 1]) < reach + reach[i]
        for j in np.flatnonzero(left & near):
            _, corners = cv2.rotatedRectangleIntersection(outlines[i], outlines[j])
            if corners is not None:
                both = cv2.contourArea(cv2.convexHull(corners))
                left[j] = both / (areas[i] + areas[j] - both) <= most
    return kept


def ego_boxes(
    model: PointPillars, points: np.ndarray, camera: Camera, classes: Mapping[str, str], road_z: float = 0.0
) -> list[Detection3D]:
    """Objects in a scan. ``points`` (n, 4) and the boxes are in the ego frame. ``classes``: name of the model -> our name.
    ``road_z``: height of the road in the ego frame."""
    scan, up = points[camera.project(points[:, :3])[2]], road_z + SENSOR_HEIGHT_M
    scan[:, 2] -= up
    found = model.detect(scan)
    return [
        Detection3D(classes[name], float(score), BoundingBox3D(
            float(x), float(y), float(z) + up, float(length), float(width), float(height),
            math.remainder(yaw, math.tau), CoordinateFrame.EGO))
        for (x, y, z, length, width, height, yaw), score, name in zip(found.boxes, found.scores, found.names, strict=True)
        if name in classes
    ]
