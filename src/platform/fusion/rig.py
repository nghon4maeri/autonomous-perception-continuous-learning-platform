"""The vehicle as a file: camera, outline and class names (configs/fusion/*.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.common.types import CoordinateFrame
from src.fusion.calibration.camera import Camera
from src.fusion.confirm import CameraCheck
from src.fusion.live import LiveConfig
from src.fusion.risk.assessment import RiskConfig

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraFile(_Strict):
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    intrinsic: list[list[float]]
    to_ego: list[list[float]]  # 4x4, camera frame (X right, Y down, Z forward) to ego frame


class LidarFile(_Strict):
    position: tuple[float, float, float]  # in the ego frame


class OutlineFile(_Strict):
    front_m: Positive
    rear_m: Positive
    width_m: Positive


class Rig(_Strict):
    coordinate_frame: Literal["odom", "map"]
    camera: CameraFile
    lidar: LidarFile
    outline: OutlineFile
    classes: Annotated[dict[str, str], Field(min_length=1)]
    delay_s: Positive
    road_z: Annotated[float, Field(allow_inf_nan=False)] = 0.0  # height of the road in the ego frame
    camera_check: bool = False  # persons need both sensors; the 3D detector then sends its weak objects too

    @classmethod
    def load(cls, path: Path) -> Rig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    @property
    def frame(self) -> CoordinateFrame:
        return CoordinateFrame(self.coordinate_frame)

    def to_camera(self) -> Camera:
        c = self.camera
        return Camera(np.array(c.intrinsic), np.array(c.to_ego), c.width, c.height)

    def live_config(self) -> LiveConfig:
        o = self.outline
        return LiveConfig(
            delay_s=self.delay_s, check=CameraCheck() if self.camera_check else None,
            risk=RiskConfig(ego_front_m=o.front_m, ego_rear_m=o.rear_m, ego_width_m=o.width_m),
        )
