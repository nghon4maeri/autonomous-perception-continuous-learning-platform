"""nuScenes dataset adapter for APCL.

Requires the official nuscenes-devkit:
    pip install nuscenes-devkit

Expected directory layout:
  <root>/
    maps/
    samples/
      CAM_FRONT/
      CAM_FRONT_LEFT/
      CAM_FRONT_RIGHT/
      CAM_BACK/
      CAM_BACK_LEFT/
      CAM_BACK_RIGHT/
      LIDAR_TOP/
      RADAR_FRONT/   (and 4 others)
    sweeps/
    v1.0-trainval/   (or v1.0-mini / v1.0-test)
      scene.json
      sample.json
      sample_data.json
      calibrated_sensor.json
      ego_pose.json
      ...

The adapter uses official scene-level splits defined by nuScenes:
  - train: 700 scenes
  - val:   150 scenes
  - test:  150 scenes (labels withheld — no annotations yielded)

Do NOT randomly split at sample/frame level.

Reference: https://www.nuscenes.org/
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional

from ..base import DatasetAdapter
from ..schema import (
    Annotation,
    BoundingBox3D,
    CameraData,
    CoordinateFrame,
    GPSData,
    IMUData,
    LiDARData,
    RadarData,
    SensorFrame,
)
from ..uri import to_file_uri

# nuScenes detection class names (23 categories, condensed to 10 for detection)
NUSCENES_DETECTION_CLASSES = [
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
]


class NuScenesAdapter(DatasetAdapter):
    """Adapter wrapping the official nuscenes-devkit NuScenes class.

    The nuscenes-devkit must be installed and the dataset downloaded.
    This adapter provides lazy frame iteration without loading all data at once.
    """

    def __init__(self, root: Path, split: str = "train", profile: str = "local-dev",
                 version: str = "v1.0-trainval"):
        self._version = version
        self._nusc = None  # lazy init — avoids import error when dataset not present
        super().__init__(root, split, profile)

    @property
    def dataset_id(self) -> str:
        return "nuscenes"

    @property
    def dataset_version(self) -> str:
        return self._version

    def _get_nusc(self):
        """Lazy-load the nuscenes-devkit NuScenes instance."""
        if self._nusc is None:
            try:
                from nuscenes.nuscenes import NuScenes
            except ImportError as exc:
                raise ImportError(
                    "nuscenes-devkit is required: pip install nuscenes-devkit"
                ) from exc
            self._nusc = NuScenes(version=self._version, dataroot=str(self.root), verbose=False)
        return self._nusc

    def _get_scene_splits(self) -> Dict[str, List[str]]:
        """Return official nuScenes scene-name splits."""
        try:
            from nuscenes.utils.splits import create_splits_scenes
            splits = create_splits_scenes()
            return splits
        except ImportError:
            return {"train": [], "val": [], "test": []}

    def list_sequences(self) -> List[str]:
        """Return scene tokens for the current split (official nuScenes splits)."""
        nusc = self._get_nusc()
        scene_splits = self._get_scene_splits()
        split_key = "train" if self.split == "train" else self.split
        allowed_names = set(scene_splits.get(split_key, []))
        return [
            scene["token"]
            for scene in nusc.scene
            if scene["name"] in allowed_names
        ]

    def num_frames(self, sequence_id: str) -> int:
        nusc = self._get_nusc()
        scene = nusc.get("scene", sequence_id)
        return scene["nbr_samples"]

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        nusc = self._get_nusc()
        scene = nusc.get("scene", sequence_id)
        sample_token = scene["first_sample_token"]

        while sample_token:
            sample = nusc.get("sample", sample_token)
            yield self._build_sensor_frame(sample)
            sample_token = sample["next"]

    def get_calibration(self, sequence_id: str) -> Dict:
        # Calibration is per-sample in nuScenes; return metadata for the first sample
        nusc = self._get_nusc()
        scene = nusc.get("scene", sequence_id)
        sample = nusc.get("sample", scene["first_sample_token"])
        calib: Dict = {}
        for sensor_name, sd_token in sample["data"].items():
            sd = nusc.get("sample_data", sd_token)
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            calib[sensor_name] = {
                "translation": cs["translation"],
                "rotation": cs["rotation"],
                "camera_intrinsic": cs.get("camera_intrinsic", []),
            }
        return calib

    def class_names(self) -> List[str]:
        return NUSCENES_DETECTION_CLASSES

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _build_sensor_frame(self, sample: dict) -> SensorFrame:
        nusc = self._get_nusc()

        cameras: Dict = {}
        radar_sensors: Dict = {}
        lidar: Optional[LiDARData] = None

        for sensor_name, sd_token in sample["data"].items():
            sd = nusc.get("sample_data", sd_token)
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            filepath = self.root / sd["filename"]

            if sensor_name.startswith("CAM_"):
                intrinsic = cs.get("camera_intrinsic", [])
                cameras[sensor_name] = CameraData(
                    image_uri=to_file_uri(filepath),
                    width=sd.get("width", 1600),
                    height=sd.get("height", 900),
                    intrinsic_matrix=intrinsic if intrinsic else None,
                    extrinsic_matrix=self._cs_to_extrinsic(cs),
                )
            elif sensor_name == "LIDAR_TOP":
                lidar = LiDARData(
                    point_cloud_uri=to_file_uri(filepath),
                    point_cloud_format="nuscenes_pcd",
                    coordinate_frame=CoordinateFrame.LIDAR,
                    extrinsic_matrix=self._cs_to_extrinsic(cs),
                )
            elif sensor_name.startswith("RADAR_"):
                radar_sensors[sensor_name] = RadarData(
                    radar_uri=to_file_uri(filepath),
                    coordinate_frame=CoordinateFrame.RADAR,
                    extrinsic_matrix=self._cs_to_extrinsic(cs),
                )

        annotations: List[Annotation] = []
        if self.split != "test":
            annotations = self._get_annotations(sample)

        # Ego pose
        ep = nusc.get("ego_pose", nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"])

        return SensorFrame(
            dataset_id=self.dataset_id,
            sequence_id=sample["scene_token"],
            frame_id=sample["token"],
            timestamp=sample["timestamp"] / 1e6,  # microseconds → seconds
            cameras=cameras,
            lidar=lidar,
            radar=radar_sensors,
            annotations=annotations,
            ego_pose=self._quaternion_translation_to_matrix(
                ep["translation"], ep["rotation"]
            ),
            extra={"sample_token": sample["token"]},
        )

    def _get_annotations(self, sample: dict) -> List[Annotation]:
        nusc = self._get_nusc()
        annotations = []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            cat_name = ann["category_name"].split(".")[0]  # e.g. "vehicle.car" → "vehicle"
            # Map to detection class
            det_class = self._map_category(ann["category_name"])
            if det_class is None:
                continue
            class_id = NUSCENES_DETECTION_CLASSES.index(det_class) if det_class in NUSCENES_DETECTION_CLASSES else -1
            bbox_3d = BoundingBox3D(
                center_x=ann["translation"][0],
                center_y=ann["translation"][1],
                center_z=ann["translation"][2],
                width=ann["size"][0],
                length=ann["size"][1],
                height=ann["size"][2],
                yaw=self._quaternion_to_yaw(ann["rotation"]),
                coordinate_frame=CoordinateFrame.EGO,
                velocity_x=ann.get("velocity", [None, None])[0] if ann.get("velocity") else None,
                velocity_y=ann.get("velocity", [None, None])[1] if ann.get("velocity") else None,
            )
            annotations.append(Annotation(
                class_id=class_id,
                class_name=det_class,
                bbox_3d=bbox_3d,
                tracking_id=ann["instance_token"],
            ))
        return annotations

    @staticmethod
    def _map_category(category_name: str) -> Optional[str]:
        mapping = {
            "vehicle.car": "car",
            "vehicle.truck": "truck",
            "vehicle.bus.bendy": "bus",
            "vehicle.bus.rigid": "bus",
            "vehicle.trailer": "trailer",
            "vehicle.construction": "construction_vehicle",
            "human.pedestrian.adult": "pedestrian",
            "human.pedestrian.child": "pedestrian",
            "human.pedestrian.wheelchair": "pedestrian",
            "human.pedestrian.stroller": "pedestrian",
            "vehicle.motorcycle": "motorcycle",
            "vehicle.bicycle": "bicycle",
            "movable_object.trafficcone": "traffic_cone",
            "movable_object.barrier": "barrier",
        }
        return mapping.get(category_name)

    @staticmethod
    def _cs_to_extrinsic(cs: dict) -> Optional[List]:
        """Convert calibrated_sensor translation+rotation to 4×4 matrix (list form)."""
        import math
        t = cs.get("translation", [0, 0, 0])
        q = cs.get("rotation", [1, 0, 0, 0])  # [w, x, y, z]
        w, x, y, z = q
        return [
            [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w), t[0]],
            [2*(x*y + z*w),     1 - 2*(x*x + z*z),     2*(y*z - x*w), t[1]],
            [2*(x*z - y*w),         2*(y*z + x*w), 1 - 2*(x*x + y*y), t[2]],
            [0,                             0,                       0,    1],
        ]

    @staticmethod
    def _quaternion_translation_to_matrix(translation: list, rotation: list) -> List:
        w, x, y, z = rotation
        t = translation
        return [
            [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w), t[0]],
            [2*(x*y + z*w),     1 - 2*(x*x + z*z),     2*(y*z - x*w), t[1]],
            [2*(x*z - y*w),         2*(y*z + x*w), 1 - 2*(x*x + y*y), t[2]],
            [0,                             0,                       0,    1],
        ]

    @staticmethod
    def _quaternion_to_yaw(q: list) -> float:
        import math
        w, x, y, z = q
        return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
