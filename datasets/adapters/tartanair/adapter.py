"""TartanAir / TartanGround dataset adapter for APCL.

TartanAir provides photorealistic synthetic data for visual odometry, SLAM,
depth estimation, and optical flow — primarily targeting robotics perception.

Expected directory layout (TartanAir v1):
  <root>/
    <environment>/
      <difficulty>/   # Easy or Hard
        <trajectory>/   # P000, P001, ...
          image_left/
            {frame:06d}_left.png
          image_right/
            {frame:06d}_right.png
          depth_left/
            {frame:06d}_left_depth.npy
          depth_right/
            {frame:06d}_right_depth.npy
          seg_left/
            {frame:06d}_left_seg.npy
          flow/
            {frame:06d}_{frame+1:06d}_flow.npy
          pose_left.txt    # N×7 [tx ty tz qx qy qz qw] (NED frame)

TartanGround adds LiDAR and IMU — layout may differ, check tartanair.org.

Splits are at trajectory level: (environment, difficulty, trajectory) is atomic.

Reference: https://tartanair.org/
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from ..base import DatasetAdapter
from ..schema import (
    CameraData,
    CoordinateFrame,
    LiDARData,
    SensorFrame,
)
from ..uri import to_file_uri

# TartanAir uses NED (North-East-Down) coordinate frame
# Camera intrinsics are fixed across TartanAir:
#   fx=320, fy=320, cx=320, cy=240 (640×480 images)
TARTANAIR_INTRINSIC = [
    [320.0, 0.0, 320.0],
    [0.0, 320.0, 240.0],
    [0.0, 0.0, 1.0],
]


class TartanAirAdapter(DatasetAdapter):
    """Adapter for TartanAir / TartanGround dataset."""

    @property
    def dataset_id(self) -> str:
        return "tartanair"

    @property
    def dataset_version(self) -> str:
        version_file = self.root / "VERSION"
        return version_file.read_text().strip() if version_file.exists() else "v1"

    def list_sequences(self) -> List[str]:
        """Return 'env/difficulty/trajectory' as sequence IDs."""
        sequences = []
        for env_dir in sorted(self.root.iterdir()):
            if not env_dir.is_dir() or env_dir.name.startswith("."):
                continue
            for diff_dir in sorted(env_dir.iterdir()):
                if not diff_dir.is_dir():
                    continue
                for traj_dir in sorted(diff_dir.iterdir()):
                    if traj_dir.is_dir() and (traj_dir / "image_left").exists():
                        sequences.append(f"{env_dir.name}/{diff_dir.name}/{traj_dir.name}")

        # Apply split manifest if present
        split_file = self.root / "splits" / f"{self.split}.txt"
        if split_file.exists():
            allowed = set(split_file.read_text().splitlines())
            sequences = [s for s in sequences if s in allowed]
        return sequences

    def num_frames(self, sequence_id: str) -> int:
        image_dir = self.root / sequence_id / "image_left"
        return len(list(image_dir.glob("*.png"))) if image_dir.exists() else 0

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        seq_root = self.root / sequence_id
        image_left_dir = seq_root / "image_left"
        image_right_dir = seq_root / "image_right"
        depth_left_dir = seq_root / "depth_left"
        lidar_dir = seq_root / "lidar"  # TartanGround only

        # Load poses: N×7 [tx ty tz qx qy qz qw]
        pose_file = seq_root / "pose_left.txt"
        poses: Optional[np.ndarray] = None
        if pose_file.exists():
            poses = np.loadtxt(str(pose_file))

        for frame_idx, img_path in enumerate(sorted(image_left_dir.glob("*.png"))):
            frame_id = img_path.stem  # e.g. "000042_left"
            frame_num = int(frame_id.split("_")[0])

            cam_left = CameraData(
                image_uri=to_file_uri(img_path),
                width=640, height=480,
                intrinsic_matrix=TARTANAIR_INTRINSIC,
            )
            cameras: Dict = {"left": cam_left}

            # Right stereo camera
            right_path = image_right_dir / f"{frame_num:06d}_right.png"
            if right_path.exists():
                cameras["right"] = CameraData(
                    image_uri=to_file_uri(right_path),
                    width=640, height=480,
                    intrinsic_matrix=TARTANAIR_INTRINSIC,
                )

            # LiDAR (TartanGround only)
            lidar: Optional[LiDARData] = None
            bin_path = lidar_dir / f"{frame_num:06d}.bin"
            if bin_path.exists():
                lidar = LiDARData(
                    point_cloud_uri=to_file_uri(bin_path),
                    point_cloud_format="kitti_bin",
                    coordinate_frame=CoordinateFrame.LIDAR,
                )

            # Ego pose from pose file
            ego_pose_list = None
            if poses is not None and frame_idx < len(poses):
                p = poses[frame_idx]
                tx, ty, tz = p[0], p[1], p[2]
                qx, qy, qz, qw = p[3], p[4], p[5], p[6]
                ego_pose_list = [
                    [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw), tx],
                    [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw), ty],
                    [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy), tz],
                    [0.0, 0.0, 0.0, 1.0],
                ]

            # Depth URI (available but stored as npy — reference by URI only)
            depth_uri = to_file_uri(depth_left_dir / f"{frame_num:06d}_left_depth.npy")

            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=f"{frame_num:06d}",
                timestamp=float(frame_num),
                cameras=cameras,
                lidar=lidar,
                ego_pose=ego_pose_list,
                extra={"depth_left_uri": depth_uri},
            )

    def get_calibration(self, sequence_id: str) -> Dict:
        return {
            "cam_left_intrinsic": TARTANAIR_INTRINSIC,
            "cam_right_intrinsic": TARTANAIR_INTRINSIC,
            "baseline_m": 0.25,  # 25 cm stereo baseline (TartanAir v1)
            # Calibration metadata only (native NED); NOT a CoordinateFrame/bbox frame.
            "coordinate_frame": "NED",
        }

    def class_names(self) -> List[str]:
        # TartanAir provides semantic segmentation labels (40 classes in some envs)
        # but no object detection annotations — return empty for now
        return []
