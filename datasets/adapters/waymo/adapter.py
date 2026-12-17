"""Waymo Open Dataset v2 adapter for APCL.

Requires:
  pip install waymo-open-dataset-tf-2-11-0  (or appropriate version)
  Google Cloud SDK (gsutil) for download

The Waymo dataset uses TFRecord format and requires the official
waymo-open-dataset package for reading. This adapter provides a lazy
wrapper around the official reader.

Splits are enforced at segment level — each segment file is atomic.
Test set labels are withheld; only official evaluation server accepts submissions.

Reference: https://waymo.com/open/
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
    IMUData,
    LiDARData,
    SensorFrame,
)
from ..uri import to_file_uri

WAYMO_CLASSES = ["unknown", "vehicle", "pedestrian", "sign", "cyclist"]


class WaymoAdapter(DatasetAdapter):
    """Adapter for Waymo Open Dataset v2 (Perception).

    Reading TFRecords requires waymo-open-dataset package.
    Install only when working with Waymo data:
        pip install waymo-open-dataset-tf-2-11-0
    """

    @property
    def dataset_id(self) -> str:
        return "waymo"

    @property
    def dataset_version(self) -> str:
        return "v2.0"

    def list_sequences(self) -> List[str]:
        """Return TFRecord filenames as sequence IDs."""
        split_dir = self.root / self.split
        if not split_dir.exists():
            return []
        return sorted([p.stem for p in split_dir.glob("*.tfrecord")])

    def num_frames(self, sequence_id: str) -> int:
        """Approximate — Waymo segments typically contain ~200 frames at 10Hz."""
        return 200

    def iter_frames(self, sequence_id: str) -> Iterator[SensorFrame]:
        """Iterate over frames using the official Waymo reader."""
        try:
            import tensorflow as tf
            from waymo_open_dataset import dataset_pb2 as open_dataset
        except ImportError as exc:
            raise ImportError(
                "Waymo adapter requires: pip install waymo-open-dataset-tf-2-11-0\n"
                "Also requires TensorFlow: pip install tensorflow"
            ) from exc

        tfrecord_path = str(self.root / self.split / f"{sequence_id}.tfrecord")
        tfrecord_uri = to_file_uri(tfrecord_path)
        dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="")

        frame_idx = 0
        for data in dataset:
            frame = open_dataset.Frame()
            frame.ParseFromString(bytearray(data.numpy()))

            cameras: Dict = {}
            for img in frame.images:
                name = open_dataset.CameraName.Name.Name(img.name).lower()
                cameras[name] = CameraData(
                    image_uri=f"{tfrecord_uri}#frame={frame_idx}&sensor={name}",
                    width=1920, height=1280,
                )

            lidar = LiDARData(
                point_cloud_uri=f"{tfrecord_uri}#frame={frame_idx}&sensor=lidar_top",
                point_cloud_format="waymo_range_image",
                # Waymo vehicle frame (X fwd, Y left, Z up) == canonical ego frame.
                coordinate_frame=CoordinateFrame.EGO,
            )

            annotations: List[Annotation] = []
            if self.split != "test":
                for label in frame.laser_labels:
                    class_id = label.type
                    class_name = WAYMO_CLASSES[class_id] if class_id < len(WAYMO_CLASSES) else "unknown"
                    box = label.box
                    bbox_3d = BoundingBox3D(
                        center_x=box.center_x, center_y=box.center_y, center_z=box.center_z,
                        length=box.length, width=box.width, height=box.height,
                        yaw=box.heading,
                        coordinate_frame=CoordinateFrame.EGO,
                    )
                    annotations.append(Annotation(
                        class_id=class_id, class_name=class_name,
                        bbox_3d=bbox_3d,
                        tracking_id=label.id,
                    ))

            yield SensorFrame(
                dataset_id=self.dataset_id,
                sequence_id=sequence_id,
                frame_id=str(frame_idx),
                timestamp=frame.timestamp_micros / 1e6,
                cameras=cameras,
                lidar=lidar,
                annotations=annotations,
            )
            frame_idx += 1

    def get_calibration(self, sequence_id: str) -> Dict:
        # Calibration is embedded per-frame in Waymo TFRecords
        return {"note": "Calibration is embedded in each TFRecord frame; use iter_frames()."}

    def class_names(self) -> List[str]:
        return WAYMO_CLASSES
