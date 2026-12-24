"""Tests for KITTIYOLOAdapter — no actual KITTI dataset required."""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from datasets.adapters.schema import Annotation, BoundingBox2D, CameraData, SensorFrame
from src.perception.detection.data_adapter import (
    KITTI_TO_YOLO,
    YOLO_CLASSES,
    KITTIYOLOAdapter,
    _annotation_to_yolo_line,
)
from tests.datasets.test_adapters import write_fake_png

# ---------------------------------------------------------------------------
# Unit tests for _annotation_to_yolo_line
# ---------------------------------------------------------------------------

class TestAnnotationToYOLOLine:
    def _ann(self, class_name: str, x_min=100.0, y_min=50.0, x_max=300.0, y_max=200.0) -> Annotation:
        return Annotation(
            class_id=0,
            class_name=class_name,
            bbox_2d=BoundingBox2D(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
        )

    def test_car_produces_class_0(self):
        line = _annotation_to_yolo_line(self._ann("Car"), img_w=1242, img_h=375)
        assert line is not None
        parts = line.split()
        assert parts[0] == "0"

    def test_van_maps_to_car(self):
        line = _annotation_to_yolo_line(self._ann("Van"), img_w=1242, img_h=375)
        assert line is not None
        assert line.split()[0] == "0"

    def test_pedestrian_maps_to_1(self):
        line = _annotation_to_yolo_line(self._ann("Pedestrian"), img_w=1242, img_h=375)
        assert line is not None
        assert line.split()[0] == "1"

    def test_person_sitting_maps_to_pedestrian(self):
        line = _annotation_to_yolo_line(self._ann("Person_sitting"), img_w=1242, img_h=375)
        assert line is not None
        assert line.split()[0] == "1"

    def test_cyclist_maps_to_2(self):
        line = _annotation_to_yolo_line(self._ann("Cyclist"), img_w=1242, img_h=375)
        assert line is not None
        assert line.split()[0] == "2"

    def test_dontcare_returns_none(self):
        assert _annotation_to_yolo_line(self._ann("DontCare"), img_w=1242, img_h=375) is None

    def test_sitting_person_of_the_tracking_benchmark_is_a_pedestrian(self):
        assert _annotation_to_yolo_line(self._ann("Person"), img_w=1242, img_h=375).startswith("1 ")

    def test_unknown_class_is_an_error_not_a_dropped_object(self):
        with pytest.raises(ValueError, match="Bus"):
            _annotation_to_yolo_line(self._ann("Bus"), img_w=1242, img_h=375)

    def test_misc_returns_none(self):
        assert _annotation_to_yolo_line(self._ann("Misc"), img_w=1242, img_h=375) is None

    def test_tram_returns_none(self):
        assert _annotation_to_yolo_line(self._ann("Tram"), img_w=1242, img_h=375) is None

    def test_truck_returns_none(self):
        assert _annotation_to_yolo_line(self._ann("Truck"), img_w=1242, img_h=375) is None

    def test_coords_are_normalized(self):
        # bbox fills exactly half the image width and 1/3 height
        line = _annotation_to_yolo_line(
            self._ann("Car", x_min=0, y_min=0, x_max=621, y_max=125),
            img_w=1242, img_h=375,
        )
        assert line is not None
        parts = line.split()
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        assert abs(cx - 0.25) < 1e-4   # center_x ≈ 621/2 / 1242
        assert abs(w - 0.5) < 1e-4     # width ≈ 621 / 1242
        assert 0.0 < cy < 1.0
        assert 0.0 < h < 1.0

    def test_coords_all_in_0_1(self):
        line = _annotation_to_yolo_line(
            self._ann("Car", x_min=10, y_min=20, x_max=400, y_max=300),
            img_w=1242, img_h=375,
        )
        assert line is not None
        for val in map(float, line.split()[1:]):
            assert 0.0 <= val <= 1.0

    def test_degenerate_bbox_returns_none(self):
        ann = Annotation(
            class_id=0, class_name="Car",
            bbox_2d=BoundingBox2D(x_min=100.0, y_min=100.0, x_max=100.0, y_max=100.0),
        )
        assert _annotation_to_yolo_line(ann, img_w=1242, img_h=375) is None

    def test_missing_bbox_returns_none(self):
        ann = Annotation(class_id=0, class_name="Car", bbox_2d=None)
        assert _annotation_to_yolo_line(ann, img_w=1242, img_h=375) is None

    def test_line_has_5_fields(self):
        line = _annotation_to_yolo_line(self._ann("Car"), img_w=1242, img_h=375)
        assert line is not None
        assert len(line.split()) == 5


# ---------------------------------------------------------------------------
# Integration tests for KITTIYOLOAdapter (mocked KITTI root)
# ---------------------------------------------------------------------------

def _make_fake_kitti_root(tmp_path: Path) -> Path:
    """Create a minimal KITTI-like directory structure."""
    kitti_root = tmp_path / "kitti"
    for split_dir in ("training", "testing"):
        (kitti_root / split_dir / "image_2").mkdir(parents=True)
        (kitti_root / split_dir / "label_2").mkdir(parents=True)
        (kitti_root / split_dir / "calib").mkdir(parents=True)
    return kitti_root


def _make_fake_frame(frame_id: str, root: Path) -> None:
    """Write a minimal KITTI label file."""
    label_file = root / "training" / "label_2" / f"{frame_id}.txt"
    label_file.write_text(
        "Car 0.00 0 -1.57 614.24 181.78 727.31 284.77 1.57 1.73 4.15 1.00 1.75 8.60 -1.56\n"
        "DontCare -1 -1 -10 503.89 169.71 590.61 190.13 -1 -1 -1 -1000 -1000 -1000 -10\n"
        "Pedestrian 0.00 0 -0.20 712.40 143.00 810.73 307.92 1.89 0.48 1.20 7.68 1.75 4.00 -0.21\n"
    )


class TestKITTIYOLOAdapterBuild:
    def test_dataset_yaml_is_created(self, tmp_path):
        kitti_root = _make_fake_kitti_root(tmp_path)
        output_dir = tmp_path / "yolo_dataset"

        # Patch KITTIDetectionAdapter to avoid needing real data
        with patch("src.perception.detection.data_adapter.KITTIDetectionAdapter") as MockAdapter:
            inst = MockAdapter.return_value
            inst.list_sequences_capped.return_value = ["000000"]
            inst.iter_frames.return_value = iter([
                SensorFrame(
                    dataset_id="kitti", sequence_id="detection", frame_id="000000",
                    timestamp=0.0,
                    cameras={"cam2": CameraData(image_uri=(tmp_path / "000000.png").as_uri(), width=1242, height=375)},
                    annotations=[
                        Annotation(class_id=0, class_name="Car",
                                   bbox_2d=BoundingBox2D(100, 50, 300, 200)),
                        Annotation(class_id=-1, class_name="DontCare",
                                   bbox_2d=BoundingBox2D(0, 0, 10, 10)),
                    ],
                )
            ])

            adapter = KITTIYOLOAdapter(kitti_root, output_dir, profile="local-dev")
            yaml_path = adapter.build()

        assert yaml_path.exists()
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        assert cfg["nc"] == 3
        assert cfg["names"] == ["Car", "Pedestrian", "Cyclist"]

    def test_dontcare_filtered_from_label_file(self, tmp_path):
        kitti_root = _make_fake_kitti_root(tmp_path)
        output_dir = tmp_path / "yolo_out"

        with patch("src.perception.detection.data_adapter.KITTIDetectionAdapter") as MockAdapter:
            inst = MockAdapter.return_value
            inst.list_sequences_capped.return_value = ["000000"]
            inst.iter_frames.return_value = iter([
                SensorFrame(
                    dataset_id="kitti", sequence_id="detection", frame_id="000000",
                    timestamp=0.0,
                    cameras={"cam2": CameraData(image_uri="file:///tmp/fake.png", width=1242, height=375)},
                    annotations=[
                        Annotation(class_id=-1, class_name="DontCare",
                                   bbox_2d=BoundingBox2D(0, 0, 10, 10)),
                        Annotation(class_id=0, class_name="Car",
                                   bbox_2d=BoundingBox2D(100, 50, 300, 200)),
                    ],
                )
            ])

            adapter = KITTIYOLOAdapter(kitti_root, output_dir, profile="local-dev")
            adapter.build()

        label_file = output_dir / "labels" / "train" / "000000.txt"
        assert label_file.exists()
        lines = [ln for ln in label_file.read_text().splitlines() if ln.strip()]
        # Only Car should be written, DontCare filtered
        assert len(lines) == 1
        assert lines[0].startswith("0 ")


    @pytest.mark.parametrize("size", [(1242, 375), (1224, 370), (1238, 374), (1241, 376)])
    def test_labels_match_the_kitti_boxes_for_every_image_size(self, tmp_path, size):
        root = _make_fake_kitti_root(tmp_path)
        _make_fake_frame("000000", root)
        write_fake_png(root / "training" / "image_2" / "000000.png", *size)
        (root / "ImageSets").mkdir()
        (root / "ImageSets" / "train.txt").write_text("000000\n")
        (root / "ImageSets" / "val.txt").write_text("000001\n")
        KITTIYOLOAdapter(root, tmp_path / "out", profile="local-dev").build()
        car, _ = (tmp_path / "out/labels/train/000000.txt").read_text().splitlines()
        cx, cy, w, h = map(float, car.split()[1:])
        box = [(cx - w / 2) * size[0], (cy - h / 2) * size[1], (cx + w / 2) * size[0], (cy + h / 2) * size[1]]
        assert box == pytest.approx([614.24, 181.78, 727.31, 284.77], abs=0.01)

    def test_frame_without_image_gets_no_label(self, tmp_path):
        with patch("src.perception.detection.data_adapter.KITTIDetectionAdapter") as MockAdapter:
            inst = MockAdapter.return_value
            inst.list_sequences_capped.return_value = ["000000"]
            inst.iter_frames.side_effect = lambda _: iter(
                [SensorFrame(dataset_id="kitti", sequence_id="detection", frame_id="000000", timestamp=0.0)]
            )
            KITTIYOLOAdapter(tmp_path, tmp_path / "out", profile="local-dev").build()
        assert not list((tmp_path / "out" / "labels").rglob("*.txt"))


# ---------------------------------------------------------------------------
# Class mapping constants
# ---------------------------------------------------------------------------

class TestClassMapping:
    def test_yolo_classes_length(self):
        assert len(YOLO_CLASSES) == 3

    def test_yolo_classes_order(self):
        assert YOLO_CLASSES[0] == "Car"
        assert YOLO_CLASSES[1] == "Pedestrian"
        assert YOLO_CLASSES[2] == "Cyclist"

    def test_all_kitti_classes_have_mapping(self):
        expected = {"Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc", "DontCare"}
        expected |= {"Person"}  # tracking benchmark
        assert expected == set(KITTI_TO_YOLO.keys())
