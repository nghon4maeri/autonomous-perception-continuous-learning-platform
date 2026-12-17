"""Tests for dataset adapter interface contracts.

These tests verify that adapters satisfy the base class contract using
temporary directories with minimal synthetic data. They do NOT require
real datasets to be downloaded.

Each test creates the minimum file structure required for the adapter to
function and verifies that:
  1. list_sequences() returns a non-empty list
  2. iter_frames() yields SensorFrame objects
  3. The yielded frames pass schema validation
  4. The adapter splits at sequence level (never frame level for tracking)
"""

import json
import struct
import tempfile
from pathlib import Path

import pytest

from datasets.adapters import DatasetAdapter, SensorFrame
from datasets.adapters.bdd100k.adapter import BDD100KDetectionAdapter
from datasets.adapters.carla.adapter import CARLAAdapter
from datasets.adapters.kitti.adapter import KITTIDetectionAdapter, KITTITrackingAdapter
from datasets.adapters.validation import validate_sensor_frame

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_fake_png(path: Path, width: int = 4, height: int = 4) -> None:
    """Write a minimal valid PNG file."""
    import zlib
    path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal 4×4 RGB PNG
    raw = b"\x00" + b"\x00" * (3 * width)  # filter byte + RGB pixels
    raw = raw * height
    idat = zlib.compress(raw)
    def chunk(tag, data):
        import struct
        c = struct.pack(">I", len(data)) + tag + data
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return c + struct.pack(">I", crc)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def write_fake_bin(path: Path, n_points: int = 10) -> None:
    """Write a minimal KITTI-format point cloud binary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = struct.pack(f"{n_points * 4}f", *([1.0, 2.0, 3.0, 0.5] * n_points))
    path.write_bytes(data)


# ---------------------------------------------------------------------------
# KITTI Detection
# ---------------------------------------------------------------------------

class TestKITTIDetectionAdapter:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        # Create minimal structure for frame 000000
        (self.root / "training" / "image_2").mkdir(parents=True)
        (self.root / "training" / "velodyne").mkdir(parents=True)
        (self.root / "training" / "calib").mkdir(parents=True)
        (self.root / "training" / "label_2").mkdir(parents=True)
        # Split lists (3DOP-style ImageSets) — the adapter reads splits from these files
        (self.root / "ImageSets").mkdir()
        (self.root / "ImageSets" / "train.txt").write_text("000000\n")
        (self.root / "ImageSets" / "val.txt").write_text("000001\n")
        write_fake_png(self.root / "training" / "image_2" / "000000.png")
        write_fake_bin(self.root / "training" / "velodyne" / "000000.bin")
        # Minimal calib
        (self.root / "training" / "calib" / "000000.txt").write_text(
            "P2: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 "
            "0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 "
            "0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n"
        )
        # Minimal label
        (self.root / "training" / "label_2" / "000000.txt").write_text(
            "Car 0.00 0 -1.57 614.24 181.78 727.31 284.77 1.57 1.73 4.15 1.00 1.75 5.63 -1.56\n"
        )

    def test_adapter_instantiates(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        assert adapter.dataset_id == "kitti"

    def test_list_sequences_returns_strings(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        seqs = adapter.list_sequences()
        assert isinstance(seqs, list)
        assert all(isinstance(s, str) for s in seqs)

    def test_iter_frames_yields_sensor_frames(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        # Only test frame 000000 which we created
        frames = list(adapter.iter_frames("000000"))
        assert len(frames) == 1
        frame = frames[0]
        assert isinstance(frame, SensorFrame)

    def test_frame_has_camera_and_lidar(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        frame = next(adapter.iter_frames("000000"))
        assert "cam2" in frame.cameras
        assert frame.lidar is not None

    def test_frame_has_annotations(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        frame = next(adapter.iter_frames("000000"))
        assert len(frame.annotations) == 1
        assert frame.annotations[0].class_name == "Car"
        assert frame.annotations[0].bbox_2d is not None
        assert frame.annotations[0].bbox_3d is not None

    def test_frame_passes_validation(self):
        adapter = KITTIDetectionAdapter(self.root, split="train", profile="local-dev")
        frame = next(adapter.iter_frames("000000"))
        issues = validate_sensor_frame(frame)
        assert issues == [], f"Validation issues: {issues}"

    def test_missing_root_raises(self):
        with pytest.raises(FileNotFoundError):
            KITTIDetectionAdapter(Path("/nonexistent/path"))


# ---------------------------------------------------------------------------
# KITTI Tracking
# ---------------------------------------------------------------------------

class TestKITTITrackingAdapter:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        seq = "0017"  # first val sequence
        (self.root / "training" / "image_02" / seq).mkdir(parents=True)
        (self.root / "training" / "velodyne" / seq).mkdir(parents=True)
        (self.root / "training" / "calib").mkdir(parents=True)
        (self.root / "training" / "label_02").mkdir(parents=True)
        write_fake_png(self.root / "training" / "image_02" / seq / "000000.png")
        write_fake_bin(self.root / "training" / "velodyne" / seq / "000000.bin")
        (self.root / "training" / "calib" / f"{seq}.txt").write_text(
            "P2: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 "
            "0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 "
            "0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n"
        )
        (self.root / "training" / "label_02" / f"{seq}.txt").write_text(
            "0 1 Car 0.00 0 -1.57 614.24 181.78 727.31 284.77 1.57 1.73 4.15 1.00 1.75 5.63 -1.56\n"
        )

    def test_val_sequences_in_range(self):
        adapter = KITTITrackingAdapter(self.root, split="val", profile="local-dev")
        seqs = adapter.list_sequences()
        assert all(17 <= int(s) <= 20 for s in seqs)

    def test_tracking_annotations_have_tracking_id(self):
        adapter = KITTITrackingAdapter(self.root, split="val", profile="local-dev")
        frame = next(adapter.iter_frames("0017"))
        assert frame.annotations[0].tracking_id == "1"


# ---------------------------------------------------------------------------
# BDD100K Detection
# ---------------------------------------------------------------------------

class TestBDD100KDetectionAdapter:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        (self.root / "images" / "100k" / "train").mkdir(parents=True)
        write_fake_png(self.root / "images" / "100k" / "train" / "abc123.jpg")
        label_dir = self.root / "labels" / "det_20"
        label_dir.mkdir(parents=True)
        (label_dir / "det_train.json").write_text(json.dumps([
            {
                "name": "abc123.jpg",
                "labels": [
                    {"category": "car", "id": 42,
                     "box2d": {"x1": 10, "y1": 20, "x2": 110, "y2": 120}}
                ]
            }
        ]))

    def test_list_sequences_finds_images(self):
        adapter = BDD100KDetectionAdapter(self.root, split="train")
        seqs = adapter.list_sequences()
        assert "abc123" in seqs

    def test_frame_has_annotation(self):
        adapter = BDD100KDetectionAdapter(self.root, split="train")
        frame = next(adapter.iter_frames("abc123"))
        assert len(frame.annotations) == 1
        assert frame.annotations[0].class_name == "car"
        assert frame.annotations[0].bbox_2d is not None


# ---------------------------------------------------------------------------
# CARLA
# ---------------------------------------------------------------------------

class TestCARLAAdapter:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        seq = "night_rain/run_001"
        seq_root = self.root / seq
        (seq_root / "rgb").mkdir(parents=True)
        (seq_root / "labels").mkdir(parents=True)
        write_fake_png(seq_root / "rgb" / "00000000.png")
        (seq_root / "metadata.json").write_text(json.dumps({
            "scenario": "night_rain",
            "weather": "ClearNight",
            "camera": {"width": 1920, "height": 1080},
        }))
        (seq_root / "labels" / "00000000.json").write_text(json.dumps({
            "actors": [
                {"type": "Vehicle", "id": 5,
                 "location": {"x": 10.0, "y": 0.0, "z": 0.5},
                 "extent": {"x": 2.0, "y": 1.0, "z": 0.75},
                 "rotation": {"yaw": 0.0}}
            ]
        }))

    def test_list_sequences(self):
        adapter = CARLAAdapter(self.root, split="train")
        seqs = adapter.list_sequences()
        assert "night_rain/run_001" in seqs

    def test_frame_has_vehicle_annotation(self):
        adapter = CARLAAdapter(self.root, split="train")
        frame = next(adapter.iter_frames("night_rain/run_001"))
        assert len(frame.annotations) == 1
        assert frame.annotations[0].class_name == "Vehicle"
        assert frame.annotations[0].bbox_3d is not None

    def test_frame_metadata(self):
        adapter = CARLAAdapter(self.root, split="train")
        frame = next(adapter.iter_frames("night_rain/run_001"))
        assert frame.extra.get("weather") == "ClearNight"


# ---------------------------------------------------------------------------
# Base class contract
# ---------------------------------------------------------------------------

class TestAdapterContract:
    """Verify that adapters satisfy DatasetAdapter abstract interface."""

    def test_kitti_is_subclass(self):
        assert issubclass(KITTIDetectionAdapter, DatasetAdapter)

    def test_kitti_tracking_is_subclass(self):
        assert issubclass(KITTITrackingAdapter, DatasetAdapter)

    def test_bdd100k_is_subclass(self):
        assert issubclass(BDD100KDetectionAdapter, DatasetAdapter)

    def test_carla_is_subclass(self):
        assert issubclass(CARLAAdapter, DatasetAdapter)

    def test_split_hash_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training" / "image_2").mkdir(parents=True)
            write_fake_png(root / "training" / "image_2" / "000000.png")
            # Calib and label dirs needed to avoid errors
            (root / "training" / "calib").mkdir(parents=True)
            (root / "training" / "label_2").mkdir(parents=True)
            (root / "training" / "velodyne").mkdir(parents=True)
            (root / "ImageSets").mkdir()
            (root / "ImageSets" / "train.txt").write_text("000000\n")
            (root / "ImageSets" / "val.txt").write_text("000001\n")

            a1 = KITTIDetectionAdapter(root, split="val")
            a2 = KITTIDetectionAdapter(root, split="val")
            assert a1.compute_split_hash() == a2.compute_split_hash()
