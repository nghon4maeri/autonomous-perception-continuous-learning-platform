"""Phase 0.3 — URI policy (the design notes D2 default).

- SensorFrame.cameras[*].image_uri (and lidar point_cloud_uri) → file:// (local datasets)
- Kafka messages / Bronze metadata → separate object_uri field with s3://
"""

from __future__ import annotations

from pathlib import Path

import pytest

from datasets.adapters.schema import CameraData, LiDARData, SensorFrame
from datasets.adapters.uri import is_s3_uri, to_file_uri, uri_to_local_path
from datasets.adapters.validation import validate_sensor_frame


class TestUriHelpers:
    def test_to_file_uri_absolute(self, tmp_path: Path):
        p = tmp_path / "img 01.png"
        uri = to_file_uri(p)
        assert uri.startswith("file:///")
        assert uri_to_local_path(uri) == p.resolve()

    def test_to_file_uri_idempotent(self, tmp_path: Path):
        uri = to_file_uri(tmp_path / "a.png")
        assert to_file_uri(uri) == uri

    def test_local_path_rejects_s3(self):
        with pytest.raises(ValueError):
            uri_to_local_path("s3://apcl-raw/kitti/a.png")

    def test_local_path_rejects_bare_path(self):
        with pytest.raises(ValueError):
            uri_to_local_path("/tmp/a.png")

    def test_fragment_is_dropped_for_path(self):
        assert uri_to_local_path("file:///data/seg.tfrecord#frame=3") == Path("/data/seg.tfrecord")

    def test_is_s3_uri(self):
        assert is_s3_uri("s3://apcl-raw/x")
        assert not is_s3_uri("file:///x")


def _frame(image_uri: str, pc_uri: str | None = None) -> SensorFrame:
    lidar = LiDARData(point_cloud_uri=pc_uri, point_cloud_format="kitti_bin") if pc_uri else None
    return SensorFrame(
        dataset_id="kitti", sequence_id="0001", frame_id="000000", timestamp=0.0,
        cameras={"cam2": CameraData(image_uri=image_uri, width=10, height=10)}, lidar=lidar,
    )


class TestValidatorUriPolicy:
    def test_file_uri_passes(self):
        assert validate_sensor_frame(_frame("file:///data/a.png", "file:///data/a.bin")) == []

    @pytest.mark.parametrize("uri", ["/data/a.png", "s3://apcl-raw/a.png", "waymo://seg/0/front"])
    def test_non_file_image_uri_flagged(self, uri):
        issues = validate_sensor_frame(_frame(uri))
        assert any("image_uri" in i and "file://" in i for i in issues), issues

    def test_non_file_point_cloud_uri_flagged(self):
        issues = validate_sensor_frame(_frame("file:///a.png", "/data/a.bin"))
        assert any("point_cloud_uri" in i for i in issues), issues


class TestAdaptersEmitFileUris:
    def test_carla_adapter_emits_file_uri(self, tmp_path: Path):
        from datasets.adapters.carla.adapter import CARLAAdapter

        seq = tmp_path / "town01" / "run_001" / "rgb"
        seq.mkdir(parents=True)
        (seq / "00000000.png").write_bytes(b"")
        frame = next(CARLAAdapter(tmp_path, split="train").iter_frames("town01/run_001"))
        assert frame.cameras["rgb"].image_uri.startswith("file:///")


class TestToFileUriRejectsOtherSchemes:
    @pytest.mark.parametrize("uri", ["s3://apcl-raw/x.png", "waymo://seg/0/front", "http://h/x"])
    def test_other_scheme_raises(self, uri):
        with pytest.raises(ValueError):
            to_file_uri(uri)
