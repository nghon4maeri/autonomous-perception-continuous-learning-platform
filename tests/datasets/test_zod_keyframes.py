"""The labels of the Zenseact Open Dataset in the classes of KITTI."""

import io
import json
import tarfile

import pytest

from datasets.adapters.zod import keyframes as zod


def _object(kind, detail=None, x=0, y=0, width=300, height=600, unclear=False, **more):
    points = [[x + width / 2, y], [x + width, y + height / 2], [x + width / 2, y + height], [x, y + height / 2]]
    return {"geometry": {"type": "MultiPoint", "coordinates": points}, "properties": {"class": kind, "type": detail, "unclear": unclear, **more}}


def test_classes_follow_kitti():
    objects = [_object("Vehicle", "Car"), _object("Vehicle", "Van"), _object("Vehicle", "Truck"), _object("Pedestrian", "Pedestrian"),
               _object("VulnerableVehicle", "Bicycle", with_rider="True"), _object("VulnerableVehicle", "Bicycle", with_rider="False"),
               _object("VulnerableVehicle", "Motorcycle", with_rider="True"), _object("TrafficSign"), _object("Animal")]
    assert [c for c, _ in zod.read_picture(objects).keyframe.boxes] == ["Car", "Car", "Pedestrian", "Cyclist"]


def test_boxes_are_scaled_and_end_at_the_edge():
    (_, box), = zod.read_picture([_object("Pedestrian", x=1924, y=1084, width=4000, height=542)]).keyframe.boxes
    assert box == pytest.approx((640, 360, 1280, 540))


def test_low_objects_get_no_label():
    low = [_object("Pedestrian", height=30), _object("Vehicle", "Car", height=20)]  # 10 and 6.6 px at 720
    assert zod.read_picture(low).keyframe.boxes == ()
    assert len(zod.read_picture([_object("Vehicle", "Car", height=30)]).keyframe.boxes) == 1


def test_unclear_persons_are_measured_and_not_labelled():
    p = zod.read_picture([_object("Pedestrian", unclear=True, height=301), _object("Vehicle", unclear=True, height=900)])
    assert p.keyframe.boxes == () and p.unclear_px == pytest.approx(100, abs=0.1)


def test_object_that_nobody_could_name_counts_as_unclear():
    unnamed = _object("Pedestrian", height=301) | {"properties": {"class": "Inconclusive", "annotation_uuid": "u"}}  # its only fields
    p = zod.read_picture([unnamed])
    assert p.keyframe.boxes == () and p.unclear_px == pytest.approx(100, abs=0.1)


def test_archive_is_read_by_picture(tmp_path):
    with tarfile.open(tmp_path / "a.tar.gz", "w:gz") as tar:
        for name, content in (("object_detection", [_object("Pedestrian")]), ("ego_road", [])):
            data = json.dumps(content).encode()
            entry = tarfile.TarInfo(f"single_frames/000007/annotations/{name}.json")
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    assert list(zod.read_archive(tmp_path / "a.tar.gz")) == ["000007"]
