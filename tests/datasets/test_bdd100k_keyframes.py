"""Labels of BDD100K in the classes of KITTI (made-up label files)."""

import json
import zipfile

import pytest

from datasets.adapters.bdd100k import keyframes as kf


def _raw(*objects, name="aaaa-1"):
    return {"name": name, "attributes": {"weather": "rainy", "timeofday": "night", "scene": "city street"}, "frames": [
        {"timestamp": 10000, "objects": [{"category": c, "box2d": dict(zip(("x1", "y1", "x2", "y2"), b, strict=True))} for c, b in objects]
         + [{"category": "area/drivable", "poly2d": []}]}]}


def test_classes_and_the_ones_without_a_label():
    k = kf.read_keyframe(_raw(("car", (1, 2, 3, 4)), ("person", (5, 5, 9, 9)), ("truck", (0, 0, 9, 9)), ("traffic light", (0, 0, 5, 5))))
    assert k.boxes == (("Car", (1, 2, 3, 4)), ("Pedestrian", (5, 5, 9, 9))) and (k.weather, k.timeofday) == ("rainy", "night")


def test_rider_and_bike_become_one_cyclist():
    k = kf.read_keyframe(_raw(("rider", (10, 0, 20, 30)), ("bike", (5, 20, 25, 40))))
    assert k.boxes == (("Cyclist", (5, 0, 25, 40)),)


@pytest.mark.parametrize("objects", [
    [("rider", (10, 0, 20, 30)), ("motor", (5, 20, 25, 40))],
    [("rider", (10, 0, 20, 30))],
    [("bike", (5, 20, 25, 40))],
    [("rider", (10, 0, 20, 30)), ("bike", (5, 28, 25, 40))],  # less than a tenth of the rider
    [("rider", (10, 0, 20, 30)), ("motor", (5, 10, 25, 40)), ("bike", (18, 20, 40, 40))],  # sits on the motor
])
def test_no_cyclist_without_a_bike_below_the_rider(objects):
    assert kf.read_keyframe(_raw(*objects)).boxes == ()


def test_two_riders_do_not_share_a_bike():
    k = kf.read_keyframe(_raw(("rider", (0, 0, 10, 20)), ("rider", (4, 0, 14, 20)), ("bike", (0, 10, 10, 30))))
    assert k.boxes == (("Cyclist", (0, 0, 10, 30)),)


def test_boxes_are_cut_at_the_border_and_empty_ones_dropped():
    k = kf.read_keyframe(_raw(("car", (-5, 700, 1300, 800)), ("car", (5, 5, 5, 9))))
    assert k.boxes == (("Car", (0, 700, 1280, 720)),)


def test_archive_and_the_small_file_hold_the_same_labels(tmp_path):
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        z.writestr("100k/train/aaaa-1.json", json.dumps(_raw(("car", (1.234, 2, 3, 4)))))
        z.writestr("100k/val/bbbb-2.json", json.dumps(_raw(name="bbbb-2")))
        z.writestr("100k/test/cccc-3.json", "{}")
    labels = kf.read_archive(tmp_path / "l.zip")
    assert {s: list(k) for s, k in labels.items()} == {"train": ["aaaa-1"], "val": ["bbbb-2"]}
    for name in ("a", "b"):
        kf.save(labels, tmp_path / name)
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    loaded = kf.load(tmp_path / "a")
    assert loaded["train"]["aaaa-1"].boxes == (("Car", (1.23, 2.0, 3.0, 4.0)),) and loaded["val"] == labels["val"]
    assert kf.recording_of("aaaa-1") == "aaaa"


def test_label_file_of_another_picture_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        z.writestr("100k/train/other.json", json.dumps(_raw()))
    with pytest.raises(ValueError, match="describes"):
        kf.read_archive(tmp_path / "l.zip")
