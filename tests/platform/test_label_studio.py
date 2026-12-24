"""Files for Label Studio and back (no server)."""

import copy
import xml.etree.ElementTree as ET

import pytest

from src.platform.labeling import label_studio as ls

LABELS, SHA, SIZE = ["Car", "Pedestrian"], "ab" * 32, (200, 100)
SIZES = {"a": SIZE, "b": SIZE, "c": SIZE}


def _rect(label="Car", x=10.0, y=20.0, w=30.0, h=40.0, **kw):
    value = {"x": x, "y": y, "width": w, "height": h, "rotation": 0, "rectanglelabels": [label]}
    return {"id": "r1", "type": "rectanglelabels", "from_name": "label", "to_name": "image", "original_width": SIZE[0],
            "original_height": SIZE[1], "image_rotation": 0, "value": value} | kw


def _done(*result, **kw):
    return {"id": 7, "completed_by": 1, "was_cancelled": False, "result": list(result)} | kw


def _exported(ref, *annotations, **kw):
    return {"id": 1, **ls.task(ref, SHA, f"http://x/{ref}.png", SIZE), "annotations": list(annotations),
            "predictions": []} | kw


def _read(*tasks):
    return ls.read_reviewed(list(tasks), SHA, SIZES, LABELS)


def test_config_names_are_the_ones_the_reader_expects():
    root = ET.fromstring(ls.labeling_config(["Car", 'a"<b']))
    image, rects = root.find("Image"), root.find("RectangleLabels")
    assert (image.get("name"), image.get("value")) == (ls.TO_NAME, "$image")
    assert (rects.get("name"), rects.get("toName"), rects.get("canRotate")) == (ls.FROM_NAME, ls.TO_NAME, "false")
    assert [e.get("value") for e in rects] == ["Car", 'a"<b']


def test_percent_becomes_pixels_of_the_picture():
    reviewed, missing = _read(_exported("a", _done(_rect())))
    assert reviewed == {"a": [ls.Box("Car", 20.0, 20.0, 80.0, 60.0)]} and missing == ["b", "c"]


def test_box_at_the_border_is_cut_to_the_picture():
    ((box,),) = _read(_exported("a", _done(_rect(x=-0.2, w=100.4))))[0].values()
    assert (box.x_min, box.x_max) == (0.0, 200.0)


def test_submitted_without_boxes_is_a_review_but_skipped_or_open_is_not():
    reviewed, missing = _read(
        _exported("a", _done()), _exported("b", _done(_rect(), was_cancelled=True)), _exported("c")
    )
    assert reviewed == {"a": []} and missing == ["b", "c"]


def test_skipped_once_and_then_labelled_counts_as_labelled():
    assert list(_read(_exported("a", _done(was_cancelled=True), _done(_rect())))[0]) == ["a"]


def test_boxes_of_a_model_are_never_labels():
    reviewed, missing = _read(_exported("a", predictions=[{"model_version": "m", "result": [_rect()]}]))
    assert reviewed == {} and "a" in missing


@pytest.mark.parametrize("item, word", [
    (_rect("Tram"), "label"), (_rect(w=0.0), "empty"), (_rect(x=80.0), "outside"), (_rect(y=-3.0), "outside"),
    (_rect(image_rotation=90), "rotated"), (_rect(original_width=1242), "1242x100"),
    (_rect(type="polygonlabels"), "rectangle"), (_rect(from_name="other"), "rectangle"),
    (_rect(to_name="other"), "rectangle"), (_rect(origin="prediction"), "model"),
    (_rect(x=100.1, w=0.2), "empty"), (_rect(x=-0.4, w=0.3), "empty"),  # inside the tolerance, nothing left of it
    (_rect(y=float("nan")), "numbers"), (_rect(h=True), "numbers"),
])
def test_unusable_box_is_an_error(item, word):
    with pytest.raises(ValueError, match=word):
        _read(_exported("a", _done(item)))


def test_rotated_or_doubly_labelled_box_is_an_error():
    turned, double = _rect(), _rect()
    turned["value"]["rotation"] = 12
    double["value"]["rectanglelabels"] = LABELS
    for item in (turned, double):
        with pytest.raises(ValueError):
            _read(_exported("a", _done(item)))


def test_export_must_be_a_list():
    with pytest.raises(ValueError, match="list of tasks"):
        ls.read_reviewed({}, SHA, SIZES, LABELS)


def test_box_of_a_model_that_a_person_has_corrected_is_accepted():
    assert len(_read(_exported("a", _done(_rect(origin="prediction-changed"))))[0]["a"]) == 1


def test_ambiguous_export_is_an_error():
    good = _exported("a", _done(_rect()))
    other = copy.deepcopy(good)
    other["data"]["manifest_sha256"] = "cd" * 32
    no_annotations = {k: v for k, v in good.items() if k != "annotations"}
    for tasks, word in [
        ([_exported("a", _done(_rect()), _done())], "2 submitted"), ([good, good], "twice"), ([other], "belong"),
        ([_exported("z", _done())], "belong"), ([no_annotations], "JSON-MIN"),
        ([_exported("a", _done(_rect(), completed_by=None))], "reviewer"),
    ]:
        with pytest.raises(ValueError, match=word):
            _read(*tasks)
