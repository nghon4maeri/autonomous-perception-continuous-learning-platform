"""Labels of a teacher model: matching with real boxes, thresholds, quality."""

import numpy as np
import pytest

from src.platform.labeling.auto_label import (
    Detections,
    Truth,
    covered,
    match,
    pick_thresholds,
    quality,
    to_hide,
    to_labels,
    too_weak,
)

LABELS = ["Car", "Pedestrian"]
NONE = np.zeros((0, 4))


def _found(*rows):
    """rows: (class, score, x0, y0, x1, y1)"""
    a = np.array(rows, dtype=float).reshape(-1, 6)
    return Detections(a[:, 0].astype(int), a[:, 1], a[:, 2:])


def _truth(*rows, ignore=NONE):
    a = np.array(rows, dtype=float).reshape(-1, 5)
    return Truth(a[:, 0].astype(int), a[:, 1:], np.array(ignore, dtype=float).reshape(-1, 4))


def test_each_real_box_is_found_once_and_by_the_best_detection():
    m = match([(_found((0, 0.6, 0, 0, 10, 10), (0, 0.9, 0, 0, 10, 9)), _truth((0, 0, 0, 10, 10)))], LABELS)["Car"]
    assert list(zip(m.scores, m.right, strict=True)) == [(0.9, True), (0.6, False)] and m.real == 1


def test_second_detection_may_take_the_other_real_box():
    truth = _truth((0, 0, 0, 10, 10), (0, 2, 0, 12, 10))
    m = match([(_found((0, 0.9, 1, 0, 11, 10), (0, 0.8, 1, 0, 11, 10)), truth)], LABELS)["Car"]
    assert m.right.tolist() == [True, True]


@pytest.mark.parametrize("box, right", [((0, 0, 10, 5.1), True), ((0, 0, 10, 4.9), False)])
def test_half_of_the_union_must_be_shared(box, right):
    assert match([(_found((0, 0.9, *box)), _truth((0, 0, 0, 10, 10)))], LABELS)["Car"].right.tolist() == [right]


def test_label_of_another_class_is_wrong():
    m = match([(_found((1, 0.9, 0, 0, 10, 10)), _truth((0, 0, 0, 10, 10)))], LABELS)
    assert m["Pedestrian"].right.tolist() == [False] and m["Car"].at(0.5) == (0.0, 0.0)


def test_regions_without_labels_do_not_count_against_the_teacher():
    found = _found((0, 0.9, 0, 0, 10, 10), (0, 0.8, 50, 0, 60, 10))
    assert match([(found, _truth(ignore=[(0, 0, 12, 12)]))], LABELS)["Car"].right.tolist() == [False]


def test_pictures_without_detections_count_as_missed():
    m = match([(_found(), _truth((0, 0, 0, 10, 10))), (_found((0, 0.9, 0, 0, 10, 10)), _truth((0, 0, 0, 10, 10)))], LABELS)
    assert m["Car"].at(0.5) == (1.0, 0.5)


def test_threshold_drops_the_wrong_labels_and_keeps_the_right_ones():
    found = _found((0, 0.9, 0, 0, 10, 10), (0, 0.6, 20, 0, 30, 10), (0, 0.3, 40, 0, 50, 10), (0, 0.2, 60, 0, 70, 10))
    m = match([(found, _truth((0, 0, 0, 10, 10), (0, 20, 0, 30, 10)))], LABELS)
    t = pick_thresholds(m)
    assert 0.3 < t["Car"] <= 0.6
    assert quality(m, t)["Car"] == {"precision": 1.0, "recall": 1.0, "real_boxes": 2}


def test_weak_or_unmeasured_class_is_named():
    good, weak = {"precision": 0.9, "covered": 0.8}, {"precision": 0.7}  # "covered" was never measured
    assert too_weak({"Car": good}, 0.8, 0.7) == []
    assert [r.split(":")[0] for r in too_weak({"Car": good, "Cyclist": weak}, 0.8, 0.7)] == ["Cyclist", "Cyclist"]


def test_unsure_boxes_are_hidden_and_the_rest_is_ignored():
    found = _found((0, 0.9, 0, 0, 10, 10), (0, 0.3, 20, 0, 130, 10), (1, 0.55, 40, 0, 50, 10), (0, 0.04, 60, 0, 70, 10))
    limits = {"Car": 0.5, "Pedestrian": 0.6}
    assert to_hide(found, limits, 0.05, (100, 80), LABELS) == [(20.0, 0.0, 100.0, 10.0), (40.0, 0.0, 50.0, 10.0)]


def test_real_objects_are_covered_by_a_label_or_by_paint():
    limits = {"Car": 0.5, "Pedestrian": 0.5}
    found = _found((0, 0.9, 0, 0, 10, 10), (0, 0.2, 20, 0, 26, 10), (0, 0.2, 40, 0, 44, 10), (0, 0.9, 80, 0, 90, 10))
    truth = _truth((0, 0, 0, 10, 10), (0, 20, 0, 30, 10), (0, 40, 0, 50, 10), (0, 60, 0, 70, 10), (1, 80, 0, 90, 10))
    share, area = covered([(found, truth, (100, 80))], limits, 0.05, LABELS)
    assert share == {"Car": 0.5, "Pedestrian": 0.0}  # labelled and 60 % painted; not 40 %, not missed, not another class
    assert area == pytest.approx((60 + 40) / 8000)


def test_one_label_covers_one_of_two_people_in_a_crowd():
    found, truth = _found((1, 0.9, 0, 0, 10, 20)), _truth((1, 0, 0, 10, 20), (1, 2, 0, 12, 20))
    share, _ = covered([(found, truth, (100, 80))], {"Car": 0.5, "Pedestrian": 0.5}, 0.05, LABELS)
    assert share["Pedestrian"] == 0.5


def test_labels_are_cut_at_the_border_and_filtered_per_class():
    found = _found((0, 0.5, -3, 2, 50, 200), (1, 0.5, 1, 1, 5, 5), (0, 0.4, 1, 1, 5, 5), (0, 0.9, 120, 0, 130, 10))
    labels = to_labels(found, {"Car": 0.5, "Pedestrian": 0.6}, (100, 80), LABELS)
    assert labels == [{"label": "Car", "x_min": 0.0, "y_min": 2.0, "x_max": 50.0, "y_max": 80.0, "score": 0.5}]
