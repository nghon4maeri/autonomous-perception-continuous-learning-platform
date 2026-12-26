"""Choosing pictures without their labels: the three strategies of src/platform/training/frame_selection.py."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.platform.training import frame_selection as fs

BOX = np.array([[10, 10, 30, 30], [50, 10, 70, 30]], float)
CLASSES = np.array([0, 1])


def test_mirrored_boxes_return_to_their_place():
    assert fs.mirror(np.array([[10, 5, 30, 20]]), 100).tolist() == [[70, 5, 90, 20]]
    assert fs.mirror(fs.mirror(BOX, 100), 100).tolist() == BOX.tolist()
    assert fs.mirror(np.zeros((0, 4)), 100).shape == (0, 4)


def test_instability_counts_missing_moved_and_renamed_boxes():
    none = np.zeros((0, 4)), np.zeros(0)
    assert fs.instability(BOX, CLASSES, BOX, CLASSES) == 0
    assert fs.instability(BOX, CLASSES, BOX[::-1], CLASSES[::-1]) == 0  # the order does not matter
    assert fs.instability(BOX, CLASSES, BOX[:1], CLASSES[:1]) == pytest.approx(1 / 3)
    assert fs.instability(BOX, CLASSES, BOX, np.array([0, 2])) == pytest.approx(1 / 3)
    assert fs.instability(BOX[:1], CLASSES[:1], BOX[:1] + [10, 0, 10, 0], CLASSES[:1]) == pytest.approx((1 - 1 / 3) / 2)
    assert fs.instability(BOX, CLASSES, *none) == fs.instability(*none, BOX, CLASSES) == pytest.approx(2 / 3)
    assert fs.instability(*none, *none) is None


def test_each_box_has_one_partner():
    twice = np.vstack([BOX[:1], BOX[:1]])
    assert fs.instability(BOX[:1], CLASSES[:1], twice, np.array([0, 0])) == pytest.approx(1 / 3)


def test_one_flickering_box_is_less_than_many():
    many = np.array([[20 * i, 0, 20 * i + 10, 10] for i in range(10)], float)
    none = np.zeros((0, 4)), np.zeros(0)
    one = fs.instability(BOX[:1], CLASSES[:1], *none)
    nine_of_ten = fs.instability(many, np.zeros(10), many[:1], np.zeros(1))
    assert one == 0.5 < nine_of_ten < fs.instability(many, np.zeros(10), *none) < 1


def test_novelty_is_the_distance_to_the_nearest_known_picture():
    known = np.array([[1, 0], [0, 1]])
    assert fs.novelty(np.array([[2, 0], [-1, 0], [1, 1]]), known) == pytest.approx([0, 0.5, (1 - 2**-0.5) / 2])
    for bad in ([[0, 0]], [[np.nan, 1]]):
        with pytest.raises(ValueError):
            fs.novelty(np.array(bad), known)


def test_random_choice_depends_on_the_seed_only():
    names = [f"p{i}" for i in range(50)]
    a = fs.pick_random(names, 10, 1)
    assert a == fs.pick_random(names, 10, 1) != fs.pick_random(names, 10, 2) and len(set(a)) == 10


def test_highest_scores_without_the_unrated_pictures():
    assert fs.pick_highest(["c", "a", "b", "d"], [0.5, 0.5, None, 0.9], 3) == ["d", "a", "c"]
    with pytest.raises(ValueError, match="only 3"):
        fs.pick_highest(["c", "a", "b", "d"], [0.5, 0.5, None, 0.9], 4)


def test_spread_choice_leaves_out_near_copies():
    angle = np.radians([0, 1, 90, 180])
    x = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    names = ["first", "copy", "side", "back"]
    assert fs.pick_spread(names, np.array([0.9, 0.89, 0.5, 0.5]), x, 3, 0.1) == ["first", "back", "side"]
    with pytest.raises(ValueError, match="only 3"):
        fs.pick_spread(names, np.ones(4), x, 4, 0.1)


@pytest.mark.parametrize("names, count", [(["a", "a"], 1), (["a", "b"], 3), (["a", "b"], 0)])
def test_impossible_choices_are_refused(names, count):
    with pytest.raises(ValueError):
        fs.pick_random(names, count, 0)


def test_no_function_takes_a_label():
    for name, f in inspect.getmembers(fs, inspect.isfunction):
        assert not {"labels", "truth", "annotations"} & inspect.signature(f).parameters.keys(), name


def test_settings_of_the_experiment():
    s = yaml.safe_load((Path(__file__).parents[2] / "configs/training/frame_selection.yaml").read_text())
    assert s["strategies"][0] == "random" and len(s["seeds"]) >= 3 and s["min_gain_pp"] > 0
    assert s["training"]["weights"] == "last" and s["interval"] >= 1 - 0.05 / (len(s["strategies"]) - 1)
