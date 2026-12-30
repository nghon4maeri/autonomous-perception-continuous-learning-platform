"""scripts/compare_persons.py on small examples."""

import copy
import json

import cv2
import numpy as np
import pytest

from datasets.adapters.bdd100k.keyframes import recording_of
from scripts import compare_persons as cp


def test_each_person_is_found_once_and_the_rest_is_false():
    persons = np.array([[0, 0, 10, 20], [100, 0, 110, 20]], float)
    boxes = np.array([[0, 0, 10, 20], [0, 0, 10, 19], [100, 0, 110, 9], [300, 0, 310, 20]], float)
    found, false = cp.match(boxes, persons)
    assert found.tolist() == [True, False] and false == 3  # twice the same person, too small an overlap, nothing there
    assert cp.match(boxes, np.zeros((0, 4)))[1] == 4


def test_only_persons_with_enough_confidence_count(tmp_path):
    row = {"file_name": "a.jpg", "bbox": [1, 2, 3, 4]}
    rows = [row | {"category_id": c, "score": s} for c, s in ((2, 0.25), (2, 0.9), (2, 0.24), (1, 0.9), (3, 0.9))]
    (tmp_path / "predictions.json").write_text(json.dumps(rows))
    assert cp.read_boxes(tmp_path)["a"].tolist() == [[1, 2, 4, 6]] * 2


def test_models_are_compared_by_height_at_the_input(tmp_path, monkeypatch):
    images, labels = tmp_path / "bdd100k/images/val", tmp_path / "bdd100k/labels/val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    names = ["a-1", "b-1"]
    for n in names:
        cv2.imwrite(str(images / f"{n}.jpg"), np.zeros((720, 1280, 3), np.uint8))
        # 24 and 64 px high, so 12 and 32 at the input: each is the lower edge of its group; one lower, one larger; and a car
        (labels / f"{n}.txt").write_text(f"1 0.5 0.5 0.05 {24 / 720}\n1 0.2 0.5 0.05 {64 / 720}\n1 0.4 0.1 0.01 {20 / 720}\n1 0.65 0.5 0.1 {240 / 720}\n0 0.8 0.5 0.1 0.1")
    small, large, wrong = [608, 348, 64, 24], [224, 328, 64, 64], [900, 0, 20, 20]
    for model, boxes in (("base", [large]), ("new", [small, large, wrong])):
        (tmp_path / model).mkdir()
        rows = [{"file_name": f"{n}.jpg", "category_id": 2, "score": 0.5, "bbox": b} for n in names for b in boxes]
        (tmp_path / model / "predictions.json").write_text(json.dumps(rows))

    class Stats:
        images = [f"{n}.jpg" for n in names]
        load = classmethod(lambda cls, path: cls())
        map50 = lambda self, weights=None: 0.5  # noqa: E731

    monkeypatch.setattr(cp, "ValStats", Stats)
    r = cp.compare("bdd100k", tmp_path, tmp_path / "base", tmp_path / "new")
    assert {n: g["persons"] for n, g in r["recall"].items()} == {"under_12": 2, "12_32": 2, "32_100": 2, "over_100": 2}
    assert r["recall"]["12_32"]["gain_points"] == 100 and r["recall"]["32_100"]["gain_points"] == 0
    assert r["false_persons_per_picture"] == {"base": 0, "new": 1} and r["sources"] == len({recording_of(n) for n in names})
    Stats.images = ["a-1.jpg", "other.jpg"]
    with pytest.raises(ValueError, match="same 2 pictures"):
        cp.compare("bdd100k", tmp_path, tmp_path / "base", tmp_path / "new")


def _result(small=3.0, middle=-1.0, large=-1.0, map50=-1.0, false=0.12):
    recall = {"under_12": -50.0, "12_32": small, "32_100": middle, "over_100": large}
    return {"recall": {n: {"gain_points": g} for n, g in recall.items()}, "map50": {"gain_points": map50},
            "false_persons_per_picture": {"base": 0.1, "new": false}}


@pytest.mark.parametrize("change", [{"small": 2.99}, {"middle": -1.01}, {"large": -1.01}, {"map50": -1.01}, {"false": 0.121}, {"small": float("nan")}])
@pytest.mark.parametrize("dataset", cp.DATASETS)
def test_every_condition_holds_on_both_datasets(dataset, change):
    good = {d: _result() for d in cp.DATASETS}
    assert cp.failures(good) == []
    bad = copy.deepcopy(good) | {dataset: _result(**change)}
    assert len(cp.failures(bad)) == 1 and cp.failures(bad)[0].startswith(dataset)


def test_verdict_needs_the_whole_val_sets(tmp_path, monkeypatch):
    asked, pictures = [], dict(cp.DATASETS)

    def compare(dataset, data, base, new):
        asked.append((str(base), str(new)))
        return _result(small=2.0) | {"pictures": pictures[dataset]}

    monkeypatch.setattr(cp, "compare", compare)
    argv = ["compare", "--data", "d", "--base", "b/{}-640", "--new", "n/{}", "--json", str(tmp_path / "r.json")]
    assert cp.main(argv) == 0 and asked == [("b/kitti-640", "n/kitti"), ("b/bdd100k-640", "n/bdd100k")]
    out = json.loads((tmp_path / "r.json").read_text())
    assert out["passed"] is False and len(out["failed"]) == 2
    pictures["kitti"] = 100
    with pytest.raises(ValueError, match="'kitti': 100"):
        cp.main(argv)
