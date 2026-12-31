"""scripts/compare_suppression.py on small examples."""

import types

import cv2
import numpy as np
import pytest

from scripts import compare_suppression as cs

ADULT, CHILD = [0, 0, 100, 200, 0.9], [20, 20, 100, 200, 0.6]  # the child's box shares 0.72 of the union with the adult's
FAR = [500, 0, 600, 200, 0.3]


def test_a_looser_limit_keeps_the_second_person():
    boxes = np.array([CHILD, ADULT, FAR, [700, 0, 800, 200, 0.2]], float)
    assert cs.suppress(boxes, "nms_0.45").tolist() == [ADULT, FAR]
    assert cs.suppress(boxes, "nms_0.75").tolist() == [ADULT, CHILD, FAR]
    assert cs.suppress(boxes, "nms_0.45", 0.1)[-1].tolist() == [700, 0, 800, 200, 0.2]
    assert cs.suppress(np.zeros((0, 5)), "soft_nms").shape == (0, 5)


def test_soft_nms_lowers_the_confidence_instead():
    boxes = np.array([ADULT, [60, 0, 160, 200, 0.6], CHILD], float)  # the second shares 0.25
    kept = cs.suppress(boxes, "soft_nms")
    assert kept[:, 0].tolist() == [0, 60] and kept[1, 4] == pytest.approx(0.6 * np.exp(-0.25**2 / 0.5))
    assert boxes[1, 4] == 0.6  # the input stays


def test_nms_agrees_with_torchvision():
    import torch
    from torchvision.ops import nms

    rng = np.random.default_rng(0)
    corner = rng.uniform(0, 200, (300, 2))
    boxes = np.c_[corner, corner + rng.uniform(20, 120, (300, 2)), rng.uniform(0.25, 1, 300)]
    for limit in (0.45, 0.75):
        kept = nms(torch.tensor(boxes[:, :4]), torch.tensor(boxes[:, 4]), limit).numpy()
        assert np.array_equal(cs.suppress(boxes, f"nms_{limit}"), boxes[kept])


def _jaad(tmp_path):
    a = tmp_path / "annotations_repo"
    (a / "annotations").mkdir(parents=True)
    (a / "annotations_attributes").mkdir()
    (a / "annotations_attributes" / "video_1_attributes.xml").write_text(
        '<x><pedestrian id="c" age="child"/><pedestrian id="a" age="adult"/></x>')

    def box(frame, who, occlusion="none", outside=0):
        return (f'<box frame="{frame}" outside="{outside}" xtl="0" ytl="0" xbr="50" ybr="100"><attribute name="id">{who}</attribute>'
                f'<attribute name="occlusion">{occlusion}</attribute></box>')

    (a / "annotations" / "video_1.xml").write_text(
        f"<x><track>{box(0, 'c')}{box(1, 'c')}{box(10, 'c', 'full')}{box(20, 'c', outside=1)}</track>"
        f"<track>{box(0, 'a')}{box(30, 'nobody')}</track></x>")
    return a


def test_jaad_frames_need_a_known_age(tmp_path):
    truth = cs.read_jaad(_jaad(tmp_path))["video_1"]
    assert list(truth) == [0, 10] and [p.age for p in truth[0]] == ["child", "adult"]
    assert truth[10][0].hidden and not truth[0][0].hidden and truth[0][0].box == (0, 0, 50, 100)


def _example():
    """Three videos, a child beside an adult in each; the child's box is there but NMS at 0.45 removes it."""
    boxes = {f"video_{v}/0": np.array([ADULT, CHILD]) for v in range(3)} | {"kitti/a": np.array([ADULT, CHILD]), "bdd100k/b": np.array([FAR])}
    people = [cs.Person(tuple(ADULT[:4]), "adult", False), cs.Person(tuple(CHILD[:4]), "child", False), cs.Person((0, 0, 5, 5), "child", True)]
    truth = {f"video_{v}": {0: people} for v in range(3)}
    labelled = {"kitti/a": np.array([ADULT[:4]], float), "bdd100k/b": np.array([FAR[:4]], float)}
    return boxes, dict.fromkeys(boxes, (720, 1280)), truth, labelled


def test_gain_ceiling_and_false_persons():
    r = cs.compare(*_example())
    assert (r["child_rows"], r["recall"], r["missed"], r["missed_with_a_box"], r["ceiling_points"]) == (3, 0, 3, 3, 100)
    loose, tight = r["variants"]["nms_0.75"], r["variants"]["nms_0.55"]
    assert loose["gain_points"] == 100 and loose["gain_ci95"] == [100, 100] and tight["gain_points"] == 0
    assert r["false_persons"] == {"kitti": 0, "bdd100k": 0} and loose["false_persons"] == {"kitti": 1, "bdd100k": 0}
    assert loose["baseline_with_less_confidence"] == {"confidence": 0.1, "recall": 0}


def test_the_box_of_the_adult_is_not_an_own_box_of_the_child():
    boxes, sizes, truth, labelled = _example()
    assert cs.compare(boxes, sizes, truth, labelled)["missed_with_an_own_box"] == 3
    boxes |= {n: np.array([ADULT]) for n in boxes if n.startswith("video")}
    r = cs.compare(boxes, sizes, truth, labelled)
    assert (r["missed_with_a_box"], r["missed_with_an_own_box"]) == (3, 0)


def test_less_confidence_is_compared_at_no_more_false_persons():
    boxes, sizes, truth, labelled = _example()
    boxes |= {n: np.array([[0, 0, 100, 200, 0.9], [0, 0, 5, 5, 0.9]]) for n in boxes if n.startswith("video")}
    boxes["bdd100k/b"] = np.array([FAR, [900, 0, 950, 90, 0.2]])  # one false person as soon as the confidence is 0.2
    r = cs.compare(boxes, sizes, truth, labelled)["variants"]["nms_0.75"]
    assert r["baseline_with_less_confidence"]["confidence"] == pytest.approx(0.21)


def _result(gain=5.0, low=0.1, false=1.2, less=0.1, ceiling=9.0):
    variant = {"recall": 0.5, "gain_points": gain, "gain_ci95": [low, 20], "false_persons": {"kitti": false, "bdd100k": 1.0},
               "baseline_with_less_confidence": {"confidence": 0.2, "recall": less}}
    return {"false_persons": {"kitti": 1.0, "bdd100k": 1.0}, "ceiling_points": ceiling, "variants": dict.fromkeys(cs.VARIANTS, variant)}


def test_the_rule():
    good = _result()
    assert cs.failures(good, "soft_nms") == []
    for worse in (_result(gain=4.9), _result(low=0), _result(false=1.21), _result(less=0.5), _result(gain=float("nan"))):
        assert len(cs.failures(worse, "soft_nms")) == 1
        d = cs.decide({"seed42": good, "seed43": worse})
        assert d["kept"] is None and not d["hypothesis_wrong"] and "seed42" not in d["failed"]["soft_nms"]
    assert cs.decide({"a": _result(gain=0, ceiling=4.9), "b": _result(gain=0, ceiling=4.9)})["hypothesis_wrong"]
    fewest = _result() | {"variants": _result()["variants"] | {"nms_0.65": _result(false=1.1)["variants"]["nms_0.65"]}}
    assert cs.decide({"a": fewest, "b": fewest})["kept"] == "nms_0.65"


def test_boxes_are_saved_and_read_by_picture(tmp_path, monkeypatch):
    import torch
    import ultralytics

    asked = []

    class YOLO:
        def __init__(self, weights):
            pass

        def predict(self, picture, **settings):
            asked.append(settings)
            n = len(asked) - 1  # the first picture has no box
            xyxy = torch.tensor([ADULT[:4], CHILD[:4]][:n], dtype=torch.float32).reshape(-1, 4)
            return [types.SimpleNamespace(boxes=Boxes(xyxy, torch.full((len(xyxy),), 0.5)))]

    class Boxes:
        def __init__(self, xyxy, conf):
            self.xyxy, self.conf = xyxy, conf

        def __len__(self):
            return len(self.xyxy)

    monkeypatch.setattr(ultralytics, "YOLO", YOLO)
    monkeypatch.setattr(cs, "pictures", lambda data, jaad: ((n, np.zeros((20, 30, 3), np.uint8)) for n in ("kitti/a", "kitti/b", "bdd100k/c")))
    cs.main(["boxes", "--weights", "w", "--data", "d", "--jaad", "j", "--out", str(tmp_path / "b.npz")])
    boxes, sizes = cs.load_boxes(tmp_path / "b.npz")
    assert {n: len(b) for n, b in boxes.items()} == {"kitti/a": 0, "kitti/b": 1, "bdd100k/c": 2} and sizes["kitti/b"] == [20, 30]
    assert boxes["bdd100k/c"][1].tolist() == [20, 20, 100, 200, 0.5] and asked[0]["iou"] == 1 and asked[0]["classes"] == [cs.PERSON]


def test_the_rule_needs_the_whole_val_sets(tmp_path):
    _jaad(tmp_path)
    np.savez_compressed(tmp_path / "b.npz", names=["kitti/a"], sizes=[(20, 30)], boxes=np.zeros((0, 6)))
    with pytest.raises(ValueError, match="whole val sets"):
        cs.main(["compare", "--data", str(tmp_path), "--jaad", str(tmp_path), "--boxes", f"a={tmp_path}/b.npz", "--json", str(tmp_path / "o.json")])


def test_every_labelled_frame_of_a_video_is_read(tmp_path):
    _jaad(tmp_path)
    (tmp_path / "clips").mkdir()
    out = cv2.VideoWriter(str(tmp_path / "clips" / "video_1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(12):
        out.write(np.full((48, 64, 3), i * 20, np.uint8))
    out.release()
    got = dict(cs.jaad_pictures(tmp_path))
    assert list(got) == ["video_1/0", "video_1/10"] and got["video_1/0"].mean() < 20 < 180 < got["video_1/10"].mean()
