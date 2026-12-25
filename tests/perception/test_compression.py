"""Compressed versions of a detector: scoring and the 8-bit conversion, on made-up pictures."""

import numpy as np
import pytest

from src.perception.detection import compression as c

cv2 = pytest.importorskip("cv2")
SIZE = (224, 640)


@pytest.fixture
def data(tmp_path):
    """Two pictures with one box each, in different places."""
    (tmp_path / "labels").mkdir()
    pictures = []
    for i, x in enumerate((0.25, 0.75)):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), np.full((375, 1242, 3), 40 + i, np.uint8))
        (tmp_path / "labels" / f"{i}.txt").write_text(f"{i} {x} 0.5 0.1 0.4\n")
        pictures.append(p)
    return pictures, tmp_path / "labels"


class Fake:
    """Answers with the labelled box of the picture, moved by ``shift`` pixels."""

    def __init__(self, shift=0.0):
        self.shift, self.i = shift, 0

    def run(self, _outputs, inputs):
        (blob,) = inputs.values()
        assert blob.shape == (1, 3, *SIZE) and blob.dtype == np.float32
        out = np.zeros((1, 7, 20), np.float32)
        x = (0.25, 0.75)[self.i]
        out[0, :4, 0] = x * 640 + self.shift, 0.5 * 193 + 15, 64, 0.4 * 193
        out[0, 4 + self.i, 0] = 0.9
        self.i += 1
        return [out]


def test_score_of_right_and_wrong_boxes(data):
    names = ["Car", "Pedestrian", "Cyclist"]
    right = c.score(Fake(), *data, SIZE, names)
    assert right["mAP50"] == pytest.approx(0.995, abs=0.01) and right["mAP50_95"] == pytest.approx(0.995, abs=0.01)
    assert set(right) == {"mAP50", "mAP50_95", "AP50_Car", "AP50_Pedestrian"}  # no cyclist is labelled
    near = c.score(Fake(shift=12), *data, SIZE, names)  # IoU 0.68
    assert near["mAP50"] == pytest.approx(right["mAP50"]) and near["mAP50_95"] < 0.5
    assert c.score(Fake(shift=200), *data, SIZE, names)["mAP50"] == 0


def test_missing_label_file_is_an_error(data):
    pictures, labels = data
    (labels / "1.txt").unlink()
    with pytest.raises(FileNotFoundError):
        c.score(Fake(), pictures, labels, SIZE, ["a", "b", "c"])


def test_one_box_is_matched_once():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60]], float)
    ok = c.match(boxes, np.zeros(3), np.array([[0, 0, 10, 10]], float), np.zeros(1))
    assert ok[:, 0].tolist() == [True, False, False]
    assert not c.match(boxes, np.ones(3), np.array([[0, 0, 10, 10]], float), np.zeros(1)).any()  # other class


def test_neighbours_that_overlap_are_matched_like_ultralytics_does():
    gt = np.array([[0, 0, 100, 100], [30, 0, 130, 100]], float)
    found = np.array([[0, 0, 100, 100], [12, 0, 112, 100]], float)  # the second one is nearer to the taken box
    assert c.match(found, np.zeros(2), gt, np.zeros(2))[:, 0].tolist() == [True, True]


def test_matches_agree_with_ultralytics_on_crowded_pictures():
    import torch
    from ultralytics.utils.metrics import _match_iou, box_iou

    rng = np.random.default_rng(0)
    for _ in range(50):
        corner = rng.uniform(0, 60, (12, 2))
        gt = np.hstack([corner, corner + rng.uniform(30, 60, (12, 2))])
        found = gt[rng.integers(0, 12, 20)] + rng.normal(0, 4, (20, 4))
        gc, fc = rng.integers(0, 2, 12), rng.integers(0, 2, 20)
        iou = box_iou(torch.from_numpy(gt).float(), torch.from_numpy(found).float()).numpy() * (gc[:, None] == fc)
        assert (c.match(found, fc, gt, gc) == np.asarray(_match_iou(iou, c.IOUS))).all()


def test_export_and_8_bit_version_give_nearly_the_same_output(tmp_path, data):
    from ultralytics import YOLO

    YOLO("yolo11n.yaml").save(tmp_path / "w.pt")
    full = c.export_onnx(tmp_path / "w.pt", SIZE, tmp_path / "full.onnx")
    small = c.quantize(full, data[0], SIZE, tmp_path / "small.onnx")
    assert small.stat().st_size < 0.4 * full.stat().st_size
    assert not list(tmp_path.glob("*.prepared.onnx"))
    blob = c.network_input(data[0][0], SIZE)
    a, b = (c.OnnxCpu(p, 2).run(None, {"": blob})[0] for p in (full, small))
    assert a.shape == b.shape == (1, 84, 2940)
    assert np.abs(a[:, :4] - b[:, :4]).mean() < 5  # pixels
    assert b[:, 4:].max() > 0  # the scores are not rounded away
    names = [str(i) for i in range(80)]
    assert "mAP50" in c.score(small, *data, SIZE, names)  # with processes
