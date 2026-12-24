"""Per-image validation results: same mAP50 as Ultralytics, and weights that mean "count this image n times"."""

from types import SimpleNamespace

import numpy as np
import pytest
from ultralytics.utils.metrics import ap_per_class

from src.common.val_stats import ValStats, ValStatsRecorder


def make_stats(seed=0, n_images=40, classes=3, hit_rate=0.6):
    rng = np.random.default_rng(seed)
    gt_image = np.sort(rng.integers(n_images, size=n_images * 4))
    det_image = np.sort(rng.integers(n_images, size=n_images * 6))
    return ValStats(
        images=np.array([f"{i:06d}" for i in range(n_images)]),
        det_image=det_image,
        det_conf=rng.permutation(len(det_image)) / len(det_image),
        det_class=rng.integers(classes, size=len(det_image)),
        det_tp50=rng.random(len(det_image)) < hit_rate,
        gt_image=gt_image,
        gt_class=rng.integers(classes, size=len(gt_image)),
    )


def _ultralytics_map50(s):
    ap = ap_per_class(s.det_tp50[:, None], s.det_conf, s.det_class, s.gt_class)[5]
    return ap[:, 0].mean()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("hit_rate", [0.0, 0.2, 0.6])
def test_same_map50_as_ultralytics(seed, hit_rate):
    s = make_stats(seed, hit_rate=hit_rate)
    assert s.map50() == pytest.approx(_ultralytics_map50(s), abs=1e-12)


def test_class_without_detections_counts_as_zero():
    s = make_stats(classes=2)
    no_dets = ValStats(**{**s.__dict__, "gt_class": np.where(s.gt_image < 5, 7, s.gt_class)})
    assert no_dets.map50() == pytest.approx(_ultralytics_map50(no_dets), abs=1e-12)


def test_weight_two_is_the_image_twice_and_weight_zero_leaves_it_out():
    s = make_stats()
    w = np.ones(len(s.images))
    w[:10], w[10:20] = 2, 0
    det = np.concatenate([np.flatnonzero(s.det_image >= 20), np.repeat(np.flatnonzero(s.det_image < 10), 2)])
    gt = np.concatenate([np.flatnonzero(s.gt_image >= 20), np.repeat(np.flatnonzero(s.gt_image < 10), 2)])
    copied = ValStats(
        images=s.images, det_image=s.det_image[det], det_conf=s.det_conf[det], det_class=s.det_class[det],
        det_tp50=s.det_tp50[det], gt_image=s.gt_image[gt], gt_class=s.gt_class[gt],
    )
    # Not exactly equal: a copied detection is two steps of the curve, a weight is one.
    assert s.map50(w) == pytest.approx(copied.map50(), abs=5e-3)
    assert abs(s.map50(w) - s.map50()) > 5e-3


def test_class_that_is_not_in_the_sample_is_left_out():
    s = make_stats()
    only = s.gt_image[s.gt_class == 0]
    w = np.ones(len(s.images))
    w[only] = 0  # no box of class 0 left
    kept = s.gt_class != 0
    without = ValStats(**{**s.__dict__, "gt_class": s.gt_class[kept], "gt_image": s.gt_image[kept]})
    assert s.map50(w) == pytest.approx(without.map50(w))


def test_wrong_number_of_weights_or_empty_sample_is_an_error():
    s = make_stats()
    with pytest.raises(ValueError, match="one weight per image"):
        s.map50(np.ones(3))
    with pytest.raises(ValueError, match="no ground-truth"):
        s.map50(np.zeros(len(s.images)))


def test_file_round_trip(tmp_path):
    s = make_stats()
    s.save(tmp_path / "s.npz")
    assert ValStats.load(tmp_path / "s.npz").map50() == s.map50()


def _validator(training=False, seen=2):
    stats = {
        "tp": [np.array([[True, False], [False, False]]), np.zeros((0, 2), bool)],
        "conf": [np.array([0.9, 0.3]), np.zeros(0)],
        "pred_cls": [np.array([0.0, 2.0]), np.zeros(0)],
        "target_cls": [np.array([0.0]), np.array([1.0, 1.0])],
    }
    dataset = SimpleNamespace(im_files=["/x/000003.png", "/x/000007.png"])
    return SimpleNamespace(
        training=training, seen=seen, dataloader=SimpleNamespace(dataset=dataset), metrics=SimpleNamespace(stats=stats)
    )


def test_recorder_keeps_the_full_final_validation():
    rec = ValStatsRecorder()
    rec(_validator(training=True))
    rec(_validator(seen=1))
    assert rec.stats is None
    rec(_validator())
    s = rec.stats
    assert s.images.tolist() == ["000003", "000007"]
    assert (s.det_image.tolist(), s.det_tp50.tolist(), s.det_class.tolist()) == ([0, 0], [True, False], [0, 2])
    assert (s.gt_image.tolist(), s.gt_class.tolist()) == ([0, 1, 1], [0, 1, 1])


def test_recorder_refuses_results_that_are_not_per_image():
    v = _validator()
    v.metrics.stats["conf"] = [np.zeros(2)]
    with pytest.raises(RuntimeError, match="one entry per image"):
        ValStatsRecorder()(v)
