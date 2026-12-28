"""Promotion gate: everything that is missing or not comparable speaks against the candidate."""

import dataclasses

import numpy as np
import pytest

from src.platform.training import gate
from tests.common.test_val_stats import make_stats

PARAMS = dict.fromkeys(gate.SAME_PARAMS, "x") | {"train_labels_sha256": "official"}
DRIVES = {f"{i:06d}": f"d{i // 4}" for i in range(40)}  # 10 drives of 4 frames


def _model(hits, seed, *, flywheel=False, **params):
    """``hits``: share of the detections that match; all models share boxes and confidences."""
    base = make_stats(0)
    tp = np.random.default_rng(1).permutation(len(base.det_tp50)) < hits * len(base.det_tp50)
    stats = dataclasses.replace(base, det_tp50=tp)
    extra = {}
    if flywheel:
        extra = {"flywheel_manifest_sha256": "m", "train_labels_sha256": "all", "base_train_labels_sha256": "official"}
    label_source = "human" if flywheel else None
    return gate.Scored(f"run{seed}", PARAMS | {"seed": str(seed)} | extra | params, stats.map50(), stats, label_source)


def _pairs(base=0.5, cand=0.8, **cand_params):
    return [(_model(base, s), _model(cand, s, flywheel=True, **cand_params)) for s in (42, 43)]


def _judge(pairs):
    return gate.quality_failures(pairs, gate.gain_interval(pairs, DRIVES, samples=200))


def test_clear_gain_on_two_seeds_is_eligible():
    assert _judge(_pairs()) == []
    assert gate.release_failures({"42": 12.0, "43": 50.0}, 50.0, "passed") == []


def test_equal_models_are_refused_for_gain_and_interval():
    reasons = _judge(_pairs(0.5, 0.5))
    assert sum("needs +0.5 pp" in r for r in reasons) == 2
    assert any("includes no gain" in r for r in reasons)


def test_one_seed_without_gain_is_enough_to_refuse():
    good, bad = _pairs()[0], _pairs(0.5, 0.4)[1]
    assert any(r.startswith("seed 43: mAP50 gain -") for r in _judge([good, bad]))


def test_one_seed_twice_is_not_two_seeds():
    pair = _pairs()[0]
    assert any("needs 2 seeds" in r for r in _judge([pair, pair]))


def test_no_pairs_and_no_interval_are_refused():
    reasons = gate.quality_failures([], None)
    assert any("needs 2 seeds" in r for r in reasons) and any("no confidence interval" in r for r in reasons)


@pytest.mark.parametrize("name", ["val_labels_sha256", "train_epochs", "val_split_hash", "model_config_hash",
                                  "weights_sha256"])
def test_different_conditions_are_refused(name):
    assert sum(name in r for r in _judge(_pairs(**{name: "y"}))) == 2


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("value", ["labels with the old bug", None])
def test_other_or_unknown_official_train_labels_are_refused(side, value):
    """A baseline trained on worse labels would make every candidate look better."""
    pairs = _pairs()
    key = ("train_labels_sha256", "base_train_labels_sha256")[side]
    for pair in pairs:
        pair[side].params[key] = value
    assert sum("official train labels" in r for r in _judge(pairs)) == 2


def test_unknown_condition_is_refused_even_when_both_lack_it():
    pairs = _pairs()
    for b, c in pairs:
        b.params.pop("val_labels_sha256"), c.params.pop("val_labels_sha256")
    assert sum("val_labels_sha256" in r for r in _judge(pairs)) == 2


def test_baseline_and_candidate_must_differ_in_the_flywheel_data():
    pairs = [(c, b) for b, c in _pairs()]
    reasons = _judge(pairs)
    assert any("baseline was trained with" in r for r in reasons) and any("without flywheel" in r for r in reasons)


def test_per_image_results_must_belong_to_the_logged_score():
    b, c = _pairs()[0]
    pairs = [(b, dataclasses.replace(c, map50=c.map50 + 0.01)), _pairs()[1]]
    assert any("per-image results of the candidate" in r for r in _judge(pairs))


@pytest.mark.parametrize("source", ["dataset_gt", "auto", None])
def test_labels_nobody_reviewed_are_refused(source):
    pairs = [(b, dataclasses.replace(c, label_source=source)) for b, c in _pairs()]
    assert _judge(pairs) == [f"label_source {source}: only labels of a person or a checked teacher count"]


@pytest.mark.parametrize("name", ["train_epochs", "val_labels_sha256", "flywheel_manifest_sha256"])
def test_seeds_must_repeat_one_experiment(name):
    """Each pair is fair in itself, but the two pairs are different experiments."""
    (b, c), other = _pairs()
    if name != "flywheel_manifest_sha256":
        b.params[name] = "y"
    c.params[name] = "y"
    assert _judge([(b, c), other]) == [f"seed 43 and seed 42: {name} differs"]


def test_different_images_give_no_interval():
    (b, c), other = _pairs()
    swapped = dataclasses.replace(c.stats, images=c.stats.images[::-1])
    pairs = [(b, dataclasses.replace(c, stats=swapped)), other]
    assert not gate.same_images(pairs)
    with pytest.raises(ValueError, match="different images"):
        gate.gain_interval(pairs, DRIVES)
    assert any("validated on different images" in r for r in gate.quality_failures(pairs, None))


def test_interval_of_one_drive_is_refused():
    pairs = _pairs()
    reasons = gate.quality_failures(pairs, gate.gain_interval(pairs, dict.fromkeys(DRIVES, "d"), samples=5))
    assert reasons == ["the interval needs at least 2 drives"]


def test_interval_is_reproducible_and_resamples_drives():
    pairs = _pairs(0.5, 0.6)
    a, b = (gate.gain_interval(pairs, DRIVES, samples=200) for _ in range(2))
    assert a == b and a.drives == 10 and a.low < a.high
    one_drive = gate.gain_interval(pairs, dict.fromkeys(DRIVES, "d"), samples=20)
    assert one_drive.low == one_drive.high  # nothing to resample


def test_frame_without_a_drive_is_an_error():
    with pytest.raises(KeyError):
        gate.gain_interval(_pairs(), {"000000": "d"}, samples=2)


@pytest.mark.parametrize("p99, carla, word", [
    (None, "passed", "not measured"), (50.01, "passed", "not within the budget"), (0.0, "passed", "not within the budget"),
    (float("nan"), "passed", "not within the budget"), (12.0, "not_run", "not_run"), (12.0, "failed", "failed"),
])
def test_release_conditions(p99, carla, word):
    reasons = gate.release_failures({"42": 12.0, "43": p99}, 50.0, carla)
    assert len(reasons) == 1 and word in reasons[0]
    assert carla != "passed" or reasons[0].startswith("seed 43")


def test_lost_persons_are_counted_per_image_and_above_the_confidence_that_is_used():
    def model(found, seed):  # found: confidences of the persons found in each of two images
        image = np.repeat(np.arange(2), [len(f) for f in found])
        n = len(image)
        stats = dataclasses.replace(
            make_stats(0), images=np.array(["a", "b"]), det_image=image, det_conf=np.concatenate(found).astype(float),
            det_class=np.full(n, gate.PERSON), det_tp50=np.ones(n, bool), gt_image=np.array([0, 0, 0, 1, 1, 1]), gt_class=np.full(6, gate.PERSON))
        return gate.Scored("r", {"seed": str(seed)}, 0.5, stats)

    base, other = model([[0.9, 0.8], [0.9]], 42), model([[0.9, 0.8], [0.1]], 43)
    pairs = [(base, model([[0.9, 0.2], [0.9, 0.9, 0.9]], 42)), (other, other)]
    report = gate.persons(pairs)
    assert report["seeds"]["42"] == {"found_before": 3, "found_after": 4, "lost_at_least": 1, "gained_at_least": 2}
    assert report["seeds"]["43"]["lost_at_least"] == 0
    assert report["same_training"] == {"lost_share_mean": pytest.approx(1 / 6), "lost_share_max": pytest.approx(1 / 3)}
    assert gate.persons(pairs[:1])["same_training"] is None  # one baseline says nothing about the noise


def test_boxes_of_other_classes_and_false_ones_are_no_persons():
    stats = make_stats(0)
    nothing = dataclasses.replace(stats, det_tp50=np.zeros_like(stats.det_tp50))
    assert nothing.found(gate.PERSON, 0).sum() == 0
    others = dataclasses.replace(stats, det_class=np.zeros_like(stats.det_class), det_tp50=np.ones_like(stats.det_tp50))
    assert others.found(gate.PERSON, 0).sum() == 0
    empty = [(dataclasses.replace(b, stats=nothing), dataclasses.replace(c, stats=nothing)) for b, c in _pairs()]
    report = gate.persons(empty)
    assert report["same_training"] is None and report["seeds"]["42"]["lost_at_least"] == 0


def test_persons_are_not_compared_across_images_or_unlike_baselines():
    pairs = _pairs()
    assert gate.persons(pairs)["same_training"] is not None
    pairs[1][0].params["train_epochs"] = "y"
    assert gate.persons(pairs)["same_training"] is None
    other = dataclasses.replace(pairs[0][1].stats, images=np.array([f"x{i}" for i in pairs[0][1].stats.images]))
    assert gate.persons([(pairs[0][0], dataclasses.replace(pairs[0][1], stats=other))]) is None


def test_persons_are_counted_as_the_scenarios_do():
    from src.platform.simulation import judge

    assert gate.MIN_CONFIDENCE == judge.MIN_CONFIDENCE


def test_no_latency_at_all_is_refused():
    assert gate.release_failures({}, 50.0, "passed") == ["latency not measured"]
