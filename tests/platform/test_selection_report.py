"""The decision rule of the frame selection experiment (made-up results)."""

import numpy as np
import pytest

from src.common.val_stats import ValStats
from src.platform.training import selection_report as sr


def test_pictures_of_a_recording_are_drawn_together():
    w = sr.recording_weights(["b", "a", "b", "c"], samples=500)
    assert w.shape == (500, 4) and (w[:, 0] == w[:, 2]).all()
    assert (w[:, [0, 1, 3]].sum(axis=1) == 3).all()  # as many recordings as there are
    assert (w == sr.recording_weights(["b", "a", "b", "c"], samples=500)).all()


def test_resamples_are_the_score_with_each_weight():
    stats = ValStats(images=np.array(["a", "b"]), det_image=np.array([0, 1]), det_conf=np.array([0.9, 0.8]), det_class=np.array([0, 0]),
                     det_tp50=np.array([True, False]), gt_image=np.array([0, 1]), gt_class=np.array([0, 0]))
    out = sr.resampled(stats, np.array([[1, 1], [2, 0], [0, 2]]))
    assert out == pytest.approx([51 / 101, 1.0, 0.0])
    assert stats.ap50() == {0: pytest.approx(51 / 101)}


def _judge(gains, spread=0.1, **rule):
    rng = np.random.default_rng(0)
    base = {s: rng.normal(0.4, 0.01, 2000) for s in gains}
    return sr.judge("x", {s: 0.4 + g / 100 for s, g in gains.items()}, dict.fromkeys(gains, 0.4),
                    {s: base[s] + g / 100 + rng.normal(0, spread / 100, 2000) for s, g in gains.items()}, base,
                    **{"min_gain_pp": 0.5, "interval": 0.975} | rule)


def test_better_needs_every_condition():
    good = _judge({42: 1.0, 43: 0.8, 44: 1.2})
    assert good.better and good.mean_pp == pytest.approx(1.0) and 0.8 < good.low_pp < 1 < good.high_pp < 1.2
    assert good.gains_pp == pytest.approx({42: 1.0, 43: 0.8, 44: 1.2})
    small, uneven, wide = _judge({42: 0.3, 43: 0.3, 44: 0.3}), _judge({42: 3.0, 43: -0.1, 44: 3.0}), _judge({42: 1.0, 43: 1.0, 44: 1.0}, 3)
    for verdict, word in ((small, "mean gain"), (uneven, "seed 43"), (wide, "includes no gain")):
        assert len(verdict.against) == 1 and word in verdict.against[0] and not verdict.better
    assert len(_judge({42: -1.0, 43: -1.0, 44: -1.0}).against) == 3


def test_exactly_the_smallest_gain_is_enough():
    assert _judge({42: 0.5, 43: 0.5, 44: 0.5}).better


def test_a_wider_interval_is_wider():
    a, b = (_judge({42: 1.0, 43: 1.0, 44: 1.0}, interval=i) for i in (0.9, 0.99))
    assert b.low_pp < a.low_pp < a.high_pp < b.high_pp


def test_other_seeds_are_no_pair():
    values = {42: np.zeros(3)}
    with pytest.raises(ValueError, match="seeds"):
        sr.judge("x", {42: 0.1}, {43: 0.1}, values, values, min_gain_pp=0.5, interval=0.975)
