"""Hard-case scoring and selection from log rows (no ground truth, no services)."""

import inspect
import math
from pathlib import Path

import pandas as pd
import pytest

from src.platform.training import hard_cases as hc

CFG = hc.HardCaseConfig.load(Path(__file__).resolve().parents[2] / "configs/training/hard_case.yaml")
REF = hc.Reference(brightness=100.0, blur_score=600.0)


def _logs(scale=1.0, frames=range(10), run="r1", seq="0000", **extra):
    rows = [
        {"request_id": f"{run}/{seq}/{i:06d}/cam2", "sequence_id": seq, "frame_id": f"{i:06d}", "status": "ok",
         "brightness": 100.0 * scale, "blur_score": 600.0 * scale**2, "vlm_hazard": None, "vlm_ood": None, **extra}
        for i in frames
    ]
    return pd.DataFrame(rows)


def test_no_function_takes_ground_truth():
    """Production has no labels; a score that needs them could not run there."""
    for name, fn in inspect.getmembers(hc, inspect.isfunction):
        for p in inspect.signature(fn).parameters:
            assert not any(w in p.lower() for w in ("truth", "label", "annotation", "gt")), (name, p)


def test_missing_signal_is_left_out_not_counted_as_easy():
    only = hc.compute_unlabeled_hard_case_score({"anomaly": 0.8, "vlm": None}, CFG)
    both = hc.compute_unlabeled_hard_case_score({"anomaly": 0.8, "vlm": 0.0}, CFG)
    assert only == pytest.approx(0.8) and both == pytest.approx(0.8)


def test_one_strong_signal_is_enough_and_a_common_weak_one_is_not():
    """With a mean, a black picture or four objects that only the LiDAR sees would stay below the threshold."""
    calm = {"confidence": 0.0, "camera_lidar": 0.0, "anomaly": 0.0, "vlm": 0.0}
    for name in ("camera_lidar", "anomaly", "vlm"):
        assert hc.compute_unlabeled_hard_case_score(calm | {name: 1.0}, CFG) == 1.0
    assert hc.compute_unlabeled_hard_case_score(calm | {"confidence": 1.0}, CFG) < CFG.score_threshold
    quiet = _logs(1.0, confidences=[], broken=0.0)
    assert hc.select_frames(hc.score_logs(quiet.assign(unseen=0.0), REF, CFG), CFG) == []
    assert [f.frame_id for f in hc.select_frames(hc.score_logs(quiet.assign(unseen=2.0), REF, CFG), CFG)] == ["000000", "000005"]


def test_nothing_known_gives_no_score():
    assert hc.compute_unlabeled_hard_case_score(dict.fromkeys(hc.SIGNALS), CFG) is None
    assert hc.compute_unlabeled_hard_case_score({"fragmentation": 1.0}, CFG) is None  # weight 0


def test_misspelled_signal_is_an_error():
    with pytest.raises(ValueError, match="anomly"):
        hc.compute_unlabeled_hard_case_score({"anomly": 1.0}, CFG)


@pytest.mark.parametrize("brightness, blur, expected", [
    (100, 600, 0.0), (50, 600, 1.0), (200, 600, 1.0), (10, 600, 1.0), (100, 150, 1.0),
    (100, 2400, 0.0),  # sharper than the reference is fine
    (100 / math.sqrt(2), 600, 0.5), (0, 0, 1.0), (None, 150, 1.0), (math.nan, None, None),
])
def test_anomaly_signal(brightness, blur, expected):
    got = hc.anomaly_signal(brightness, blur, REF, CFG)
    assert got is None if expected is None else got == pytest.approx(expected)


@pytest.mark.parametrize("confidences, expected", [
    (None, None), ([], 0.0), ([0.25], 1.0), ([0.9, 0.35], 0.5), ([0.9], 0.0),
])
def test_confidence_signal(confidences, expected):
    got = hc.confidence_signal(confidences, CFG)
    assert got is None if expected is None else got == pytest.approx(expected)


@pytest.mark.parametrize("hazard, ood, expected", [
    (None, None, None), (math.nan, None, None), (False, None, 0.0), (False, True, 1.0), (True, False, 1.0),
])
def test_vlm_signal(hazard, ood, expected):
    assert hc.vlm_signal(hazard, ood) == expected


def test_failed_requests_are_not_scored():
    logs = pd.concat([_logs(0.5), _logs(0.5, status="error", run="r2")])
    assert len(hc.score_logs(logs, REF, CFG)) == 10


def test_repeated_passes_of_a_looped_replay_are_ignored():
    again = _logs(0.1, loop_index=1)
    again["frame_id"] += "__L1"
    logs = pd.concat([_logs(1.0, loop_index=0), again])
    assert hc.reference_of(logs) == REF
    assert hc.select_frames(hc.score_logs(logs, REF, CFG), CFG) == []


def test_dark_frames_are_selected_and_thinned():
    got = hc.select_frames(hc.score_logs(_logs(0.5), REF, CFG), CFG)
    assert [f.frame_id for f in got] == ["000000", "000005"]
    assert hc.select_frames(hc.score_logs(_logs(1.0), REF, CFG), CFG) == []


def test_short_episodes_are_noise():
    logs = _logs(0.5, frames=[0, 1, 5, 6, 7])  # 0-1 is too short, 5-7 is long enough
    assert [f.frame_id for f in hc.select_frames(hc.score_logs(logs, REF, CFG), CFG)] == ["000005"]


def test_episode_between_two_strides_keeps_one_frame():
    logs = _logs(0.5, frames=[6, 7, 8])
    assert [f.frame_id for f in hc.select_frames(hc.score_logs(logs, REF, CFG), CFG)] == ["000006"]


def test_frames_of_different_runs_or_sequences_do_not_make_an_episode():
    logs = pd.concat([_logs(0.5, [0, 1]), _logs(0.5, [2, 3], run="r2"), _logs(0.5, [4], seq="0001")])
    assert hc.select_frames(hc.score_logs(logs, REF, CFG), CFG) == []


def test_pictures_of_the_camera_stream_make_one_run():
    """Each of them has a request id of its own, so by the id alone none would ever have a neighbour."""
    logs = _logs(0.4)
    logs["request_id"] = [f"stream-{i:032x}" for i in range(len(logs))]
    assert [f.frame_id for f in hc.select_frames(hc.score_logs(logs, REF, CFG), CFG)] == ["000000", "000005"]


def test_frame_that_is_hard_in_two_runs_is_listed_once_with_its_highest_score():
    logs = pd.concat([_logs(0.6, run="r1"), _logs(0.4, run="r2"), _logs(0.65, run="r3")])
    got = hc.select_frames(hc.score_logs(logs, REF, CFG), CFG)
    assert [f.frame_id for f in got] == ["000000", "000005"]
    assert all(f.score == 1.0 and f.request_id.startswith("r2/") for f in got)


def test_a_picked_frame_says_what_each_signal_gives_alone():
    logs = _logs(1.0).assign(unseen=99, broken=0)
    got = hc.select_frames(hc.score_logs(logs, REF, CFG), CFG)
    assert got and all(f.signals == {"camera_lidar": CFG.weights["camera_lidar"]} for f in got)  # what saw nothing is left out


def test_reference_ignores_failed_requests_and_refuses_empty_windows():
    logs = pd.concat([_logs(1.0), _logs(0.1, frames=range(50), status="error", run="r2")])
    assert hc.reference_of(logs) == REF
    with pytest.raises(ValueError, match="reference"):
        hc.reference_of(logs[logs["status"] == "none"])


@pytest.mark.parametrize("change", [
    {"weights": {"anomaly": 1.0}}, {"weights": dict.fromkeys(hc.SIGNALS, 0.0)}, {"brightness_factor": 1.0},
    {"score_threshold": 0.0}, {"stride": 0}, {"min_consecutive": 0}, {"band_width": 0.0},
])
def test_bad_config_is_refused(change):
    with pytest.raises(ValueError):
        hc.HardCaseConfig(**{**CFG.__dict__, **change})
