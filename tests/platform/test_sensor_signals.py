"""Boxes of camera and LiDAR -> signals of the hard-case selection, and their way to the logs of the same request."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datasets.adapters.schema import BoundingBox3D
from src.common.types import CoordinateFrame, Detection
from src.fusion.confirm import in_picture
from src.fusion.tracker import Detection3D
from src.platform.fusion.rig import Rig
from src.platform.fusion.service import build_lidar_objects_message
from src.platform.ingestion.schemas import build_inference_message
from src.platform.monitoring.log_monitor_service import LocalObjectStore
from src.platform.training import sensor_signals as ss
from src.platform.training.hard_cases import HardCaseConfig, Reference, score_logs

REPO = Path(__file__).resolve().parents[2]
RIG, CFG = Rig.load(REPO / "configs/fusion/carla_ego.yaml"), HardCaseConfig.load(REPO / "configs/training/hard_case.yaml")


def person(x=15.0, y=0.0, score=0.9, name="Pedestrian"):
    return Detection3D(name, score, BoundingBox3D(x, y, 0.9, 0.6, 0.6, 1.8, 0.0, coordinate_frame=CoordinateFrame.EGO))


def seen(obj, score=0.8, name="Pedestrian"):
    return Detection(1, name, score, in_picture(obj, RIG.to_camera()))


def picture(i, boxes, at=None, drive="d", frame=None, moment=None):
    message = build_inference_message(sequence_id=drive, frame_id=frame or f"{i:06d}", timestamp=i / 10 if moment is None else moment,
                                      model="m", model_version="1", detections=boxes)
    return ss.Received(1000.0 + i / 10 if at is None else at, message)


def scan(i, objects, at=None, drive="d", moment=None):
    message = build_lidar_objects_message(sequence_id=drive, frame_id=f"{i:06d}", timestamp=i / 10 if moment is None else moment,
                                          model="m", model_version="1", objects=objects)
    return ss.Received(1000.0 + i / 10 if at is None else at, message)


def table(pictures, scans=()):
    return ss.signals(pictures, scans, RIG, CFG)


def test_lidar_objects_without_a_camera_box_are_counted():
    near, side = person(), person(20, 4)
    out = table([picture(0, [seen(near)])], [scan(0, [near, side])])
    assert out["unseen"].tolist() == [1] and out["confidences"].tolist() == [[0.8]]


@pytest.mark.parametrize("objects, boxes, expected", [
    ([person(score=0.3)], [], 0),                                     # too weak to believe
    ([person(x=-15)], [], 0), ([person(y=60)], [], 0),                # behind the vehicle, beside the picture
    ([person(name="Tram")], [], 0),                                   # a class that the vehicle does not know
    ([person()], [seen(person(), name="Car")], 1),                    # the box of another class
    ([person()], [seen(person(), score=0.1)], 1),                     # a camera box below the decision threshold
    ([person()], [seen(person(x=16))], 0),
])
def test_what_counts_as_unseen(objects, boxes, expected):
    assert table([picture(0, boxes)], [scan(0, objects)])["unseen"].tolist() == [expected]


def test_without_a_scan_of_the_moment_it_is_unknown_not_zero():
    out = table([picture(0, []), picture(5, []), picture(0, [], drive="other")], [scan(0, [person()])])
    assert out["unseen"].isna().tolist() == [False, True, True]


def test_a_drive_that_is_played_again_uses_its_own_scan():
    out = table([picture(0, [], at=1000), picture(0, [], at=5000)], [scan(0, [person()], at=5001), scan(0, [], at=1001)])
    assert out["unseen"].tolist() == [0, 1]


def test_scan_of_another_replay_is_not_used():
    assert table([picture(0, [], at=5000)], [scan(0, [person()], at=1000)])["unseen"].isna().all()


def test_object_that_is_missing_in_one_picture_is_a_broken_track():
    a, b, c = (seen(person(y=y)) for y in (0.0, 0.05, 0.1))
    assert table([picture(0, [a]), picture(1, []), picture(2, [c])])["broken"].tolist() == [pd.NA, 1, pd.NA]
    assert table([picture(0, [a]), picture(1, [b]), picture(2, [c])])["broken"][1] == 0
    assert table([picture(0, [a]), picture(1, []), picture(2, [])])["broken"][1] == 0  # it left, nothing is broken
    assert table([picture(0, [a]), picture(1, []), picture(3, [c])])["broken"].isna().all()  # a picture is missing
    assert table([picture(0, [a]), picture(1, [], frame="x"), picture(2, [c])])["broken"].isna().all()


def _logs(times, frame="000001"):
    return pd.DataFrame([{"request_id": f"r{i}/d/{frame}/cam2", "sequence_id": "d", "frame_id": frame, "status": "ok", "timestamp": t,
                          "brightness": 100.0, "blur_score": 600.0, "vlm_hazard": None, "vlm_ood": None} for i, t in enumerate(times)],
                        index=[7 + i for i in range(len(times))])


def test_result_reaches_the_log_of_its_own_run(tmp_path):
    rows = table([picture(1, [seen(person(), 0.25)], at=1000), picture(1, [], at=9000)], [scan(1, [person(), person(20, 4)], at=9000)])
    store = LocalObjectStore(tmp_path)
    assert ss.load(store, "2026-12-28") is None
    ss.store_signals(store, "2026-12-28", rows)
    logs = _logs([9000.5, 1000.5, 20000.0])
    joined = ss.attach(logs, ss.load(store, "2026-12-28"))
    assert joined.index.tolist() == [7, 8, 9] and joined["request_id"].tolist() == logs["request_id"].tolist()
    assert joined["confidences"].tolist() == [[], [0.25], None]
    scored = score_logs(joined, Reference(100.0, 600.0), CFG)
    assert scored["signal_camera_lidar"].tolist()[0] == pytest.approx(2 / CFG.unseen_full)
    assert scored["signal_confidence"].tolist()[:2] == [0.0, 1.0]
    assert np.isnan([scored["signal_camera_lidar"].iloc[2], scored["signal_confidence"].iloc[2], scored["signal_fragmentation"].iloc[2]]).all()


def test_merge_keeps_what_only_one_reading_knows():
    a, c = seen(person()), seen(person(y=0.1))
    first = table([picture(0, [a]), picture(1, [])], [scan(1, [person()])])
    second = table([picture(0, [a]), picture(1, []), picture(2, [c])])  # the scan is gone, the next picture has come
    out = ss.merge(first, second).sort_values("frame_id")
    assert out["frame_id"].tolist() == ["000000", "000001", "000002"] and list(out.columns) == list(ss.COLUMNS)
    assert out["broken"].tolist() == [pd.NA, 1, pd.NA] and out["unseen"].tolist() == [pd.NA, 1, pd.NA]
    assert out["confidences"].tolist() == [[0.8], [], [0.8]]
    assert ss.merge(None, second).equals(second)


def test_logs_without_signals_stay_as_they_are():
    logs = _logs([1.0])
    assert ss.attach(logs, None) is logs
    assert np.isnan(score_logs(logs, Reference(100.0, 600.0), CFG)["signal_camera_lidar"]).all()


def test_the_selection_does_not_need_the_fusion_packages():
    """The training image has no scipy."""
    code = "import sys; sys.modules['scipy'] = None; import src.platform.training.sensor_signals; assert 'src.fusion' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)
