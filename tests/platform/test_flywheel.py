"""Leakage checks of the flywheel manifest (synthetic drives, no real data)."""

import dataclasses
import hashlib

import cv2
import numpy as np
import pandas as pd
import pytest

from datasets.adapters.kitti.drives import DriveLeakageError, RawFrame
from src.platform.training import flywheel as fw
from src.platform.training.hard_cases import HardFrame

TRAIN_DRIVE, VAL_DRIVE = "2011_09_26_drive_0001_sync", "2011_09_26_drive_0002_sync"
GUARD = fw.GuardData(
    object_drives={"000001": TRAIN_DRIVE, "000002": VAL_DRIVE},
    tracking_drives={"0000": TRAIN_DRIVE, "0001": VAL_DRIVE},
    val_ids=frozenset({"000002"}),
    train_ids=frozenset({"000001"}),
    same_picture={("0000", "000005"): "000001"},
    sources={"train_rand.txt": "ab"},
)


def _frame(seq, frame, score=0.9):
    return HardFrame(seq, frame, score, f"run/{seq}/{frame}/cam2")


def _build(frames, guard=GUARD, **kw):
    return fw.build_manifest(frames, guard, **({"label_source": "auto"} | kw))


def test_manifest_lists_new_frames_and_counts_those_already_in_train():
    m = _build([_frame("0000", "000009"), _frame("0000", "000005"), _frame("0000", "000007")])
    assert [f["ref"] for f in m["frames"]] == ["tracking/training/0000/000007", "tracking/training/0000/000009"]
    assert m["already_in_train"] == 1 and m["drives"] == [TRAIN_DRIVE] and m["sources"] == {"train_rand.txt": "ab"}


def test_manifest_says_why_a_frame_was_picked():
    frame = dataclasses.replace(_frame("0000", "000007"), signals={"camera_lidar": 0.9})
    assert _build([frame])["frames"][0]["signals"] == {"camera_lidar": 0.9}


def test_one_frame_of_a_val_drive_stops_the_build():
    with pytest.raises(DriveLeakageError):
        _build([_frame("0000", "000007"), _frame("0001", "000007")])


def test_sequence_of_unknown_origin_stops_the_build():
    with pytest.raises(DriveLeakageError):
        _build([_frame("0005", "000007")])


def test_val_picture_stops_the_build_even_when_the_drive_looks_fine():
    guard = dataclasses.replace(GUARD, same_picture={("0000", "000007"): "000002"})
    with pytest.raises(DriveLeakageError, match="val images"):
        _build([_frame("0000", "000007")], guard)


def test_nothing_new_or_nothing_selected_is_an_error():
    with pytest.raises(ValueError, match="already"):
        _build([_frame("0000", "000005")])
    with pytest.raises(ValueError, match="no flywheel frames"):
        _build([])


@pytest.mark.parametrize("source, allow, ok", [
    ("auto", False, True), ("dataset_gt", True, True), ("dataset_gt", False, False),
    ("human", True, False), ("human", False, False), ("gt", True, False),  # human is only given by a review
])
def test_label_source(source, allow, ok):
    frames = [_frame("0000", "000007")]
    if ok:
        assert _build(frames, label_source=source, allow_dataset_gt=allow)["label_source"] == source
    else:
        with pytest.raises(ValueError):
            _build(frames, label_source=source, allow_dataset_gt=allow)


def test_manifest_round_trip_checks_the_hash(tmp_path):
    m = _build([_frame("0000", "000007")])
    path = tmp_path / "m.json"
    path.write_bytes(fw.manifest_bytes(m))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert fw.load_manifest(path, sha) == m
    path.write_bytes(path.read_bytes().replace(b"000007", b"000008"))
    with pytest.raises(ValueError, match="sha256"):
        fw.load_manifest(path, sha)


def test_missing_devkit_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        fw.GuardData.load(tmp_path, tmp_path / "matches.json")


def test_name_of_the_matches_file_does_not_matter(tmp_path, monkeypatch):
    """The training downloads it under another name than the one given to the selection."""
    for name in ("devkit/mapping/train_mapping.txt", "devkit/mapping/train_rand.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    (tmp_path / "ImageSets").mkdir()
    (tmp_path / "ImageSets/val.txt").write_text("000001")
    (tmp_path / "ImageSets/train.txt").write_text("000002")
    raw = {"000001": RawFrame("2011_09_26_drive_0001_sync", 0), "000002": RawFrame("2011_09_26_drive_0002_sync", 0)}
    monkeypatch.setattr(fw, "load_object_raw_frames", lambda *a: raw)
    monkeypatch.setattr(fw, "derive_tracking_drives", lambda *a: {})
    seen = []
    for name in ("overlap_v2.json", fw.MATCHES_ARTIFACT):
        (tmp_path / name).write_text('{"matches": []}')
        seen.append(fw.GuardData.load(tmp_path, tmp_path / name).sources)
    assert seen[0] == seen[1] and len(seen[0]) == 5


def _change(manifest, **kw):
    return manifest | kw


def test_verification_accepts_the_manifest_it_belongs_to():
    refs = fw.verify_manifest(_build([_frame("0000", "000007")]), GUARD)
    assert [str(r) for r in refs] == ["tracking/training/0000/000007"]


@pytest.mark.parametrize("ref, error, word", [
    ("tracking/training/0001/000007", DriveLeakageError, "val drives"),  # written by hand, not by build_manifest
    ("tracking/training/0000/000005", ValueError, "already"),
    ("tracking/testing/0000/000007", ValueError, "training frames"),
    ("object/training/000001", ValueError, "training frames"),
])
def test_verification_repeats_the_checks(ref, error, word):
    m = _change(_build([_frame("0000", "000007")]), frames=[{"ref": ref}])
    with pytest.raises(error, match=word):
        fw.verify_manifest(m, GUARD)


def test_verification_needs_the_same_dataset_files():
    m = _build([_frame("0000", "000007")])
    other = dataclasses.replace(GUARD, sources={"train_rand.txt": "cd"})
    with pytest.raises(ValueError, match="train_rand.txt"):
        fw.verify_manifest(m, other)
    with pytest.raises(ValueError, match="twice"):
        fw.verify_manifest(_change(m, frames=m["frames"] * 2), GUARD)


CAR = {"label": "Car", "x_min": 1.0, "y_min": 2.0, "x_max": 3.0, "y_max": 4.0}


def _reviewed(boxes, queue=None, guard=GUARD):
    queue = queue or _build([_frame("0000", "000007"), _frame("0000", "000009")])
    refs = [f"tracking/training/0000/{i:06d}" for i in (7, 9)]
    return fw.build_reviewed_manifest(queue, "ab", boxes, dict.fromkeys(refs, (100, 50)), guard)


def test_only_reviewed_frames_are_kept_with_the_boxes_of_the_reviewer():
    m = _reviewed({"tracking/training/0000/000009": [CAR]})
    (frame,) = m["frames"]
    assert (frame["ref"], frame["boxes"], frame["size"]) == ("tracking/training/0000/000009", [CAR], [100, 50])
    assert (m["label_source"], m["not_reviewed"], m["queue_sha256"]) == ("human", 1, "ab")
    assert len(fw.verify_manifest(m, GUARD)) == 1


@pytest.mark.parametrize("frame", [
    {"boxes": [CAR | {"x_max": 1.0}]}, {"boxes": [CAR | {"x_min": -1.0}]}, {"boxes": [CAR | {"y_max": 51.0}]},
    {"boxes": [CAR | {"y_min": float("nan")}]}, {"boxes": [CAR | {"x_min": "1"}]}, {"boxes": [{"label": "Car"}]},
    {"boxes": None}, {"size": [100, 50, 3]}, {"size": None},
])
def test_training_checks_the_reviewed_boxes_again(frame):
    m = _reviewed({"tracking/training/0000/000007": [CAR]})
    with pytest.raises(ValueError, match="unusable boxes|a box is"):
        fw.verify_manifest(m | {"frames": [m["frames"][0] | frame]}, GUARD)


def test_review_repeats_the_leakage_checks():
    queue = _build([_frame("0000", "000007")])
    moved = dataclasses.replace(GUARD, tracking_drives={"0000": VAL_DRIVE})
    with pytest.raises(DriveLeakageError):
        _reviewed({"tracking/training/0000/000007": []}, queue, moved)
    with pytest.raises(ValueError, match="no frame has been reviewed"):
        _reviewed({}, queue)
    with pytest.raises(ValueError, match="do not wait"):
        _reviewed({}, _build([_frame("0000", "000007")], label_source="dataset_gt", allow_dataset_gt=True))


def test_label_source_and_boxes_must_agree():
    queue = _build([_frame("0000", "000007"), _frame("0000", "000009")])
    done = _reviewed({f["ref"]: [] for f in queue["frames"]})
    for wrong in (queue | {"label_source": "human"}, done | {"label_source": "dataset_gt"},
                  done | {"frames": [done["frames"][0], queue["frames"][1]]}):
        with pytest.raises(ValueError, match="bring their own boxes"):
            fw.verify_manifest(wrong, GUARD)


@pytest.fixture
def replay(tmp_path):
    """20 images of different brightness and the log of a replay that halved it."""
    folder = tmp_path / "training/image_02/0000"
    folder.mkdir(parents=True)
    levels = np.random.default_rng(0).integers(60, 200, size=20)
    for i, level in enumerate(levels):
        cv2.imwrite(str(folder / f"{i:06d}.png"), np.full((8, 8, 3), level, np.uint8))
    return tmp_path, pd.DataFrame({
        "sequence_id": "0000", "frame_id": [f"{i:06d}" for i in range(20)], "brightness": levels * 0.5,
        "status": "ok", "loop_index": 0,
    })


def test_log_of_the_training_pictures_is_accepted(replay):
    root, logs = replay
    fw.check_replayed_frames(logs, root, sample=10)


def test_the_light_may_change_during_the_day(replay):
    root, logs = replay
    dark = logs["brightness"].where(logs.index < 9, logs["brightness"] * 0.4)  # one jump
    logs = logs.assign(brightness=dark, timestamp=range(20))
    fw.check_replayed_frames(logs, root, sample=20)
    with pytest.raises(ValueError, match="too few"):
        fw.check_replayed_frames(logs[:1], root)


def _smooth(root, sequence, levels):
    folder = root / "training/image_02" / sequence
    folder.mkdir(parents=True)
    for i, level in enumerate(levels):
        picture = np.full((40, 50, 3), int(level), np.uint8)
        picture.reshape(-1, 3)[: round((level % 1) * 2000)] += 1  # the mean may lie between two gray levels
        cv2.imwrite(str(folder / f"{i:06d}.png"), picture)
    return pd.DataFrame({"sequence_id": sequence, "frame_id": [f"{i:06d}" for i in range(len(levels))], "brightness": levels,
                         "status": "ok", "loop_index": 0})


def test_other_pictures_of_a_calm_video_are_refused_also_beside_good_drives(tmp_path):
    """Neighbours in a video are almost equally bright, in the wrong drive too."""
    good = _smooth(tmp_path, "0001", 100 + 0.5 * np.arange(60))
    calm = _smooth(tmp_path, "0002", 100 - 0.5 * np.arange(20))
    fw.check_replayed_frames(pd.concat([good, calm]), tmp_path)
    wrong = calm.assign(brightness=good["brightness"][:20].to_numpy())
    for logs in (wrong, pd.concat([good, wrong])):
        with pytest.raises(ValueError, match="logs of 0002 do not belong"):
            fw.check_replayed_frames(logs, tmp_path)


def test_failed_requests_and_repeated_passes_do_not_matter(replay):
    root, logs = replay
    again = logs.assign(frame_id=logs["frame_id"] + "__L1", loop_index=1)
    failed = logs.assign(brightness=np.nan, status="error")
    fw.check_replayed_frames(pd.concat([logs, again, failed]), root, sample=30)
    with pytest.raises(ValueError, match="no successful request"):
        fw.check_replayed_frames(failed, root)


def test_log_of_other_pictures_with_the_same_numbers_is_refused(replay):
    root, logs = replay
    with pytest.raises(ValueError, match="do not belong"):
        fw.check_replayed_frames(logs.assign(brightness=logs["brightness"].to_numpy()[::-1]), root, sample=10)


def test_picture_that_cannot_be_read_is_not_called_missing(replay):
    root, logs = replay
    folder = root / "training/image_02/0000"
    folder.chmod(0)
    try:
        with pytest.raises(PermissionError):
            fw.check_replayed_frames(logs, root, sample=10)
    finally:
        folder.chmod(0o755)
    (folder / "000000.png").write_bytes(b"no picture")
    with pytest.raises(ValueError, match="not a picture"):
        fw.check_replayed_frames(logs, root, sample=10)


def test_log_of_a_frame_that_does_not_exist_is_refused(replay):
    root, logs = replay
    with pytest.raises(ValueError, match="not a KITTI tracking training image"):
        fw.check_replayed_frames(logs.assign(sequence_id="0028"), root, sample=10)
