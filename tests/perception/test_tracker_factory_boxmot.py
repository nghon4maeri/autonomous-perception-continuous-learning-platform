"""TrackerFactory against the REAL boxmot 26 classes (no mocks, CPU only, no weights)."""

from __future__ import annotations

import numpy as np
import pytest

boxmot = pytest.importorskip("boxmot")

from src.common.types import Detection, TrackedObject  # noqa: E402
from src.perception.tracking.tracker_factory import (  # noqa: E402
    TrackerFactory,
    _BoxmotTracker,
)

CLASSES = ["Car", "Pedestrian"]
IMG = np.zeros((375, 1242, 3), dtype=np.uint8)


def _frame_dets(f: int) -> list[Detection]:
    return [
        Detection(0, "Car", 0.9, (100 + 5 * f, 100, 200 + 5 * f, 250)),
        Detection(1, "Pedestrian", 0.8, (400, 100, 480, 300)),
    ]


@pytest.mark.parametrize("name", ["bytetrack", "ocsort", "botsort"])
def test_real_tracker_runs_three_frames(name):
    tracker = TrackerFactory.create(name, class_names=CLASSES)
    assert isinstance(tracker, _BoxmotTracker)
    out: list[TrackedObject] = []
    for f in range(3):
        out = tracker.update(_frame_dets(f), IMG)
    # Both ids must be confirmed and strings after 3 frames of consistent detections.
    for t in out:
        assert isinstance(t.track_id, str)
        assert t.class_name in CLASSES


@pytest.mark.parametrize("name", ["bytetrack", "ocsort", "botsort"])
def test_real_update_return_format_is_x1y1x2y2_id_conf_cls_detind(name):
    """_BoxmotTracker parses columns [x1, y1, x2, y2, id, conf, cls, det_ind]."""
    tracker = TrackerFactory.create(name, class_names=CLASSES)
    raw = None
    for f in range(5):
        dets = np.array(
            [[100 + 5 * f, 100, 200 + 5 * f, 250, 0.9, 0], [400, 100, 480, 300, 0.8, 1]],
            dtype=np.float32,
        )
        raw = tracker._inner.update(dets, IMG)
    assert isinstance(raw, np.ndarray)
    assert raw.ndim == 2 and raw.shape == (2, 8)
    by_cls = {int(r[6]): r for r in raw}
    assert set(by_cls) == {0, 1}
    ped = by_cls[1]
    assert ped[0] == pytest.approx(400, abs=1) and ped[3] == pytest.approx(300, abs=1)
    assert ped[5] == pytest.approx(0.8, abs=1e-3)
    assert {int(r[7]) for r in raw} == {0, 1}  # det_ind points back into the input rows
    assert len({int(r[4]) for r in raw}) == 2  # distinct ids


def test_real_reset_between_sequences():
    tracker = TrackerFactory.create("bytetrack", class_names=CLASSES)
    for f in range(4):
        tracker.update(_frame_dets(f), IMG)
    tracker.reset()
    assert tracker._prev_ids == set()


def test_yaml_config_is_loaded_into_dataclass(tmp_path):
    cfg = tmp_path / "bt.yaml"
    cfg.write_text("track_thresh: 0.4\nmax_lost_frames: 12\n")
    tracker = TrackerFactory.create("bytetrack", class_names=CLASSES, config_path=cfg)
    assert tracker._inner.config.track_thresh == pytest.approx(0.4)
    assert tracker._inner.config.max_lost_frames == 12
    assert isinstance(tracker._inner.config, boxmot.ByteTrackConfig)


def test_ocsort_yaml_config(tmp_path):
    cfg = tmp_path / "oc.yaml"
    cfg.write_text("delta_t: 5\nuse_byte: true\n")
    tracker = TrackerFactory.create("ocsort", class_names=CLASSES, config_path=cfg)
    assert tracker._inner.config.delta_t == 5 and tracker._inner.config.use_byte is True


def test_yaml_unknown_key_rejected(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("track_thresh: 0.4\nnot_a_param: 1\n")
    with pytest.raises(ValueError, match="not_a_param"):
        TrackerFactory.create("bytetrack", class_names=CLASSES, config_path=cfg)


def test_yaml_must_be_mapping(tmp_path):
    cfg = tmp_path / "list.yaml"
    cfg.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        TrackerFactory.create("ocsort", class_names=CLASSES, config_path=cfg)


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        TrackerFactory.create("ocsort", class_names=CLASSES, config_path=tmp_path / "nope.yaml")


def test_botsort_without_reid_uses_no_embeddings():
    tracker = TrackerFactory.create("botsort", class_names=CLASSES)
    assert tracker._inner.config.use_embeddings is False


def test_botsort_yaml_use_embeddings_true_without_reid_is_overridden(tmp_path):
    cfg = tmp_path / "bs.yaml"
    cfg.write_text("use_embeddings: true\nuse_cmc: false\n")
    tracker = TrackerFactory.create("botsort", class_names=CLASSES, config_path=cfg)
    assert tracker._inner.config.use_embeddings is False
    assert tracker._inner.config.use_cmc is False


def test_unknown_tracker_still_rejected():
    with pytest.raises(ValueError, match="Unknown tracker"):
        TrackerFactory.create("sort", class_names=CLASSES)


# --- shipped KITTI configs (Task 1.7) ---
_CFG_DIR = __import__("pathlib").Path(__file__).resolve().parents[2] / "configs" / "tracking"


@pytest.mark.parametrize("name,file", [("bytetrack", "bytetrack_kitti.yaml"), ("ocsort", "ocsort_kitti.yaml")])
def test_shipped_kitti_yaml_loads_through_factory(name, file):
    tracker = TrackerFactory.create(name, class_names=CLASSES, config_path=_CFG_DIR / file)
    cfg = tracker._inner.config
    default = type(cfg)()
    assert cfg != default  # the YAML really changed something


def test_shipped_yaml_with_legacy_key_still_raises(tmp_path):
    cfg = tmp_path / "legacy.yaml"
    cfg.write_text((_CFG_DIR / "bytetrack_kitti.yaml").read_text() + "\nframe_rate: 10\n")
    with pytest.raises(ValueError, match="frame_rate"):
        TrackerFactory.create("bytetrack", class_names=CLASSES, config_path=cfg)
