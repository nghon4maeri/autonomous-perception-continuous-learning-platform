"""What the boxes of the camera and the LiDAR say about a picture, for the hard-case selection. No labels are used.

The inference logs hold no boxes. They are in the topics ``apcl.inference.results`` and ``apcl.lidar.objects`` for a few days;
scripts/collect_sensor_signals.py reads them and keeps one row per picture in Silver:

- ``confidences``: of all camera boxes
- ``broken``: objects found in the picture before and in the one after, but not in this one. None at the ends of a drive
- ``unseen``: LiDAR objects inside the picture without a camera box of their class. None without a scan of the same moment
"""

from __future__ import annotations

import bisect
import io
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.common.types import CoordinateFrame, Detection

if TYPE_CHECKING:  # the training image, which only reads the finished rows, has no scipy for the fusion
    import pandas as pd

    from src.fusion.tracker import Detection3D
    from src.platform.fusion.rig import Rig
    from src.platform.monitoring.log_monitor_service import ObjectStore
    from src.platform.training.hard_cases import HardCaseConfig

PREFIX = "sensor-signals"
COLUMNS = ("sequence_id", "frame_id", "received", "confidences", "broken", "unseen")
SAME_MOMENT_S = 0.06  # between a picture and a scan, as in the live fusion
SAME_RUN_S = 600.0  # between their arrivals; a scan of an earlier replay may come from another model
SAME_OBJECT = 0.4  # IoU of a box with itself two pictures later
SAME_REQUEST_S = 60.0  # between the log of a request and its result


@dataclass(frozen=True)
class Received:
    """A message and when Kafka got it, in epoch seconds."""

    at: float
    message: dict[str, Any]


def _boxes(message: dict[str, Any], rig: Rig, least: float) -> list[Detection]:
    return [Detection(d["class_id"], rig.classes[d["class_name"]], d["confidence"], d["bbox_2d"])
            for d in message["detections"] if d["class_name"] in rig.classes and d["confidence"] >= least]


def _objects(message: dict[str, Any], rig: Rig) -> list[Detection3D]:
    from datasets.adapters.schema import BoundingBox3D
    from src.fusion.tracker import Detection3D

    return [Detection3D(rig.classes[o["class_name"]], o["confidence"],
                        BoundingBox3D(**{**o["bbox_3d"], "coordinate_frame": CoordinateFrame(o["bbox_3d"]["coordinate_frame"])}))
            for o in message["objects"] if o["class_name"] in rig.classes]


def broken_tracks(before: list[Detection], now: list[Detection], after: list[Detection], min_overlap: float) -> int:
    """Objects of ``before`` and ``after`` without a box half way between the two."""
    from src.fusion.confirm import iou

    count = 0
    for a in before:
        same = max((b for b in after if b.class_name == a.class_name), key=lambda b: iou(a.bbox, b.bbox), default=None)
        if same is None or iou(a.bbox, same.bbox) < SAME_OBJECT:
            continue
        middle = [(p + q) / 2 for p, q in zip(a.bbox, same.bbox, strict=True)]
        count += not any(b.class_name == a.class_name and iou(middle, b.bbox) >= min_overlap for b in now)
    return count


def _number(message: dict[str, Any]) -> int | None:
    return int(message["frame_id"]) if message["frame_id"].isdecimal() else None  # a repeated pass has a suffix


def signals(pictures: Iterable[Received], scans: Iterable[Received], rig: Rig, cfg: HardCaseConfig,
            within: tuple[float, float] | None = None) -> pd.DataFrame:
    """One row per picture. ``pictures`` of one drive are in the order in which they were sent.
    ``within``: only the pictures that arrived from the first time up to before the second; the others are their neighbours."""
    import pandas as pd

    from src.fusion.confirm import unseen

    drives: dict[str, list[Received]] = defaultdict(list)
    for p in pictures:
        drives[p.message["sequence_id"]].append(p)
    clouds: dict[str, list[Received]] = defaultdict(list)
    for s in scans:
        clouds[s.message["sequence_id"]].append(s)
    times = {}
    for sequence, found in clouds.items():
        found.sort(key=lambda s: s.message["timestamp"])
        times[sequence] = [s.message["timestamp"] for s in found]
    camera, rows = rig.to_camera(), []
    for sequence, sent in drives.items():
        boxes = [_boxes(p.message, rig, cfg.decision_threshold) for p in sent]
        numbers = [_number(p.message) for p in sent]
        for i, p in enumerate(sent):
            if within and not within[0] <= p.at < within[1]:
                continue
            broken = None
            if 0 < i < len(sent) - 1 and numbers[i] is not None and (numbers[i - 1], numbers[i + 1]) == (numbers[i] - 1, numbers[i] + 1):
                broken = broken_tracks(boxes[i - 1], boxes[i], boxes[i + 1], cfg.min_overlap)
            moment = p.message["timestamp"]
            # a drive that is played again has the same sensor times: then the scan that came at the same time
            known = times.get(sequence, [])
            near = slice(bisect.bisect_left(known, moment - SAME_MOMENT_S), bisect.bisect_right(known, moment + SAME_MOMENT_S))
            scan = min((s for s in clouds[sequence][near] if abs(s.at - p.at) <= SAME_RUN_S), key=lambda s: (abs(s.message["timestamp"] - moment), abs(s.at - p.at)), default=None)
            alone = None if scan is None else len(unseen(_objects(scan.message, rig), boxes[i], camera, cfg.min_lidar, cfg.min_overlap))
            rows.append((sequence, p.message["frame_id"], p.at, [d["confidence"] for d in p.message["detections"]], broken, alone))
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    return table.astype({"received": "float64", "broken": "Int64", "unseen": "Int64"})


def key_of(day: str) -> str:
    return f"{PREFIX}/dt={day}/signals.parquet"


def store_signals(store: ObjectStore, day: str, table: pd.DataFrame) -> str:
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    store.put(key_of(day), buffer.getvalue())
    return key_of(day)


def load(store: ObjectStore, day: str) -> pd.DataFrame | None:
    """The rows of a day, None if nobody collected them."""
    import pandas as pd

    return pd.read_parquet(io.BytesIO(store.get(key_of(day)))) if key_of(day) in store.list(f"{PREFIX}/dt={day}/") else None


def merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Two readings of the same day. The newer one counts, but what only the older one knows stays: Kafka has deleted some
    messages since then, and the last picture of a reading does not know yet what follows it."""
    key = ["sequence_id", "frame_id", "received"]
    new = new.drop_duplicates(key, keep="last")
    if old is None or old.empty:
        return new.reset_index(drop=True)
    both = new.set_index(key).combine_first(old.drop_duplicates(key, keep="last").set_index(key)).reset_index()
    return both[list(COLUMNS)].astype({"broken": "Int64", "unseen": "Int64"})


def attach(logs: pd.DataFrame, table: pd.DataFrame | None) -> pd.DataFrame:
    """The logs with the columns of ``signals``. A picture that was sent in several runs gets the result of its own run."""
    import pandas as pd

    if table is None or table.empty or logs.empty:
        return logs
    names = ["confidences", "broken", "unseen"]
    left = logs.assign(_row=range(len(logs)), _at=logs["timestamp"].astype("float64")).sort_values("_at")
    right = table.rename(columns={"received": "_at"}).sort_values("_at")
    joined = pd.merge_asof(left, right, on="_at", by=["sequence_id", "frame_id"], direction="nearest", tolerance=SAME_REQUEST_S)
    joined = joined.sort_values("_row").drop(columns=["_row", "_at"]).set_axis(logs.index)
    for name in names[1:]:
        joined[name] = joined[name].astype("Float64").astype("float64")
    joined["confidences"] = [list(c) if hasattr(c, "__len__") else None for c in joined["confidences"]]
    return joined
