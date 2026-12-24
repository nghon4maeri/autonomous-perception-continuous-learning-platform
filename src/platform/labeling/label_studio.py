"""Label Studio files for the review of hard frames: tasks to import, and the export with the reviewed boxes.

Only files, no server access: a person imports the tasks, draws the boxes and exports the project as "JSON"
(not "JSON-MIN"). Label Studio gives box coordinates in percent of the picture, from its top left corner.
Format: https://labelstud.io/guide/export.html
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from xml.sax.saxutils import quoteattr

FROM_NAME, TO_NAME = "label", "image"
TOLERANCE = 0.5  # percent; a box drawn at the border may stick out by a rounding error


@dataclass(frozen=True)
class Box:
    """Pixels: x to the right, y down, origin in the top left corner of the picture."""

    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float


def labeling_config(labels: Sequence[str]) -> str:
    """The labeling interface of the project. The tasks and the export refer to its names."""
    options = "\n".join(f"    <Label value={quoteattr(name)}/>" for name in labels)
    return (
        f'<View>\n  <Image name="{TO_NAME}" value="$image" zoom="true"/>\n'
        f'  <RectangleLabels name="{FROM_NAME}" toName="{TO_NAME}" canRotate="false">\n{options}\n'
        "  </RectangleLabels>\n</View>\n"
    )


def task(ref: str, manifest_sha256: str, image_url: str, size: tuple[int, int]) -> dict[str, Any]:
    """One picture to label, without suggested boxes: those of the deployed model would only confirm its mistakes."""
    return {"data": {"image": image_url, "ref": ref, "manifest_sha256": manifest_sha256,
                     "width": size[0], "height": size[1]}}


def _box(item: Mapping[str, Any], size: tuple[int, int], labels: Sequence[str], ref: str) -> Box:
    if (item.get("type"), item.get("from_name"), item.get("to_name")) != ("rectanglelabels", FROM_NAME, TO_NAME):
        raise ValueError(f"{ref}: expected a labelled rectangle, got {item.get('type')!r}")
    if item.get("origin") == "prediction":  # Label Studio can turn predictions into annotations without a person
        raise ValueError(f"{ref}: a box was taken over from a model unchanged; a person has to draw it")
    if (item["original_width"], item["original_height"]) != size:
        raise ValueError(f"{ref}: labelled on a picture of {item['original_width']}x{item['original_height']}, "
                         f"but the picture has {size[0]}x{size[1]}")
    v = item["value"]
    if v.get("rotation") or item.get("image_rotation"):
        raise ValueError(f"{ref}: rotated boxes or pictures are not supported")
    names = v["rectanglelabels"]
    if len(names) != 1 or names[0] not in labels:
        raise ValueError(f"{ref}: a box needs exactly one label of {tuple(labels)}, got {names}")
    if any(isinstance(v[k], bool) or not math.isfinite(v[k]) for k in ("x", "y", "width", "height")):
        raise ValueError(f"{ref}: a box has coordinates that are not numbers")
    left, top, right, bottom = v["x"], v["y"], v["x"] + v["width"], v["y"] + v["height"]
    inside = min(left, top) >= -TOLERANCE and max(right, bottom) <= 100 + TOLERANCE
    x0, y0, x1, y1 = (min(max(p, 0.0), 100.0) / 100 for p in (left, top, right, bottom))
    if not inside or x0 >= x1 or y0 >= y1:
        raise ValueError(f"{ref}: box {left, top, right, bottom} percent is empty or outside the picture")
    return Box(names[0], x0 * size[0], y0 * size[1], x1 * size[0], y1 * size[1])


def read_reviewed(
    export: Sequence[Mapping[str, Any]], manifest_sha256: str, sizes: Mapping[str, tuple[int, int]],
    labels: Sequence[str],
) -> tuple[dict[str, list[Box]], list[str]]:
    """-> (frame -> boxes of the reviewer, frames without a review).

    ``sizes``: every frame of the manifest and its picture size. An empty list of boxes is a review too: the person has
    submitted the picture without objects. Skipped tasks count as not reviewed. Anything ambiguous is an error. Boxes in
    ``predictions`` are never read: they are of a model.
    """  # fmt: skip
    if not isinstance(export, list):
        raise ValueError("the export is not a list of tasks")
    reviewed: dict[str, list[Box]] = {}
    seen: set[str] = set()
    for t in export:
        data = t.get("data", {})
        ref = data.get("ref")
        if data.get("manifest_sha256") != manifest_sha256 or ref not in sizes:
            raise ValueError(f"task {t.get('id')} ({ref}) does not belong to manifest {manifest_sha256[:12]}")
        if ref in seen:
            raise ValueError(f"{ref} is in the export twice")
        seen.add(ref)
        if "annotations" not in t:
            raise ValueError(f"{ref}: no field 'annotations'; export the project as JSON, not as JSON-MIN")
        done = [a for a in t["annotations"] if not a.get("was_cancelled")]
        if len(done) > 1:
            raise ValueError(f"{ref} has {len(done)} submitted annotations; keep one of them in Label Studio")
        if not done:
            continue
        if done[0].get("completed_by") is None:
            raise ValueError(f"{ref}: the annotation names no reviewer")
        reviewed[ref] = [_box(item, sizes[ref], labels, ref) for item in done[0]["result"]]
    return reviewed, sorted(set(sizes) - set(reviewed))
