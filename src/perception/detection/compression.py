"""Smaller versions of a trained detector (ONNX in 32 or 8 bits, any picture size), and their accuracy.

Every version gets its own score, with the same code for all of them: a compressed model does not inherit the score of
the model it was made from. The score is close to the one of the Ultralytics validation but not the same (one fixed
picture size instead of one per batch), so compare it only with other scores of this module.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from src.common.image import letterbox

SCORE_CONF, SCORE_IOU, MAX_DET = 0.001, 0.7, 300
IOUS = np.linspace(0.5, 0.95, 10)
PROTOCOL = f"COCO-style AP at IoU 0.5 and 0.5:0.95, conf {SCORE_CONF}, NMS IoU {SCORE_IOU}, {MAX_DET} boxes, fixed picture size"
Size = tuple[int, int]  # height, width
Run = Callable[[np.ndarray], np.ndarray]


def network_input(picture: Path, size: Size) -> np.ndarray:
    """(1, 3, height, width), RGB, 0 to 1"""
    import cv2

    img = cv2.imread(str(picture))
    if img is None:
        raise ValueError(f"cannot read the picture {picture.name}")
    canvas, _, _ = letterbox(img, size)
    return np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255


def export_onnx(weights: Path, size: Size, out: Path) -> Path:
    from ultralytics import YOLO

    made = YOLO(str(weights)).export(format="onnx", imgsz=size, opset=17, dynamic=False, simplify=False, device="cpu")
    shutil.move(made, out)
    return out


def quantize(onnx_path: Path, pictures: Sequence[Path], size: Size, out: Path) -> Path:
    """8-bit version. ``pictures`` set the value ranges: use training pictures, never the ones that are scored.

    The last layers, which turn the output of the network into boxes and scores, stay in 32 bits: boxes (hundreds of
    pixels) and scores (0 to 1) share a tensor there, and 8 bits would round every score to 0.
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, name: str) -> None:
            self._feeds: Iterator[dict[str, np.ndarray]] = ({name: network_input(p, size)} for p in pictures)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._feeds, None)

    prepared = out.with_suffix(".prepared.onnx")
    quant_pre_process(str(onnx_path), str(prepared))
    graph = onnx.load(str(prepared)).graph
    last = max(int(n.name.split("/model.")[1].split("/")[0]) for n in graph.node if "/model." in n.name)
    head = [n.name for n in graph.node if f"/model.{last}/" in n.name and (n.op_type != "Conv" or "/dfl/" in n.name)]
    quantize_static(
        str(prepared), str(out), Reader(graph.input[0].name), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=head,
    )
    prepared.unlink()
    return out


class OnnxCpu:
    """ONNX model on the CPU. ``run`` has the form that ``time_frames`` expects of a session."""

    def __init__(self, path: Path, threads: int) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._name = self._session.get_inputs()[0].name

    def run(self, _outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        (blob,) = inputs.values()
        return self._session.run(None, {self._name: blob})


def match(boxes: np.ndarray, classes: np.ndarray, gt_boxes: np.ndarray, gt_classes: np.ndarray) -> np.ndarray:
    """(detections, IoU limits): does the detection match a labelled box of its class?

    ``boxes`` by falling confidence, as NMS returns them: each takes the best labelled box that is still free, as in
    COCO and Ultralytics.
    """
    import torch
    from ultralytics.utils.metrics import box_iou

    correct = np.zeros((len(boxes), len(IOUS)), bool)
    if not len(boxes) or not len(gt_boxes):
        return correct
    iou = box_iou(torch.from_numpy(gt_boxes).float(), torch.from_numpy(boxes).float()).numpy()
    iou = iou * (gt_classes[:, None] == classes)
    taken, limits = np.zeros((len(gt_boxes), len(IOUS)), bool), np.arange(len(IOUS))
    for d in np.flatnonzero((iou >= IOUS[0]).any(axis=0)):
        free = np.where(taken, 0, iou[:, d, None])
        best = free.argmax(axis=0)
        correct[d] = free[best, limits] >= IOUS
        taken[best, limits] |= correct[d]
    return correct


def _score_part(run: Run, pictures: Sequence[Path], labels: Path, size: Size) -> list[np.ndarray]:
    import torch
    from ultralytics.utils.nms import non_max_suppression

    parts: list[tuple[np.ndarray, ...]] = []
    for picture in pictures:
        blob = network_input(picture, size)
        found = non_max_suppression(
            torch.from_numpy(run(blob)), SCORE_CONF, SCORE_IOU, max_det=MAX_DET, multi_label=True
        )[0].numpy()
        gt = _labels(labels / f"{picture.stem}.txt", picture, size)
        parts.append((match(found[:, :4], found[:, 5], gt[:, 1:], gt[:, 0]), found[:, 4], found[:, 5], gt[:, 0]))
    return [np.concatenate(column) for column in zip(*parts, strict=True)]


def _labels(path: Path, picture: Path, size: Size) -> np.ndarray:
    """(n, 5): class and corners in pixels of the network input"""
    import cv2

    from src.common.image import letterbox_params

    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]  # a missing file is an error
    if not rows:
        return np.zeros((0, 5))
    c, x, y, w, h = np.array(rows, dtype=float).T
    height, width = cv2.imread(str(picture)).shape[:2]
    _, pad_x, pad_y, new_w, new_h = letterbox_params(width, height, size)
    return np.stack([c, (x - w / 2) * new_w + pad_x, (y - h / 2) * new_h + pad_y,
                     (x + w / 2) * new_w + pad_x, (y + h / 2) * new_h + pad_y], axis=1)


def _score_onnx(job: tuple[Path, Sequence[Path], Path, Size]) -> list[np.ndarray]:
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    path, pictures, labels, size = job
    session = OnnxCpu(path, threads=1)
    return _score_part(lambda blob: session.run(None, {"": blob})[0], pictures, labels, size)


def _processes() -> Any:
    """Processes that start from a clean one with PyTorch loaded: a copy of this process can hang once PyTorch has used
    its threads here, and loading PyTorch in each of them takes too much memory."""
    context = get_context("forkserver")
    context.set_forkserver_preload(["torch", "ultralytics.utils.nms", "ultralytics.utils.metrics", __name__])
    return context


def score(model: Path | Any, pictures: Sequence[Path], labels: Path, size: Size, names: Sequence[str]) -> dict[str, float]:
    """mAP50, mAP50_95 and the AP50 of each class. ``model``: an ONNX file (scored on the CPU, the pictures shared out
    over processes) or a session with ``run`` (scored one picture after the other)."""
    from ultralytics.utils.metrics import ap_per_class

    if isinstance(model, Path):
        n = min(16, max(1, (os.cpu_count() or 1) - 4), len(pictures))
        with ProcessPoolExecutor(n, mp_context=_processes()) as pool:  # unlike Pool, it reports a killed process
            parts = list(pool.map(_score_onnx, [(model, pictures[i::n], labels, size) for i in range(n)]))
        columns = [np.concatenate(column) for column in zip(*parts, strict=True)]
    else:
        columns = _score_part(lambda blob: model.run(None, {"": blob})[0], pictures, labels, size)
    result = ap_per_class(*columns)
    ap, classes = result[5], result[6]
    per_class = {f"AP50_{names[int(c)]}": float(a[0]) for c, a in zip(classes, ap, strict=True)}
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), **per_class}
