"""ONNX Runtime inference + Kafka publisher for 2D detection results.

Publishes to topic: apcl.inference.results. The payload is built by
``src.platform.ingestion.schemas.build_inference_message`` and validated against
``schemas/kafka/apcl.inference.results.schema.json`` by the producer
(``bbox_2d`` = [x1, y1, x2, y2] absolute pixels, image plane).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from datasets.adapters.schema import SensorFrame
from datasets.adapters.uri import uri_to_local_path
from src.common.image import letterbox, letterbox_params  # re-exported for existing callers
from src.common.types import Detection, TrackedObject
from src.perception.detection.data_adapter import YOLO_CLASSES  # single source of the default list
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import MessageSchemaError, build_inference_message

logger = logging.getLogger(__name__)

# NMS confidence and IoU thresholds
_CONF_THRESHOLD = 0.25
_IOU_THRESHOLD = 0.45


def _output_layout(shape: Sequence[Any]) -> tuple[int, int]:
    """Resolve a YOLOv8/11 detect output shape to ``(channels_axis, nc)``.

    Accepts ``(1, 4+nc, N)`` (axis 1) and ``(1, N, 4+nc)`` (axis 2). As in ``_postprocess``,
    the smaller of the two dims is ``4+nc``. Used by both the class-count check and the
    postprocess transpose so they cannot disagree. Raises ValueError("unsupported output
    layout") for anything else, e.g. an end-to-end/NMS export ``(1, 300, 6)``.
    """
    dims = list(shape)
    if len(dims) != 3 or dims[0] != 1 or not all(isinstance(d, Integral) for d in dims):
        raise ValueError(f"unsupported output layout {dims}: expected (1, 4+nc, N) or (1, N, 4+nc)")
    axis = 1 if dims[1] < dims[2] else 2
    channels = int(dims[axis])
    if channels <= 4 or (axis == 2 and channels == 6):
        # axis 2 with 6 channels = (x1, y1, x2, y2, conf, cls) rows of an end-to-end export
        raise ValueError(
            f"unsupported output layout {dims}: expected raw (1, 4+nc, N) or (1, N, 4+nc) "
            "predictions (end-to-end/NMS exports are not supported)"
        )
    return axis, channels - 4


@dataclass
class InferencePublisher:
    """Runs ONNX inference on SensorFrame objects and publishes results to Kafka.

    Args:
        onnx_path:   Path to the exported ONNX model.
        producer:    SensorProducer instance (from src.platform.ingestion).
        imgsz:       Input resolution used during export (must match).
        conf:        Confidence threshold for filtering detections.
        model:       Model name reported in every message.
        model_version: Model version reported in every message.
        class_names: Class id -> name list. Defaults to ``data_adapter.YOLO_CLASSES``. Its length
                     must equal the model's ``nc`` (checked when the ONNX session is ready).
        threads:     CPU threads of the model. Default: one per core of the machine, which is far too many in a
                     container that may use only a few of them (yolo11n with 2 CPUs of 24: about 550 ms instead of 41).
    """

    onnx_path: str | Path
    producer: SensorProducer
    imgsz: int | tuple[int, int] = 640  # square, or (height, width)
    conf: float = _CONF_THRESHOLD
    model: str = "yolov8n"
    model_version: str = "unversioned"
    class_names: Sequence[str] | None = None
    threads: int | None = None
    session: Any = None  # instead of loading onnx_path, e.g. src/platform/serving/kserve.py
    _sess: Any = field(init=False, default=None)
    _input_name: str = field(init=False, default="")
    _declared_checked: bool = field(init=False, default=False)
    _classes_checked: bool = field(init=False, default=False)  # a real output shape was checked

    def __post_init__(self) -> None:
        self.class_names = list(YOLO_CLASSES if self.class_names is None else self.class_names)
        if self.session is not None:  # its output is checked with the first picture
            self._sess, self._input_name, self._declared_checked = self.session, self.session.get_inputs()[0].name, True

    def _verify_nc(self, shape: Sequence[Any], where: str) -> None:
        _axis, nc = _output_layout(shape)
        if nc != len(self.class_names):
            raise ValueError(
                f"Model {where} output shape {list(shape)} implies nc={nc} classes, but class_names "
                f"has {len(self.class_names)} entries ({list(self.class_names)})"
            )

    def _check_declared_shape(self) -> None:
        """Check nc from the session's declared output shape, when it is fully static.

        A dynamic/unknown shape is skipped with a WARNING; the first real ``run()`` output is
        then checked in ``_check_actual_shape`` instead.
        """
        get_outputs = getattr(self._sess, "get_outputs", None)
        try:
            shape = list(get_outputs()[0].shape) if get_outputs else None
        except (TypeError, IndexError, AttributeError):
            shape = None
        if shape is None or len(shape) != 3 or not all(isinstance(d, Integral) for d in shape[1:]):
            logger.warning(
                "Skipping static class-count check: declared output shape %s is dynamic or "
                "unknown; the first inference output will be checked instead.", shape,
            )
        else:
            self._verify_nc(shape, "declared")
        self._declared_checked = True

    def _check_actual_shape(self, outputs: Sequence[Any]) -> None:
        """Check nc from the first real output; only then is the class check complete."""
        shape = getattr(outputs[0], "shape", None)
        if shape is None:
            raise ValueError("Cannot verify class count: model output has no shape")
        self._verify_nc(tuple(shape), "actual")
        self._classes_checked = True

    def _ensure_session(self) -> None:
        if self._sess is not None:
            if not self._declared_checked:
                self._check_declared_shape()
            return
        import onnxruntime as ort

        installed = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in installed]
        if "CUDAExecutionProvider" in providers:
            ort.preload_dlls()  # finds the CUDA libraries that pip installed
        options = None
        if self.threads is not None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(str(self.onnx_path), options, providers=providers)
        self._input_name = self._sess.get_inputs()[0].name
        logger.info("ONNX session loaded: %s (providers: %s)", self.onnx_path, self._sess.get_providers())
        self._check_declared_shape()

    def load_image(self, frame: SensorFrame) -> np.ndarray | None:
        """Read the frame's camera image (BGR); None, with a warning, if it is unusable."""
        cam = frame.cameras.get("cam2") or next(iter(frame.cameras.values()), None)
        if cam is None:
            logger.warning("Frame %s/%s has no camera data — skipping.", frame.sequence_id, frame.frame_id)
            return None

        # One unusable frame must not abort the sequence: warn and skip (URI policy, ADR-014).
        if "#" in cam.image_uri:
            logger.warning("Container image URIs are not supported yet (frame %s/%s): %s",
                           frame.sequence_id, frame.frame_id, cam.image_uri)
            return None
        try:
            img_path = uri_to_local_path(cam.image_uri)  # file:// -> local Path
        except ValueError as exc:
            logger.warning("Skipping frame %s/%s: %s", frame.sequence_id, frame.frame_id, exc)
            return None
        import cv2

        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning("Cannot read image: %s", img_path)
        return img

    def infer(self, frame: SensorFrame, img: np.ndarray) -> list[Detection]:
        """Run the model on an already loaded BGR image. Does NOT publish."""
        self._ensure_session()
        orig_h, orig_w = img.shape[:2]
        blob = self._preprocess(img)
        outputs = self._sess.run(None, {self._input_name: blob})
        if not self._classes_checked:
            self._check_actual_shape(outputs)
        return self._postprocess(outputs, orig_w, orig_h)

    def publish(
        self,
        frame: SensorFrame,
        detections: Sequence[Detection],
        tracks: Sequence[TrackedObject] | None = None,
    ) -> None:
        """Publish one apcl.inference.results message; ``tracks`` add a string ``tracking_id``."""
        payload = build_inference_message(
            sequence_id=frame.sequence_id,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            model=self.model,
            model_version=self.model_version,
            detections=detections,
            tracks=tracks,
        )
        try:
            self.producer.publish_inference_result(frame.sequence_id, frame.frame_id, payload)
        except MessageSchemaError as exc:
            logger.warning(
                "Inference message for %s/%s failed schema validation, dead-lettered: %s",
                frame.sequence_id, frame.frame_id, exc,
            )
            self.producer.publish_dlq(TOPICS["inference"], payload, str(exc))
        logger.debug("Published %d detections for %s/%s", len(detections), frame.sequence_id, frame.frame_id)

    def process_frame(self, frame: SensorFrame) -> list[Detection]:
        """No-tracker path: load image, infer, publish detections (no ``tracking_id``).

        With a tracker use ``TrackManager``, which calls ``infer`` -> tracker -> ``publish``
        once so that the message carries ``tracking_id``.
        """
        self._ensure_session()
        img = self.load_image(frame)
        if img is None:
            return []
        detections = self.infer(frame, img)
        self.publish(frame, detections)
        return detections

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Letterbox (aspect kept, gray 114 pad), BGR→RGB, normalize, HWC→NCHW."""
        import cv2
        padded, _scale, _pad = letterbox(img, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        return np.expand_dims(normalized.transpose(2, 0, 1), axis=0)  # (1, 3, H, W)

    def _postprocess(self, outputs: list, orig_w: int, orig_h: int) -> list[Detection]:
        """Parse YOLOv8 ONNX output: shape (1, 7, N) → detections."""
        # YOLOv8 ONNX output shape: (batch, 4+nc+1, num_anchors)
        # or after simplification: (batch, num_anchors, 4+nc)
        raw = outputs[0]
        axis, _nc = _output_layout(raw.shape)
        if axis == 1:
            # (1, 4+nc, N) → (1, N, 4+nc)
            raw = raw.transpose(0, 2, 1)

        # Vectorised over all anchors (the old per-anchor Python loop cost ~13 ms for 8400
        # anchors on CPU, profiled 2026-12-19). Same float32 arithmetic and order as that loop,
        # so the output is identical; only the survivors of the confidence filter become objects.
        preds = raw[0]
        scores = preds[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        keep = (confs >= self.conf) & (cls_ids < len(self.class_names))
        if not keep.any():
            return []
        preds, cls_ids, confs = preds[keep], cls_ids[keep], confs[keep]

        # Undo the letterbox: subtract the padding, divide by the scale, clip to the image.
        scale, pad_x, pad_y, _, _ = letterbox_params(orig_w, orig_h, self.imgsz)
        x_c, y_c, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((x_c - w / 2 - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip((y_c - h / 2 - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip((x_c + w / 2 - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip((y_c + h / 2 - pad_y) / scale, 0.0, float(orig_h))
        valid = (x2 > x1) & (y2 > y1)  # drop boxes lying entirely in the padding

        detections = [
            Detection(
                class_id=int(c),
                class_name=self.class_names[int(c)],
                confidence=float(s),
                bbox=(float(a), float(b), float(cc), float(d)),
            )
            for c, s, a, b, cc, d in zip(
                cls_ids[valid], confs[valid], x1[valid], y1[valid], x2[valid], y2[valid],
                strict=True,
            )
        ]
        return self._nms(detections)

    def _nms(self, detections: list[Detection]) -> list[Detection]:
        """Simple class-wise greedy NMS."""
        if not detections:
            return []

        result = []
        for cls_id in range(len(self.class_names)):
            cls_dets = [d for d in detections if d.class_id == cls_id]
            cls_dets.sort(key=lambda d: d.confidence, reverse=True)
            kept = []
            while cls_dets:
                best = cls_dets.pop(0)
                kept.append(best)
                cls_dets = [d for d in cls_dets if self._iou(best.bbox, d.bbox) < _IOU_THRESHOLD]
            result.extend(kept)
        return result

    @staticmethod
    def _iou(a: Sequence[float], b: Sequence[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter + 1e-9)
