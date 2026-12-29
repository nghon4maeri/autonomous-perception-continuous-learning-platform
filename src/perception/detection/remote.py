"""The camera detector with its model on KServe, for the programs that have no model of their own."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.common.types import Detection
from src.perception.detection.inference_publisher import InferencePublisher
from src.platform.serving.kserve import KServeSession


class _NoPublish:
    """InferencePublisher needs a producer, but here only its detections are used."""

    def __getattr__(self, name: str) -> object:
        raise RuntimeError(f"this detector must not publish (called {name})")


def build_remote_predictor(url: str, imgsz: int = 640) -> tuple[Callable[[np.ndarray], list[Detection]], KServeSession]:
    """``(predict(img_bgr) -> list[Detection], session)`` with the model on KServe. Threads may share it."""
    session = KServeSession(url)
    publisher = InferencePublisher(onnx_path=url, producer=_NoPublish(), imgsz=imgsz, session=session)
    return lambda img: publisher.infer(None, img), session
