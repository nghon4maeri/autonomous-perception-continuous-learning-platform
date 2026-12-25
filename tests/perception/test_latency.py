"""Time per frame, from the encoded image to the boxes (fake network, no GPU)."""

import cv2
import mlflow
import numpy as np
import pytest

from src.perception.detection import inference_publisher, latency
from tests.helpers import FakeOnnxSession


@pytest.fixture
def images(tmp_path):
    """Ten images, each with its own gray value."""
    paths = [tmp_path / f"{i}.png" for i in range(10)]
    for i, path in enumerate(paths):
        cv2.imwrite(str(path), np.full((40, 120, 3), 20 * i, np.uint8))
    return paths


class Session(FakeOnnxSession):
    def __init__(self):
        super().__init__(lambda _i: [(320.0, 320.0, 100.0, 80.0, 0, 0.9)])
        self.seen = []

    def run(self, outputs, inputs):
        (blob,) = inputs.values()
        assert blob.shape == (1, 3, 64, 64) and blob.dtype == np.float32
        self.seen.append(round(float(blob[0, 0, 32, 32]) * 255 / 20))  # which image it is
        return super().run(outputs, inputs)


def test_passes_cover_all_images(images):
    session = Session()
    samples = latency.time_frames(session, images, 64, warmup=5, runs=15)
    assert len(samples) == 15 and min(samples) > 0
    assert session.seen == sorted(session.seen) and set(session.seen) == set(range(10))


def test_decode_and_boxes_are_timed_but_reading_and_warmup_are_not(images, monkeypatch):
    clock, order = iter([0, 9, 9, 10, 10, 12]), []  # seconds: a slow warmup pass, then 1 and 2
    monkeypatch.setattr(latency.time, "perf_counter", lambda: order.append("clock") or next(clock))
    publisher = "src.perception.detection.inference_publisher.InferencePublisher.infer"
    monkeypatch.setattr(publisher, lambda self, frame, img: order.append("infer"))
    decode, read = cv2.imdecode, type(images[0]).read_bytes
    monkeypatch.setattr(cv2, "imdecode", lambda *a: order.append("decode") or decode(*a))
    monkeypatch.setattr(type(images[0]), "read_bytes", lambda self: order.append("read") or read(self))
    assert latency.time_frames(None, images, 64, warmup=1, runs=2) == [1000, 2000]
    assert order == ["read", "clock", "decode", "infer", "clock"] * 3


def test_result_goes_to_the_active_run(tmp_path, images, monkeypatch):
    monkeypatch.setattr(latency.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(latency.torch.cuda, "get_device_name", lambda _i: "gpu")
    monkeypatch.setattr(latency, "TorchSession", lambda weights: ("session of", weights.name))
    seen = []
    monkeypatch.setattr(latency, "time_frames", lambda *a: seen.append(a) or [float(i) for i in range(1, 101)])
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    exp = mlflow.create_experiment("e", artifact_location=(tmp_path / "art").as_uri())
    with mlflow.start_run(experiment_id=exp) as run:
        latency.log_latency(tmp_path / "best.pt", images, 64)
    data = mlflow.get_run(run.info.run_id).data
    assert data.metrics["latency_p99_ms"] == pytest.approx(99.01) and data.metrics["latency_max_ms"] == 100
    assert data.params == {"latency_protocol": latency.PROTOCOL, "latency_gpu": "gpu", "latency_imgsz": "64"}
    assert seen == [(("session of", "best.pt"), images, 64)]
    assert len(mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/latency.json")["samples_ms"]) == 100


def test_protocol_names_the_thresholds_in_use():
    """A run with other thresholds must not count as the same measurement."""
    assert f"(conf {inference_publisher._CONF_THRESHOLD}, iou {inference_publisher._IOU_THRESHOLD})" in latency.PROTOCOL


def test_cpu_is_refused(images, monkeypatch):
    monkeypatch.setattr(latency.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        latency.log_latency(images[0], images, 64)
