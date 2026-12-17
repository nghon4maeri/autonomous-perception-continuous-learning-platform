"""Tests for ModelExporter — no live ONNX model needed."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.perception.detection.exporter import LatencyStats, ModelExporter


class TestLatencyStats:
    def test_as_dict_contains_required_keys(self):
        stats = LatencyStats(
            p50_ms=10.0, p95_ms=15.0, p99_ms=20.0, mean_ms=11.0,
            fps_p50=100.0, device="cpu", warmup_runs=3, benchmark_runs=100,
        )
        d = stats.as_dict()
        for key in ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "fps_p50", "device"):
            assert key in d

    def test_fps_p50_matches_p50(self):
        stats = LatencyStats(
            p50_ms=20.0, p95_ms=25.0, p99_ms=30.0, mean_ms=21.0,
            fps_p50=50.0, device="cpu", warmup_runs=3, benchmark_runs=100,
        )
        assert abs(stats.fps_p50 - 50.0) < 1e-6


class TestModelExporterBenchmark:
    """Test _benchmark_onnx in isolation with a mock ONNX session."""

    def _make_mock_sess(self, latency_ms: float = 10.0):
        import time

        sess = MagicMock()
        sess.get_inputs.return_value = [MagicMock(name="images")]
        sess.get_inputs.return_value[0].name = "images"

        def fake_run(*args, **kwargs):
            time.sleep(latency_ms / 1000.0)
            return [np.zeros((1, 7, 100), dtype=np.float32)]

        sess.run.side_effect = fake_run
        return sess

    @patch("src.perception.detection.exporter.torch")
    @patch("src.perception.detection.exporter.ort", create=True)
    def test_benchmark_returns_latency_stats(self, mock_ort, mock_torch, tmp_path):
        mock_torch.cuda.is_available.return_value = False
        mock_ort.InferenceSession.return_value = self._make_mock_sess(latency_ms=5.0)

        exporter = ModelExporter(warmup_runs=2, benchmark_runs=10, imgsz=320)

        # Patch the import inside _benchmark_onnx
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            stats = exporter._benchmark_onnx(tmp_path / "model.onnx")

        assert isinstance(stats, LatencyStats)
        assert stats.p50_ms > 0
        assert stats.p95_ms >= stats.p50_ms
        assert stats.p99_ms >= stats.p95_ms
        assert stats.fps_p50 > 0
        assert stats.device == "cpu"
        assert stats.warmup_runs == 2
        assert stats.benchmark_runs == 10

    @patch("src.perception.detection.exporter.torch")
    @patch("src.perception.detection.exporter.ort", create=True)
    def test_low_fps_logged_as_warning(self, mock_ort, mock_torch, tmp_path, caplog):
        import logging
        mock_torch.cuda.is_available.return_value = False
        # Simulate ~200ms latency → ~5 FPS (below 10 FPS threshold)
        mock_ort.InferenceSession.return_value = self._make_mock_sess(latency_ms=200.0)

        exporter = ModelExporter(warmup_runs=1, benchmark_runs=3, imgsz=320)
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            with caplog.at_level(logging.WARNING, logger="src.perception.detection.exporter"):
                stats = exporter._benchmark_onnx(tmp_path / "model.onnx")

        # FPS warning should be triggered if fps_p50 < 10
        if stats.fps_p50 < 10.0:
            assert any("FPS" in r.message or "below" in r.message for r in caplog.records)


class TestInferencePublisherNMS:
    """Test NMS logic without loading an actual ONNX model."""

    def _make_publisher(self):
        from src.perception.detection.inference_publisher import InferencePublisher
        prod = MagicMock()
        return InferencePublisher(onnx_path="/tmp/fake.onnx", producer=prod)

    def test_nms_removes_duplicate_overlapping(self):
        from src.perception.detection.inference_publisher import Detection
        pub = self._make_publisher()

        dets = [
            Detection(0, "Car", 0.9, [100, 50, 300, 200]),
            Detection(0, "Car", 0.5, [105, 55, 295, 195]),  # highly overlapping, lower conf
            Detection(1, "Pedestrian", 0.8, [400, 100, 500, 300]),
        ]
        result = pub._nms(dets)
        car_dets = [d for d in result if d.class_id == 0]
        ped_dets = [d for d in result if d.class_id == 1]
        assert len(car_dets) == 1
        assert car_dets[0].confidence == 0.9
        assert len(ped_dets) == 1

    def test_nms_keeps_non_overlapping(self):
        from src.perception.detection.inference_publisher import Detection
        pub = self._make_publisher()

        dets = [
            Detection(0, "Car", 0.9, [0, 0, 100, 100]),
            Detection(0, "Car", 0.8, [500, 300, 700, 500]),  # no overlap
        ]
        result = pub._nms(dets)
        assert len(result) == 2

    def test_iou_identical_boxes(self):
        from src.perception.detection.inference_publisher import InferencePublisher
        iou = InferencePublisher._iou([0, 0, 100, 100], [0, 0, 100, 100])
        assert abs(iou - 1.0) < 1e-6

    def test_iou_non_overlapping(self):
        from src.perception.detection.inference_publisher import InferencePublisher
        iou = InferencePublisher._iou([0, 0, 50, 50], [100, 100, 200, 200])
        assert iou == 0.0

    def test_iou_partial_overlap(self):
        from src.perception.detection.inference_publisher import InferencePublisher
        iou = InferencePublisher._iou([0, 0, 100, 100], [50, 50, 150, 150])
        # intersection = 50x50 = 2500, union = 10000+10000-2500 = 17500
        expected = 2500 / 17500
        assert abs(iou - expected) < 1e-4
