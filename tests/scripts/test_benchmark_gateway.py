"""Task 3.3: scripts/benchmark_gateway.py (gateway end-to-end latency, sequential requests)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_gateway.py"


def _load():
    spec = importlib.util.spec_from_file_location("benchmark_gateway_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _images(tmp_path, n):
    paths = []
    for i in range(n):
        p = tmp_path / f"{i:06d}.png"
        p.write_bytes(b"x")
        paths.append(p)
    return paths


def test_collect_skips_warmup_and_cycles_images(tmp_path):
    mod = _load()
    seen = []

    def post(path, frame_id):
        seen.append(frame_id)
        return 200, {"latency_ms": 2.0}

    res = mod.collect(post, _images(tmp_path, 3), warmup=2, runs=5)
    assert len(seen) == 7
    assert len(res.client_ms) == 5 and res.server_ms == [2.0] * 5 and res.errors == 0
    assert len(set(seen)) == 7  # every request has a unique frame id even when images repeat


def test_collect_counts_errors_and_excludes_them(tmp_path):
    mod = _load()
    codes = iter([200, 500, 200, 0])

    def post(path, frame_id):
        code = next(codes)
        return code, ({"latency_ms": 1.0} if code == 200 else {})

    res = mod.collect(post, _images(tmp_path, 2), warmup=0, runs=4)
    assert res.errors == 2 and len(res.server_ms) == 2 and len(res.client_ms) == 2


def test_list_images_sorted_and_png_only(tmp_path):
    mod = _load()
    for name in ["000002.png", "000000.png", "notes.txt", "000001.png"]:
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in mod.list_images(tmp_path)] == ["000000.png", "000001.png", "000002.png"]


def test_cli_requires_mlflow_uri(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    rc = _load().main(["--images", str(tmp_path), "--onnx", str(tmp_path / "m.onnx"),
                       "--detector-run-id", "0" * 32])
    assert rc == 2


@pytest.mark.parametrize("bad", ["", "abc"])
def test_cli_rejects_bad_run_id(tmp_path, bad):
    rc = _load().main(["--images", str(tmp_path), "--onnx", str(tmp_path / "m.onnx"),
                       "--detector-run-id", bad, "--mlflow-uri", "sqlite:///x.db"])
    assert rc == 2


def test_http_post_sends_the_configured_token(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.delenv("APCL_GATEWAY_TOKEN_FILE", raising=False)
    monkeypatch.setenv("APCL_GATEWAY_TOKEN", "a-test-token-0123456789")
    seen = []

    def urlopen(req, timeout):
        seen.append(req.get_header("Authorization"))
        raise OSError("not sent")

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    assert mod.http_post("http://gw", "s")(_images(tmp_path, 1)[0], "f") == (0, {})
    assert seen == ["Bearer a-test-token-0123456789"]
