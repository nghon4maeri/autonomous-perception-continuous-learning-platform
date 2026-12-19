"""Task 3.8: in-cluster KServe v2 load generator and the ISVC benchmark orchestration (no cluster)."""

from __future__ import annotations

import json

import pytest

from scripts import benchmark_isvc as bench
from scripts import isvc_loadgen as lg


def test_build_request_binary_tensor_layout():
    payload = b"\x00" * 16
    body, headers = lg.build_request("images", [1, 2, 2, 1], "output0", payload)
    n = int(headers["Inference-Header-Content-Length"])
    meta = json.loads(body[:n])
    assert body[n:] == payload
    assert meta["inputs"][0] == {
        "name": "images",
        "shape": [1, 2, 2, 1],
        "datatype": "FP32",
        "parameters": {"binary_data_size": 16},
    }
    assert meta["outputs"] == [{"name": "output0", "parameters": {"binary_data": True}}]


def _resp(out_name="output0", size=8, extra=0):
    header = json.dumps(
        {"outputs": [{"name": out_name, "parameters": {"binary_data_size": size}}]}
    ).encode()
    return {"inference-header-content-length": str(len(header))}, header + b"\x01" * (size + extra)


@pytest.mark.parametrize(
    "status,kw,ok",
    [
        (200, {}, True),
        (500, {}, False),
        (200, {"out_name": "other"}, False),
        (200, {"extra": 3}, False),  # truncated / padded binary section
    ],
)
def test_check_response(status, kw, ok):
    hdrs, body = _resp(**kw)
    assert lg.check_response(status, hdrs, body, "output0") is ok


def test_check_response_garbage_is_not_ok():
    assert (
        lg.check_response(200, {"inference-header-content-length": "3"}, b"xyz", "output0") is False
    )


class _FakeClient:
    def __init__(self, results):
        self.results = iter(results)

    def post(self, body, headers, output):
        return next(self.results)


def test_run_latency_excludes_warmup_and_counts_errors():
    lat, ok, err, _ = lg.run_latency(
        _FakeClient([False, True, True, False, True]), [(b"x", {})], "output0", warmup=1, runs=4
    )
    assert (ok, err, len(lat)) == (3, 1, 3)


def test_client_rejects_non_http():
    with pytest.raises(ValueError):
        lg.Client("https://x/v2/models/m/infer", 1.0)


def test_main_rejects_wrong_tensor_size(tmp_path, capsys):
    (tmp_path / "a.bin").write_bytes(b"\x00" * 10)
    assert (
        lg.main(
            [
                "--url",
                "http://x/v2",
                "--inputs",
                str(tmp_path),
                "--mode",
                "latency",
                "--shape",
                "1,2",
            ]
        )
        == 2
    )
    assert "expected 8" in capsys.readouterr().out


def test_loadgen_job_is_locked_down():
    job = bench.loadgen_job("apcl-isvc-loadgen-x", ["--mode", "latency"], 600, cpu="2")
    pod = job["spec"]["template"]["spec"]
    c = pod["containers"][0]
    assert job["spec"]["backoffLimit"] == 0 and job["spec"]["activeDeadlineSeconds"] == 600
    assert pod["automountServiceAccountToken"] is False and pod["restartPolicy"] == "Never"
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert c["resources"]["requests"] == c["resources"]["limits"] == {"cpu": "2", "memory": "256Mi"}
    repo = next(v for v in pod["volumes"] if v["name"] == "repo")
    assert repo["persistentVolumeClaim"] == {"claimName": bench.PVC, "readOnly": True}


def test_helper_pod_runs_as_triton_uid():
    pod = bench.helper_pod_manifest()["spec"]
    assert pod["securityContext"]["runAsUser"] == 1000 and pod["securityContext"]["fsGroup"] == 1000
    assert pod["automountServiceAccountToken"] is False


def test_log_requires_run_id_and_tracking_uri(tmp_path, capsys):
    res = tmp_path / "r.json"
    res.write_text("{}")
    base = ["log", str(res), "--onnx-sha256", "x", "--triton-image", "t", "--sequence-id", "0019"]
    assert bench.main(base + ["--detector-run-id", "nothex", "--mlflow-uri", "sqlite:///x"]) == 2
    assert bench.main(base + ["--detector-run-id", "a" * 32, "--mlflow-uri", ""]) == 2


def test_log_writes_one_run_per_result(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    res = tmp_path / "r.json"
    res.write_text(
        json.dumps(
            {
                "mode": "latency",
                "concurrency": 1,
                "warmup": 1,
                "runs": 3,
                "window_s": 1.0,
                "ok": 3,
                "errors": 0,
                "throughput_rps": 3.0,
                "inputs": 2,
                "inputs_sha256": "ab",
                "latencies_ms": [4.0, 5.0, 6.0],
                "loadgen_cpu": "1",
            }
        )
    )
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    assert (
        bench.main(
            [
                "log",
                str(res),
                "--detector-run-id",
                "a" * 32,
                "--onnx-sha256",
                "x",
                "--triton-image",
                "t",
                "--sequence-id",
                "0019",
                "--mlflow-uri",
                uri,
            ]
        )
        == 0
    )
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[bench.EXPERIMENT])
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["params.deployment"] == "isvc-gpu" and row["metrics.client_p50_ms"] == 5.0
    assert row["tags.source"] == "real"


class _V2Stub:
    """Local v2 server: answers a valid binary response; counts the POSTs it served."""

    def __init__(self, delay_s: float = 0.0):
        import http.server
        import threading

        stub = self
        self.posts = 0

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                stub.posts += 1
                import time as _t

                _t.sleep(delay_s)
                hdrs, body = _resp()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Inference-Header-Content-Length", hdrs["inference-header-content-length"]
                )
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v2/models/m/infer"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_run_throughput_counts_only_the_timed_window():
    stub = _V2Stub(delay_s=0.005)
    try:
        reqs = [lg.build_request("images", [1, 2], "output0", b"\x00" * 8)]
        lat, ok, err, window = lg.run_throughput(
            stub.url, 5.0, reqs, "output0", concurrency=2, warmup_s=0.2, duration_s=0.5
        )
    finally:
        stub.close()
    assert window == 0.5 and err == 0 and ok == len(lat) > 10
    assert stub.posts > ok  # warmup requests were sent but not counted
    assert all(0 < x < 500 for x in lat)


def test_timeout_is_a_failure_and_not_retried():
    stub = _V2Stub(delay_s=0.5)
    try:
        body, hdrs = lg.build_request("images", [1, 2], "output0", b"\x00" * 8)
        assert lg.Client(stub.url, timeout=0.1).post(body, hdrs, "output0") is False
        import time

        time.sleep(0.6)
    finally:
        stub.close()
    assert stub.posts == 1


@pytest.mark.parametrize(
    "url,ok",
    [
        (bench.DEFAULT_URL, True),
        (
            "http://yolo11n-predictor.apcl-serving.svc.cluster.local:8080/v2/models/yolo11n/infer",
            True,
        ),
        ("http://example.com/v2/models/yolo11n/infer", False),
        ("https://yolo11n-predictor.apcl-serving.svc.cluster.local/v2/models/yolo11n/infer", False),
    ],
)
def test_run_url_must_be_in_cluster(url, ok):
    assert bool(bench._URL_RE.fullmatch(url)) is ok


def test_load_model_rejects_path_like_model(tmp_path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    assert bench.main(["load-model", "--onnx", str(onnx), "--model", "../etc"]) == 2


def test_wait_job_returns_failed_without_waiting_for_timeout(monkeypatch):
    status = {"status": {"conditions": [{"type": "Failed", "status": "True"}]}}
    monkeypatch.setattr(bench, "kubectl", lambda *a, **k: json.dumps(status))
    assert bench.wait_job("j", timeout_s=30, poll_s=0.01) == "Failed"
