#!/usr/bin/env python
"""In-cluster load generator for a KServe v2 / Triton predictor (task 3.8). stdlib only.

Runs inside a pod (python:3.12-slim, script mounted from a ConfigMap by
``scripts/benchmark_isvc.py``) so the measurement excludes kubectl port-forward. Sends
pre-letterboxed FP32 tensors (raw little-endian ``*.bin`` files, one per request, cycled) with
the v2 binary-tensor extension (``Inference-Header-Content-Length``), and prints ONE JSON line.

Modes:
  latency     concurrency 1: ``--warmup`` untimed requests, then ``--runs`` timed requests.
  throughput  ``--concurrency`` threads, each on its own keep-alive connection, send
              back-to-back for ``--warmup-s`` (untimed) then ``--duration-s`` (timed);
              throughput = successful requests completed in the timed window / its length.

A request counts as OK only on HTTP 200 with a well-formed v2 response for the expected output.
Exit code: 0 only with >= 2 OK requests and no failed request.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import threading
import time
import urllib.parse
from pathlib import Path


def build_request(
    model_input: str, shape: list[int], output: str, payload: bytes
) -> tuple[bytes, dict]:
    header = json.dumps(
        {
            "inputs": [
                {
                    "name": model_input,
                    "shape": shape,
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": len(payload)},
                }
            ],
            "outputs": [{"name": output, "parameters": {"binary_data": True}}],
        }
    ).encode()
    return header + payload, {
        "Content-Type": "application/octet-stream",
        "Inference-Header-Content-Length": str(len(header)),
    }


def check_response(status: int, headers: dict, body: bytes, output: str) -> bool:
    if status != 200:
        return False
    try:
        n = int(headers.get("inference-header-content-length", len(body)))
        meta = json.loads(body[:n])
        outs = [o for o in meta.get("outputs", []) if o.get("name") == output]
        return len(outs) == 1 and len(body) - n == outs[0]["parameters"]["binary_data_size"]
    except (ValueError, KeyError, TypeError):
        return False


class Client:
    def __init__(self, url: str, timeout: float) -> None:
        u = urllib.parse.urlsplit(url)
        if u.scheme != "http":
            raise ValueError(f"only http:// is supported, got {url!r}")
        self.host, self.port, self.path = u.hostname, u.port or 80, u.path
        self.timeout = timeout
        self.conn: http.client.HTTPConnection | None = None

    def _reset(self) -> None:
        if self.conn is not None:
            self.conn.close()
        self.conn = None

    def post(self, body: bytes, headers: dict, output: str) -> bool:
        # One retry, only when an idle keep-alive connection was dropped by the server (the
        # request never ran). Timeouts and other errors are failures, never re-sent: a retried
        # request would hide a slow request inside a latency sample.
        for attempt in (1, 2):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(
                        self.host, self.port, timeout=self.timeout
                    )
                self.conn.request("POST", self.path, body=body, headers=headers)
                resp = self.conn.getresponse()
                data = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                return check_response(resp.status, hdrs, data, output)
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                self._reset()
                if attempt == 2:
                    return False
            except (OSError, http.client.HTTPException):
                self._reset()
                return False
        return False


def run_latency(
    client: Client, reqs: list[tuple[bytes, dict]], output: str, warmup: int, runs: int
):
    lat, ok, err = [], 0, 0
    t_start = time.perf_counter()
    for i in range(warmup + runs):
        body, hdrs = reqs[i % len(reqs)]
        if i == warmup:
            t_start = time.perf_counter()  # sequential rate over the measured requests only
        t0 = time.perf_counter()
        good = client.post(body, hdrs, output)
        dt = (time.perf_counter() - t0) * 1000.0
        if i < warmup:
            continue
        if good:
            ok += 1
            lat.append(dt)
        else:
            err += 1
    return lat, ok, err, time.perf_counter() - t_start


def run_throughput(
    url: str,
    timeout: float,
    reqs,
    output: str,
    concurrency: int,
    warmup_s: float,
    duration_s: float,
):
    lock = threading.Lock()
    lat: list[float] = []
    counts = {"ok": 0, "err": 0}
    t_begin = time.perf_counter() + 0.5
    t_measure = t_begin + warmup_s
    t_end = t_measure + duration_s

    def worker(k: int) -> None:
        client = Client(url, timeout)
        i = k
        while time.perf_counter() < t_begin:
            time.sleep(0.001)
        while True:
            body, hdrs = reqs[i % len(reqs)]
            i += concurrency
            t0 = time.perf_counter()
            if t0 >= t_end:
                return
            good = client.post(body, hdrs, output)
            t1 = time.perf_counter()
            if t0 >= t_measure and t1 <= t_end:  # completed entirely inside the timed window
                with lock:
                    if good:
                        counts["ok"] += 1
                        lat.append((t1 - t0) * 1000.0)
                    else:
                        counts["err"] += 1

    threads = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return lat, counts["ok"], counts["err"], duration_s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", required=True, help="http://<predictor>/v2/models/<name>/infer")
    ap.add_argument(
        "--inputs", type=Path, required=True, help="directory of raw FP32 *.bin tensors"
    )
    ap.add_argument("--input-name", default="images")
    ap.add_argument("--output-name", default="output0")
    ap.add_argument("--shape", default="1,3,640,640")
    ap.add_argument("--mode", choices=["latency", "throughput"], required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=60.0)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(argv)

    try:
        Client(args.url, args.timeout)  # validate once here, not inside worker threads
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    shape = [int(x) for x in args.shape.split(",")]
    expected = 4
    for d in shape:
        expected *= d
    files = sorted(args.inputs.glob("*.bin"))
    if not files:
        print(json.dumps({"error": f"no *.bin in {args.inputs}"}))
        return 2
    digest = hashlib.sha256()
    reqs = []
    for f in files:
        payload = f.read_bytes()
        if len(payload) != expected:
            print(json.dumps({"error": f"{f.name}: {len(payload)} bytes, expected {expected}"}))
            return 2
        digest.update(payload)
        reqs.append(build_request(args.input_name, shape, args.output_name, payload))

    if args.mode == "latency":
        lat, ok, err, elapsed = run_latency(
            Client(args.url, args.timeout), reqs, args.output_name, args.warmup, args.runs
        )
        window = elapsed
    else:
        lat, ok, err, window = run_throughput(
            args.url,
            args.timeout,
            reqs,
            args.output_name,
            args.concurrency,
            args.warmup_s,
            args.duration_s,
        )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "url": args.url,
                "concurrency": 1 if args.mode == "latency" else args.concurrency,
                "warmup": args.warmup if args.mode == "latency" else None,
                "runs": args.runs if args.mode == "latency" else None,
                "warmup_s": args.warmup_s if args.mode == "throughput" else None,
                "duration_s": args.duration_s if args.mode == "throughput" else None,
                "window_s": window,
                "ok": ok,
                "errors": err,
                "throughput_rps": ok / window if window > 0 else 0.0,
                "inputs": len(files),
                "inputs_sha256": digest.hexdigest(),
                "latencies_ms": lat,
            }
        )
    )
    return 0 if ok >= 2 and err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
