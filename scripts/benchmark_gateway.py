#!/usr/bin/env python
"""Gateway end-to-end latency (task 3.3): sequential POSTs of real KITTI frames to /v1/detect.

Protocol: concurrency 1, ``--warmup`` untimed requests then ``--runs`` timed requests, cycling
through the PNGs of one KITTI tracking val sequence directory (each request gets a unique
frame id). Two series are logged:

- ``client_*``: wall-clock round trip seen by this client (HTTP on localhost + gateway).
- ``server_*``: ``latency_ms`` reported by the gateway (decode + image stats + letterbox +
  ONNX Runtime + postprocess/NMS + enqueue logs; no network).

Failed requests (non-200, connection error) are counted and excluded from the stats. Start the
gateway first (``scripts/serve_gateway.py``). One MLflow run in
``apcl/track-c/kitti-gateway-latency`` with the detector run id and the ONNX sha256.

Usage:
  python scripts/benchmark_gateway.py --images $APCL_DATA_ROOT/kitti/tracking/training/image_02/0017 \\
      --onnx <best.onnx> --detector-run-id <id> --mlflow-uri http://localhost:5000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.platform.serving.auth import authorize  # noqa: E402

EXPERIMENT = "apcl/track-c/kitti-gateway-latency"
_RUN_ID_RE = re.compile(r"[0-9a-f]{32}")


@dataclass
class Collected:
    client_ms: list[float] = field(default_factory=list)
    server_ms: list[float] = field(default_factory=list)
    errors: int = 0


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() == ".png")


def collect(
    post: Callable[[Path, str], tuple[int, dict]], images: list[Path], warmup: int, runs: int
) -> Collected:
    """``post(image, frame_id) -> (status, json)``; first ``warmup`` requests are untimed."""
    out = Collected()
    for i in range(warmup + runs):
        img = images[i % len(images)]
        t0 = time.perf_counter()
        code, body = post(img, f"{img.stem}__R{i}")
        dt = (time.perf_counter() - t0) * 1000.0
        if i < warmup:
            continue
        if code != 200:
            out.errors += 1
            continue
        out.client_ms.append(dt)
        out.server_ms.append(float(body["latency_ms"]))
    return out


def http_post(url: str, sequence_id: str, timeout: float = 10.0) -> Callable[[Path, str], tuple[int, dict]]:
    base = url.rstrip("/")

    def post(path: Path, frame_id: str) -> tuple[int, dict]:
        q = urllib.parse.urlencode({"sequence_id": sequence_id, "frame_id": frame_id})
        req = urllib.request.Request(f"{base}/v1/detect?{q}", data=path.read_bytes(),
                                     method="POST", headers={"Content-Type": "image/png"})
        try:
            with urllib.request.urlopen(authorize(req), timeout=timeout) as resp:
                return int(resp.status), json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return int(exc.code), {}
        except (urllib.error.URLError, OSError):
            return 0, {}

    return post


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="KITTI tracking image_02/<seq> dir")
    ap.add_argument("--onnx", type=Path, required=True, help="the ONNX file the gateway serves")
    ap.add_argument("--detector-run-id", required=True)
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--gateway-url", default=os.getenv("APCL_GATEWAY_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--kafka-state", default="down", choices=["down", "up"],
                    help="recorded as a param: was a Kafka broker reachable by the gateway")
    ap.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    args = ap.parse_args(argv)
    if not _RUN_ID_RE.fullmatch(args.detector_run_id):
        print("error: --detector-run-id must be a 32-hex MLflow run id", file=sys.stderr)
        return 2
    if not args.mlflow_uri:
        print("error: set --mlflow-uri or MLFLOW_TRACKING_URI", file=sys.stderr)
        return 2
    images = list_images(args.images) if args.images.is_dir() else []
    if not images or not args.onnx.is_file():
        print("error: --images must contain PNGs and --onnx must exist", file=sys.stderr)
        return 2

    import mlflow

    from scripts.benchmark_latency import latency_stats
    from src.platform.tracking.mlflow_helpers import _hardware_string, start_apcl_run

    seq = args.images.name
    res = collect(http_post(args.gateway_url, seq), images, args.warmup, args.runs)
    if len(res.client_ms) < 2:
        print(f"error: only {len(res.client_ms)} successful requests ({res.errors} errors); "
              "is the gateway running?", file=sys.stderr)
        return 1
    client, server = latency_stats(res.client_ms), latency_stats(res.server_ms)

    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri  # start_apcl_run reads it
    with start_apcl_run(EXPERIMENT, f"{args.model}-gateway-{seq}", track="C", dataset="kitti",
                        split="val", source="real") as run:
        mlflow.log_params({
            "model": args.model, "detector_mlflow_run_id": args.detector_run_id,
            "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
            "sequence_id": seq, "warmup": args.warmup, "runs": args.runs, "concurrency": 1,
            "kafka_state": args.kafka_state, "hardware": _hardware_string(),
            "protocol": "gateway POST /v1/detect, concurrency 1, localhost; client = round trip, "
                        "server = gateway latency_ms (decode..postprocess+enqueue)",
        })
        mlflow.log_metrics({f"client_{k}": v for k, v in client.items()})
        mlflow.log_metrics({f"server_{k}": v for k, v in server.items()})
        mlflow.log_metric("errors", res.errors)
        print(f"client mean={client['mean_ms']:.2f} p99={client['p99_ms']:.2f} ms | "
              f"server mean={server['mean_ms']:.2f} p99={server['p99_ms']:.2f} ms | "
              f"errors={res.errors} run_id={run.info.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
