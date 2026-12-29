#!/usr/bin/env python
"""Benchmark the yolo11n InferenceService on minikube (task 3.8): host-side orchestration.

Subcommands (all need kubectl on the minikube context; ``log`` needs only MLflow):

  load-model   copy configs/kubernetes/serving/model-repo/<model>/config.pbtxt + the ONNX into
               the PVC apcl-model-repo at /triton/<model>/ (helper pod), verify sha256 in-pod.
  load-inputs  letterbox N real KITTI frames (same preprocessing as the gateway,
               ``src.common.image.letterbox``) into raw FP32 ``*.bin`` and copy them to /bench.
  run          run ``scripts/isvc_loadgen.py`` as a Job in apcl-serving (script via ConfigMap,
               python image pinned by digest); writes the loadgen JSON to ``--out``.
  log          one MLflow run per result JSON in ``apcl/track-c/kitti-isvc-latency``.

Measurements happen in-cluster (pod -> predictor Service), so no port-forward is timed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NAMESPACE = "apcl-serving"
PVC = "apcl-model-repo"
HELPER = "apcl-model-loader"
HELPER_IMAGE = "docker.io/library/busybox:1.37.0@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028"
PYTHON_IMAGE = "docker.io/library/python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
EXPERIMENT = "apcl/track-c/kitti-isvc-latency"
LOADGEN_SA = "apcl-isvc-loadgen"  # configs/kubernetes/serving/serviceaccount.yaml
DEFAULT_URL = "http://yolo11n-predictor.apcl-serving.svc.cluster.local/v2/models/yolo11n/infer"
_RUN_ID_RE = re.compile(r"[0-9a-f]{32}")
_MODEL_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_URL_RE = re.compile(
    r"http://[a-z0-9-]+(\.[a-z0-9-]+)*\.svc\.cluster\.local(:\d+)?/v2/models/[a-z0-9_-]+/infer"
)
_SAFE = {
    "runAsNonRoot": True,
    "runAsUser": 1000,
    "runAsGroup": 1000,
    "seccompProfile": {"type": "RuntimeDefault"},
}
_CSC = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}


def kubectl(*args: str, input: str | None = None, check: bool = True) -> str:
    out = subprocess.run(
        ["kubectl", "-n", NAMESPACE, *args],
        input=input,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and out.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def helper_pod_manifest() -> dict:
    """busybox pod mounting the PVC read-write; runs as uid 1000 (Triton's uid) so files are
    readable by the predictor. Used only to copy files in, then deleted."""
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": HELPER, "namespace": NAMESPACE, "labels": {"app": HELPER}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "securityContext": {**_SAFE, "fsGroup": 1000},
            "containers": [
                {
                    "name": "loader",
                    "image": HELPER_IMAGE,
                    "command": ["sleep", "3600"],
                    "securityContext": _CSC,
                    "resources": {
                        "requests": {"cpu": "50m", "memory": "64Mi"},
                        "limits": {"cpu": "200m", "memory": "128Mi"},
                    },
                    "volumeMounts": [{"name": "repo", "mountPath": "/repo"}],
                }
            ],
            "volumes": [{"name": "repo", "persistentVolumeClaim": {"claimName": PVC}}],
        },
    }


class HelperPod:
    def __enter__(self) -> HelperPod:
        kubectl("apply", "-f", "-", input=json.dumps(helper_pod_manifest()))
        kubectl("wait", "--for=condition=Ready", f"pod/{HELPER}", "--timeout=180s")
        return self

    def exec(self, *cmd: str) -> str:
        return kubectl("exec", HELPER, "--", *cmd)

    def cp(self, src: Path, dst: str) -> None:
        kubectl("cp", str(src), f"{NAMESPACE}/{HELPER}:{dst}")

    def __exit__(self, *exc) -> None:
        # wait: a Terminating pod still counts against the quota the next Job needs
        kubectl("delete", "pod", HELPER, "--wait=true", "--timeout=120s", check=False)


def cmd_load_model(args: argparse.Namespace) -> int:
    if not _MODEL_RE.fullmatch(args.model):
        print("error: --model must match [a-z0-9][a-z0-9_-]*", file=sys.stderr)
        return 2
    suffix = "-cpu" if args.device == "cpu" else ""
    target = f"/repo/triton{suffix}/{args.model}"
    config = REPO / "configs/kubernetes/serving/model-repo" / (args.model + suffix) / "config.pbtxt"
    if not config.is_file() or not args.onnx.is_file():
        print(f"error: need {config} and --onnx", file=sys.stderr)
        return 2
    want = sha256_file(args.onnx)
    with HelperPod() as pod:
        pod.exec("mkdir", "-p", f"{target}/1")
        pod.cp(config, f"{target}/config.pbtxt")
        pod.cp(args.onnx, f"{target}/1/model.onnx")
        got = pod.exec("sha256sum", f"{target}/1/model.onnx").split()[0]
    if got != want:
        print(f"error: sha256 mismatch in PVC ({got} != {want})", file=sys.stderr)
        return 1
    print(json.dumps({"model": args.model, "onnx_sha256": want}))
    return 0


def letterboxed_tensor(image: Path, imgsz: int) -> bytes:
    from scripts.benchmark_latency import _input_tensor

    return _input_tensor(image, imgsz).astype("<f4").tobytes()


def cmd_load_inputs(args: argparse.Namespace) -> int:
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() == ".png")[: args.n]
    if len(images) < args.n:
        print(f"error: fewer than {args.n} PNGs in {args.images}", file=sys.stderr)
        return 2
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp, HelperPod() as pod:
        # fresh input set: the loadgen reads every *.bin, so stale files would mix sequences
        pod.exec("sh", "-c", "rm -rf /repo/bench && mkdir -p /repo/bench")
        for img in images:
            blob = letterboxed_tensor(img, args.imgsz)
            digest.update(blob)
            f = Path(tmp) / f"{args.images.name}_{img.stem}.bin"
            f.write_bytes(blob)
            pod.cp(f, f"/repo/bench/{f.name}")
        listing = pod.exec("ls", "/repo/bench")
    print(
        json.dumps(
            {
                "sequence_id": args.images.name,
                "frames": [i.stem for i in images],
                "inputs_sha256": digest.hexdigest(),
                "pvc_files": listing.split(),
            }
        )
    )
    return 0


def loadgen_job(name: str, loadgen_args: list[str], timeout_s: int, cpu: str = "1") -> dict:
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": {"app": "apcl-isvc-loadgen"}},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": timeout_s,
            "template": {
                "metadata": {"labels": {"app": "apcl-isvc-loadgen"}},
                "spec": {
                    "restartPolicy": "Never",
                    # mesh identity admitted by the predictor's L7 AuthorizationPolicy (task 3.9)
                    "serviceAccountName": LOADGEN_SA,
                    "automountServiceAccountToken": False,
                    "securityContext": _SAFE,
                    "containers": [
                        {
                            "name": "loadgen",
                            "image": PYTHON_IMAGE,
                            "command": ["python", "-u", "/app/isvc_loadgen.py", *loadgen_args],
                            "securityContext": {**_CSC, "readOnlyRootFilesystem": True},
                            "resources": {
                                "requests": {"cpu": cpu, "memory": "256Mi"},
                                "limits": {"cpu": cpu, "memory": "256Mi"},
                            },
                            "volumeMounts": [
                                {"name": "app", "mountPath": "/app"},
                                {"name": "repo", "mountPath": "/repo", "readOnly": True},
                            ],
                        }
                    ],
                    "volumes": [
                        {"name": "app", "configMap": {"name": "apcl-isvc-loadgen"}},
                        {
                            "name": "repo",
                            "persistentVolumeClaim": {"claimName": PVC, "readOnly": True},
                        },
                    ],
                },
            },
        },
    }


def wait_job(name: str, timeout_s: int, poll_s: float = 2.0) -> str:
    """Block until the Job is Complete or Failed (or timeout); returns the condition name."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        conds = (
            json.loads(kubectl("get", "job", name, "-o", "json"))
            .get("status", {})
            .get("conditions", [])
        )
        for c in conds:
            if c.get("type") in ("Complete", "Failed") and c.get("status") == "True":
                return c["type"]
        time.sleep(poll_s)
    return "Timeout"


def cmd_run(args: argparse.Namespace) -> int:
    if not _URL_RE.fullmatch(args.url):
        print(
            "error: --url must be an in-cluster http://<svc>.svc.cluster.local/v2/models/<m>/infer",
            file=sys.stderr,
        )
        return 2
    cm = kubectl(
        "create",
        "configmap",
        "apcl-isvc-loadgen",
        f"--from-file=isvc_loadgen.py={REPO / 'scripts/isvc_loadgen.py'}",
        "--dry-run=client",
        "-o",
        "json",
    )
    kubectl("apply", "-f", "-", input=cm)
    lg = ["--url", args.url, "--inputs", "/repo/bench", "--mode", args.mode]
    if args.mode == "latency":
        lg += ["--warmup", str(args.warmup), "--runs", str(args.runs)]
        budget = 600
    else:
        lg += [
            "--concurrency",
            str(args.concurrency),
            "--warmup-s",
            str(args.warmup_s),
            "--duration-s",
            str(args.duration_s),
        ]
        budget = int(args.warmup_s + args.duration_s) + 300
    name = f"apcl-isvc-loadgen-{args.mode[:3]}-c{args.concurrency if args.mode != 'latency' else 1}-{int(time.time())}"
    kubectl("apply", "-f", "-", input=json.dumps(loadgen_job(name, lg, budget, args.cpu)))
    try:
        state = wait_job(name, budget)
        logs = kubectl("logs", f"job/{name}", check=False)
    finally:
        kubectl("delete", "job", name, "--wait=false", check=False)
    line = [ln for ln in logs.splitlines() if ln.startswith("{")]
    if not line:
        print(f"error: job {name} {state}, no JSON:\n{logs}", file=sys.stderr)
        return 1
    result = json.loads(line[-1])
    result["job_state"] = state
    result["job"] = name
    result["loadgen_cpu"] = args.cpu
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    lat = result.get("latencies_ms") or []
    print(
        f"{name}: ok={result['ok']} errors={result['errors']} "
        f"rps={result['throughput_rps']:.2f} n_lat={len(lat)} job={state} -> {args.out}"
    )
    return 0 if state == "Complete" else 1


def cmd_log(args: argparse.Namespace) -> int:
    if not _RUN_ID_RE.fullmatch(args.detector_run_id):
        print("error: --detector-run-id must be a 32-hex MLflow run id", file=sys.stderr)
        return 2
    if not args.mlflow_uri:
        print("error: set --mlflow-uri or MLFLOW_TRACKING_URI", file=sys.stderr)
        return 2
    import mlflow

    from scripts.benchmark_latency import latency_stats
    from src.platform.tracking.mlflow_helpers import _hardware_string, start_apcl_run

    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri  # start_apcl_run reads it
    for path in args.results:
        res = json.loads(Path(path).read_text())
        stats = latency_stats(res["latencies_ms"])
        name = f"{args.model}-isvc-{res['mode']}-c{res['concurrency']}"
        with start_apcl_run(
            EXPERIMENT, name, track="C", dataset="kitti", split="val", source="real"
        ) as run:
            mlflow.log_params(
                {
                    "model": args.model,
                    "detector_mlflow_run_id": args.detector_run_id,
                    "onnx_sha256": args.onnx_sha256,
                    "triton_image": args.triton_image,
                    "kserve_version": args.kserve_version,
                    "mesh": args.mesh,
                    "deployment": "isvc-gpu",
                    "mode": res["mode"],
                    "concurrency": res["concurrency"],
                    "loadgen_cpu": res.get("loadgen_cpu"),
                    "warmup": res.get("warmup"),
                    "runs": res.get("runs"),
                    "warmup_s": res.get("warmup_s"),
                    "duration_s": res.get("duration_s"),
                    "inputs": res["inputs"],
                    "inputs_sha256": res["inputs_sha256"],
                    "sequence_id": args.sequence_id,
                    "replicas": 1,
                    "hardware": _hardware_string(),
                    "protocol": "in-cluster Job -> yolo11n-predictor Service, KServe v2 HTTP binary "
                    "tensors, pre-letterboxed FP32 1x3x640x640 (no decode/postprocess); "
                    "client round trip per request",
                }
            )
            mlflow.log_metrics({f"client_{k}": v for k, v in stats.items()})
            mlflow.log_metrics(
                {
                    "throughput_rps": res["throughput_rps"],
                    "ok": res["ok"],
                    "errors": res["errors"],
                    "window_s": res["window_s"],
                }
            )
            mlflow.log_dict(res, "loadgen_result.json")
            print(
                f"{name}: p50={stats['p50_ms']:.2f} p99={stats['p99_ms']:.2f} ms "
                f"rps={res['throughput_rps']:.2f} errors={res['errors']} run_id={run.info.run_id}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load-model")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--model", default="yolo11n")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="cpu: for configs/kubernetes/overlays/laptop-cpu")
    p = sub.add_parser("load-inputs")
    p.add_argument("--images", type=Path, required=True, help="KITTI tracking image_02/<seq>")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p = sub.add_parser("run")
    p.add_argument("--mode", choices=["latency", "throughput"], required=True)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--warmup-s", type=float, default=10.0)
    p.add_argument("--duration-s", type=float, default=60.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", default="1", help="loadgen CPU request = limit")
    p = sub.add_parser("log")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--model", default="yolo11n")
    p.add_argument("--detector-run-id", required=True)
    p.add_argument("--onnx-sha256", required=True)
    p.add_argument("--triton-image", required=True)
    p.add_argument("--kserve-version", default="v0.21.0")
    p.add_argument(
        "--mesh",
        default="none",
        help='request path, e.g. "none" or "istio-1.32.2-ambient+waypoint"',
    )
    p.add_argument("--sequence-id", required=True)
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    args = ap.parse_args(argv)
    return {
        "load-model": cmd_load_model,
        "load-inputs": cmd_load_inputs,
        "run": cmd_run,
        "log": cmd_log,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
