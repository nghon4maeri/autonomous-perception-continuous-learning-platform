"""Phase 3 exit demo: replay -> dark-image drift -> alert at the receiver.

Phases, all on KITTI tracking val (local-dev profile), each with its own fixed replay_run_id:

1. reference  one pass, no augmentation: the drift monitor's reference rows.
2. control    ``--control`` (default brightness=1.0, i.e. re-encoded but unchanged) for
              ``--control-loops`` passes, then ``--settle-s`` without traffic so a late alert
              would still be seen. Expected: no APCLInputDrift at the receiver.
3. injection  ``--inject`` (default brightness=0.3: pixels x0.3 in memory; dataset files,
              Bronze and Kafka sensor topics untouched) until APCLInputDrift reaches the
              receiver or ``--inject-timeout-s``.

Time-to-alert = receiver ``received_at`` - injection start. Intermediate stages (first injected row
in Silver, drift detected, rule pending/firing) come from Silver polling (2 s) and Prometheus
(15 s scrape resolution). Everything goes to one MLflow run in ``apcl/track-c/kitti-drift-demo``;
the drift monitor's own transition runs carry the tag ``demo_run_id`` = that run id.

Prerequisites (this script only starts the Python processes): Kafka + topics, SeaweedFS, MLflow
server, observability compose; minikube stopped. See references/features/phase3-exit-demo.md.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

logger = logging.getLogger("phase3_exit_demo")

EXPERIMENT = "apcl/track-c/kitti-drift-demo"
DRIFT_ALERT = "APCLInputDrift"
PROM = "http://127.0.0.1:9090"
ALERTMANAGER = "http://127.0.0.1:9093"
GATEWAY = "http://127.0.0.1:8080"
RECEIVER_PORT = 9095
# Pipeline delays the time-to-alert is made of (logged as params; values from the code/configs).
PIPELINE = {
    "log_monitor_flush_age_s": 60.0,  # log_monitor_service.FLUSH_AGE_S
    "drift_eval_interval_s": 30.0,  # drift_monitor --interval-s default
    "prometheus_scrape_s": 15.0,  # configs/observability/prometheus.yml
    "rule_evaluation_s": 15.0,  # evaluation_interval, same file
    "rule_for_s": 60.0,  # APCLInputDrift for: 1m
    "alertmanager_group_wait_s": 30.0,  # alertmanager.local.yml
}
# Delays only the drift report (MLflow transition run), not the gauge or the alert.
DRIFT_CONFIRM_EVALS = 2  # drift_monitor --confirm-evals default


def alert_path_delay_s() -> float:
    """Upper bound of the configured delays between a drifted row and the receiver."""
    return float(sum(PIPELINE.values()))


# --------------------------------------------------------------------------- pure helpers


def _rfc3339(value: str) -> float:
    """RFC 3339 -> unix seconds; fractional digits beyond microseconds are dropped, the offset
    ('Z' or +hh:mm) is kept."""
    import re
    from datetime import datetime

    m = re.fullmatch(r"([^.]+?)(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})", value.strip())
    if m is None:
        raise ValueError(f"not an RFC 3339 timestamp: {value!r}")
    head, frac, tz = m.groups()
    tz = "+00:00" if tz == "Z" else tz
    return datetime.fromisoformat(f"{head}.{(frac or '0')[:6]}{tz}").timestamp()


def _started_at_or_after(alert: dict, after: float) -> bool:
    try:
        return _rfc3339(alert.get("startsAt") or "") >= after
    except ValueError:
        return False  # unknown start: cannot prove it is a new alert


def alert_times(
    path: Path,
    alertname: str,
    *,
    start: float,
    end: float = math.inf,
    started_after: float | None = None,
) -> list[float]:
    """``received_at`` of receiver lines in [start, end] holding a firing ``alertname``; with
    ``started_after``, only alerts whose Alertmanager ``startsAt`` is at/after it (a re-sent
    notification of an alert that began earlier does not count)."""
    path = Path(path)
    if not path.exists():
        return []
    times = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:  # last line still being appended by the receiver
            continue
        at = float(rec["received_at"])
        if not start <= at <= end:
            continue
        alerts = (rec.get("payload") or {}).get("alerts") or []
        if any(
            a.get("status") == "firing"
            and (a.get("labels") or {}).get("alertname") == alertname
            and (started_after is None or _started_at_or_after(a, started_after))
            for a in alerts
        ):
            times.append(at)
    return sorted(times)


def _samples(resp: dict) -> Iterable[tuple[float, float]]:
    if resp.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {resp.get('error')}")
    for series in resp["data"]["result"]:
        for ts, value in series["values"]:
            yield float(ts), float(value)


def first_sample(
    resp: dict, *, after: float, predicate: Callable[[float], bool] = lambda v: True
) -> float | None:
    """Earliest sample time >= ``after`` (any series) whose value satisfies ``predicate``."""
    hits = [ts for ts, v in _samples(resp) if ts >= after and not math.isnan(v) and predicate(v)]
    return min(hits) if hits else None


def max_value(resp: dict) -> float | None:
    values = [v for _, v in _samples(resp) if not math.isnan(v)]
    return max(values) if values else None


def timeline(t0: float, stages: dict[str, float | None]) -> dict[str, float | None]:
    return {k: (None if v is None else round(v - t0, 3)) for k, v in stages.items()}


def replay_argv(
    *,
    root: Path,
    run_id: str,
    augment: str | None,
    loop: int,
    sequences: Sequence[str] = (),
    gateway_url: str = GATEWAY,
) -> list[str]:
    argv = [
        sys.executable, "-m", "src.platform.ingestion.replay_producer",
        "--dataset", "kitti_tracking", "--root", str(root), "--split", "val",
        "--profile", "local-dev", "--sink", "gateway", "--gateway-url", gateway_url,
        "--speed", "inf", "--loop", str(loop), "--replay-run-id", run_id,
    ]  # fmt: skip
    for s in sequences:
        argv += ["--sequence", s]
    if augment:
        argv += ["--augment", augment]
    return argv


def current_run_prefix(stamp: str) -> str:
    """Drift monitor ``--current-run-prefix``: only this demo's replays count as current (rows of
    an earlier demo stay recent for --max-age-s and pair with the same frames)."""
    return f"p3-{stamp}-"


def demo_passed(summary: dict) -> bool:
    """Alert received, and the control phase was actually evaluated (a drift score exists) and
    produced no drift alert."""
    return (
        summary.get("time_to_alert_s") is not None
        and summary.get("control_drift_alerts") == 0
        and summary.get("control_max_drift_score") is not None
        and summary.get("control_max_drift_detected") == 0
    )


def install_signal_handlers() -> None:
    """SIGTERM/SIGHUP (kill, closed terminal) unwind like Ctrl-C, so the ``finally`` block stops
    every child process and the ports are free for the next run."""

    def _raise(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _raise)
    signal.signal(signal.SIGHUP, _raise)


def run_ids(stamp: str) -> dict[str, str]:
    prefix = current_run_prefix(stamp)
    return {phase: f"{prefix}{phase[:3]}" for phase in ("reference", "control", "injection")}


def first_drift_run(runs: Iterable, *, after: float):
    """First drift-monitor transition run with state=drift started at/after ``after`` (unix s)."""
    hits = [
        r
        for r in runs
        if r.data.params.get("state") == "drift" and r.info.start_time >= after * 1000
    ]
    return min(hits, key=lambda r: r.info.start_time) if hits else None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from src.platform.ingestion.replay_producer import parse_augment

    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=Path, required=True, help="KITTI tracking root")
    p.add_argument(
        "--onnx",
        type=Path,
        default=Path.home() / "datasets/kitti/runs_detect/yolo11n-kitti-local-gpu-seed42"
        "/weights/best.onnx",
    )
    p.add_argument("--model-version", default="9eac38897eb6403390919510cb7e970b")
    p.add_argument("--sequence", action="append", default=[], help="default: all (local-dev)")
    p.add_argument("--control", default="brightness=1.0")
    p.add_argument("--inject", default="brightness=0.3")
    p.add_argument("--control-loops", type=int, default=4)
    p.add_argument("--settle-s", type=float, default=240.0, help="quiet time after control")
    p.add_argument("--inject-timeout-s", type=float, default=900.0)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3-demo"))
    p.add_argument(
        "--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    args = p.parse_args(argv)
    for name in ("control", "inject"):
        try:
            parse_augment(getattr(args, name))
        except ValueError as exc:
            p.error(f"--{name}: {exc}")
    if args.settle_s < alert_path_delay_s():
        p.error(
            f"--settle-s must be >= {alert_path_delay_s():.0f} (configured alert-path delay), "
            "otherwise a control-phase alert could arrive during the injection"
        )
    if args.control_loops < 1:
        p.error("--control-loops must be >= 1")
    return args


# --------------------------------------------------------------------------- runtime helpers


class Processes:
    """Child processes started by this script (and only those are stopped)."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.procs: dict[str, subprocess.Popen] = {}

    def start(self, name: str, argv: list[str]) -> subprocess.Popen:
        log = open(self.log_dir / f"{name}.log", "ab")  # noqa: SIM115 (closed with the process)
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        self.procs[name] = proc
        logger.info("started %s pid=%d", name, proc.pid)
        return proc

    def alive(self, name: str) -> bool:
        return name in self.procs and self.procs[name].poll() is None

    def stop(self, name: str, timeout: float = 20.0) -> None:
        proc = self.procs.get(name)
        if proc is None or proc.poll() is not None:
            return
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        logger.info("stopped %s (rc=%s)", name, proc.returncode)

    def stop_all(self) -> None:
        for name in reversed(list(self.procs)):
            self.stop(name)


class RamSampler(threading.Thread):
    """Minimum MemAvailable and peak RSS of the child processes, every 5 s."""

    def __init__(self, procs: Processes, interval: float = 5.0) -> None:
        super().__init__(daemon=True)
        self.procs, self.interval = procs, interval
        self.min_available_mib = math.inf
        self.peak_children_rss_mib = 0.0
        self._halt = threading.Event()

    def run(self) -> None:
        import psutil

        while not self._halt.is_set():
            self.min_available_mib = min(
                self.min_available_mib, psutil.virtual_memory().available / 2**20
            )
            rss = 0
            for p in list(self.procs.procs.values()):
                with contextlib.suppress(psutil.Error):  # child exited between list and read
                    rss += psutil.Process(p.pid).memory_info().rss
            self.peak_children_rss_mib = max(self.peak_children_rss_mib, rss / 2**20)
            self._halt.wait(self.interval)

    def stop(self) -> None:
        self._halt.set()


def request(url: str) -> urllib.request.Request:
    """GET ``url``, with the metrics login for Prometheus and Alertmanager only."""
    req = urllib.request.Request(url)  # noqa: S310 (loopback URLs)
    if url.startswith((f"{PROM}/", f"{ALERTMANAGER}/")):
        login = f"apcl:{os.getenv('APCL_METRICS_PASSWORD', '')}"
        req.add_header("Authorization", "Basic " + base64.b64encode(login.encode()).decode())
    return req


def http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(request(url), timeout=timeout) as r:  # noqa: S310
            return 200 <= r.status < 300
    except OSError:
        return False


def port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex((host, port)) == 0


def active_alerts(alertname: str) -> list[dict]:
    qs = urllib.parse.urlencode({"filter": f'alertname="{alertname}"', "active": "true"})
    with urllib.request.urlopen(  # noqa: S310
        request(f"{ALERTMANAGER}/api/v2/alerts?{qs}"), timeout=5
    ) as r:
        return json.load(r)


def wait_for(cond: Callable[[], bool], timeout: float, interval: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(interval)
    return cond()


def prom_range(query: str, start: float, end: float, step: float = 5.0) -> dict:
    qs = urllib.parse.urlencode({"query": query, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(  # noqa: S310
        request(f"{PROM}/api/v1/query_range?{qs}"), timeout=15
    ) as r:
        return json.load(r)


class SilverWatch:
    """Counts Silver rows per replay run (the same reader the drift monitor uses)."""

    def __init__(self) -> None:
        from src.platform.monitoring.drift_monitor import SilverCache
        from src.platform.monitoring.log_monitor_service import S3ObjectStore

        self.cache = SilverCache(S3ObjectStore())

    def rows(self, run_id: str) -> int:
        from src.platform.monitoring.drift_monitor import utc_dts

        df = self.cache.rows(utc_dts(time.time()))
        if df.empty:
            return 0
        if "status" in df.columns:
            df = df[df["status"] == "ok"]  # the rows the drift monitor can use
        return int(df["request_id"].astype(str).str.startswith(run_id + "/").sum())


def transition_runs(client, experiment_id: str, demo_run_id: str) -> list:
    return client.search_runs(
        [experiment_id],
        filter_string=f"tags.demo_run_id = '{demo_run_id}'",
        order_by=["attributes.start_time ASC"],
    )


# --------------------------------------------------------------------------- orchestration


def _git(*cmd: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_commit() -> str:
    return _git("rev-parse", "HEAD") or "unknown"


def _git_status() -> str:
    """``git status --porcelain`` (untracked included, ignored excluded), truncated: '' means
    the run used exactly ``git_commit``."""
    status = _git("status", "--porcelain")
    return "unknown" if status is None else status[:500]


def preflight(args: argparse.Namespace) -> None:
    from src.platform.tracking.mlflow_helpers import check_tracking_uri

    check_tracking_uri(args.mlflow_uri)
    problems = []
    if not Path("scripts/alert_webhook_receiver.py").is_file():
        problems.append("run from the repository root (child commands use relative paths)")
    if not args.onnx.is_file():
        problems.append(f"ONNX model not found: {args.onnx}")
    if not args.root.is_dir():
        problems.append(f"KITTI tracking root not found: {args.root}")
    if not port_open("127.0.0.1", 9092):
        problems.append("Kafka not reachable on 127.0.0.1:9092")
    for name, url in (
        ("Prometheus", f"{PROM}/-/ready"),
        ("Alertmanager", f"{ALERTMANAGER}/-/ready"),
        ("MLflow", f"{args.mlflow_uri.rstrip('/')}/health"),
    ):
        if not http_ok(url):
            problems.append(f"{name} not ready at {url} (running? .env loaded?)")
    for port in (8080, 9108, 9109, RECEIVER_PORT):
        if port_open("127.0.0.1", port):
            problems.append(f"127.0.0.1:{port} already in use (stop the old process first)")
    if not problems and active_alerts(DRIFT_ALERT):
        problems.append(
            f"{DRIFT_ALERT} is still active in Alertmanager (earlier run); wait until it resolves"
        )
    if problems:
        raise SystemExit("preflight failed:\n  " + "\n  ".join(problems))


def main(argv: Sequence[str] | None = None) -> int:
    import mlflow

    from src.platform.tracking.mlflow_helpers import start_apcl_run

    args = parse_args(argv)
    install_signal_handlers()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    preflight(args)
    os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri

    stamp = time.strftime("%Y%m%dT%H%M%S")
    out = args.out_dir / stamp
    out.mkdir(parents=True, exist_ok=True)
    receiver_file = out / "alerts.jsonl"
    ids = run_ids(stamp)
    procs = Processes(out)
    ram = RamSampler(procs)
    py = sys.executable
    summary: dict = {"replay_run_ids": ids, "control": args.control, "inject": args.inject}

    with start_apcl_run(
        EXPERIMENT, f"phase3-exit-demo-{stamp}", track="C", dataset="kitti", split="val",
        source="real", tags={"demo": "phase3-exit", "role": "demo"},
    ) as run:  # fmt: skip
        demo_id = run.info.run_id
        mlflow.log_params(
            {
                **{f"replay_run_id.{k}": v for k, v in ids.items()},
                "control_augment": args.control,
                "inject_augment": args.inject,
                "control_loops": args.control_loops,
                "settle_s": args.settle_s,
                "profile": "local-dev",
                "sequences": ",".join(args.sequence) or "all(local-dev)",
                "model_version": args.model_version,
                "git_commit": _git_commit(),
                "git_status": _git_status() or "clean",
                "drift.confirm_evals": DRIFT_CONFIRM_EVALS,
                # drift monitor runs with its defaults (see drift_monitor._parse_args)
                "drift.window_rows": 1000,
                "drift.max_age_s": 600,
                "drift.threshold": "evidently default (wasserstein 0.1)",
                "drift.current_run_prefix": current_run_prefix(stamp),
                **{f"pipeline.{k}": v for k, v in PIPELINE.items()},
            }
        )
        try:
            ram.start()
            procs.start("receiver", [py, "scripts/alert_webhook_receiver.py", "--out",
                                     str(receiver_file)])  # fmt: skip
            procs.start("gateway", [py, "scripts/serve_gateway.py", "--onnx", str(args.onnx),
                                    "--model-version", args.model_version])  # fmt: skip
            procs.start("log_monitor", [py, "-m", "src.platform.monitoring.log_monitor_service",
                                        "--store", "s3", "--metrics-port", "9109"])  # fmt: skip
            procs.start("drift_monitor", [
                py, "-m", "src.platform.monitoring.drift_monitor",
                "--reference-run-id", ids["reference"], "--dataset", "kitti", "--split", "val",
                "--demo-run-id", demo_id, "--mlflow-uri", args.mlflow_uri, "--source", "real",
                "--current-run-prefix", current_run_prefix(stamp),
            ])  # fmt: skip
            if not wait_for(lambda: http_ok(f"{GATEWAY}/healthz"), 120):
                raise RuntimeError("gateway did not become healthy (see gateway.log)")
            if not wait_for(lambda: http_ok(f"http://127.0.0.1:{RECEIVER_PORT}/healthz"), 30):
                raise RuntimeError("receiver did not start (see receiver.log)")
            silver = SilverWatch()

            def replay(phase: str, augment: str | None, loop: int) -> None:
                argv = replay_argv(root=args.root, run_id=ids[phase], augment=augment, loop=loop,
                                   sequences=args.sequence)  # fmt: skip
                with open(out / f"replay-{phase}.log", "ab") as log:
                    subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)

            # 1. reference
            t_ref = time.time()
            replay("reference", None, 1)
            if not wait_for(lambda: silver.rows(ids["reference"]) >= 1000, 240, 5):
                raise RuntimeError("reference rows did not reach Silver (see log_monitor.log)")
            # Silver may still be flushing; the final per-run counts are taken at the end
            summary["reference_rows_when_control_started"] = silver.rows(ids["reference"])
            summary["reference_s"] = round(time.time() - t_ref, 1)

            # 2. control: no alert expected
            t_ctl = time.time()
            replay("control", args.control, args.control_loops)
            t_ctl_traffic_end = time.time()
            time.sleep(args.settle_s)
            t_ctl_end = time.time()
            summary["control_traffic_s"] = round(t_ctl_traffic_end - t_ctl, 1)
            summary["control_drift_alerts"] = len(
                alert_times(receiver_file, DRIFT_ALERT, start=t_ctl, end=t_ctl_end)
            )
            summary["control_max_drift_score"] = max_value(
                prom_range("max(apcl_drift_score)", t_ctl, t_ctl_end)
            )
            summary["control_max_drift_detected"] = max_value(
                prom_range("max(apcl_drift_detected)", t_ctl, t_ctl_end)
            )

            # 3. injection
            t0 = time.time()
            inj = procs.start("replay-injection", replay_argv(
                root=args.root, run_id=ids["injection"], augment=args.inject, loop=0,
                sequences=args.sequence,
            ))  # fmt: skip
            t_silver = None
            deadline = t0 + args.inject_timeout_s
            while time.time() < deadline:
                try:
                    if t_silver is None and silver.rows(ids["injection"]) > 0:
                        t_silver = time.time()
                except Exception:  # noqa: BLE001 (an S3 hiccup must not abort the measurement)
                    logger.exception("Silver poll failed; retrying")
                if alert_times(receiver_file, DRIFT_ALERT, start=t0, started_after=t0):
                    break
                if inj.poll() is not None:
                    raise RuntimeError("injection replay exited early (see replay-injection.log)")
                time.sleep(2)
            procs.stop("replay-injection")
            # the log monitor does not flush pending rows on shutdown: wait for its age flush so
            # the row counts below are final; this also covers the last Prometheus scrape
            time.sleep(PIPELINE["log_monitor_flush_age_s"] + PIPELINE["prometheus_scrape_s"])
            t_end = time.time()
            # read after the wait (stages and alert from the same view), but an alert after the
            # injection deadline does not count: --inject-timeout-s caps a passing run
            received = alert_times(
                receiver_file, DRIFT_ALERT, start=t0, end=deadline, started_after=t0
            )
            t_alert = received[0] if received else None
            stages = {
                "first_injected_row_in_silver": t_silver,
                "drift_detected_gauge": first_sample(
                    prom_range("max(apcl_drift_detected)", t0, t_end), after=t0,
                    predicate=lambda v: v >= 1,
                ),
                "rule_pending": first_sample(
                    prom_range(f'ALERTS{{alertname="{DRIFT_ALERT}",alertstate="pending"}}', t0,
                               t_end), after=t0,
                ),
                "rule_firing": first_sample(
                    prom_range(f'ALERTS{{alertname="{DRIFT_ALERT}",alertstate="firing"}}', t0,
                               t_end), after=t0,
                ),
                "alert_received": t_alert,
            }  # fmt: skip
            summary["injection_timeline_s"] = timeline(t0, stages)
            summary["time_to_alert_s"] = None if t_alert is None else round(t_alert - t0, 1)
            for phase, run_id in ids.items():
                summary[f"{phase}_rows"] = silver.rows(run_id)

            client = mlflow.MlflowClient()
            runs = transition_runs(client, run.info.experiment_id, demo_id)
            summary["transition_runs"] = [
                {"run_id": r.info.run_id, "state": r.data.params.get("state")} for r in runs
            ]
            first = first_drift_run(runs, after=t0)
            if first is not None:
                summary["drift_report_run_id"] = first.info.run_id
                summary["drift_report_metrics"] = first.data.metrics
        finally:
            ram.stop()
            for name in reversed(list(procs.procs)):
                try:
                    procs.stop(name)
                except BaseException:  # noqa: BLE001 (keep stopping the others)
                    logger.exception("could not stop %s", name)
            summary["ram_min_available_mib"] = (
                None if math.isinf(ram.min_available_mib) else round(ram.min_available_mib)
            )
            summary["ram_peak_children_rss_mib"] = round(ram.peak_children_rss_mib)
            (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
            numeric = {
                k: float(v)
                for k, v in summary.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            numeric.update(
                {
                    f"timeline.{k}": v
                    for k, v in (summary.get("injection_timeline_s") or {}).items()
                    if v is not None
                }
            )
            numeric.update(
                {
                    f"drift_report.{k}": float(v)
                    for k, v in (summary.get("drift_report_metrics") or {}).items()
                }
            )
            try:  # summary.json is already on disk; never mask the original error
                mlflow.log_metrics(numeric)
                if summary.get("drift_report_run_id"):
                    mlflow.set_tag("drift_report_run_id", summary["drift_report_run_id"])
                for f in sorted(out.iterdir()):
                    mlflow.log_artifact(str(f), artifact_path="demo")
            except Exception:  # noqa: BLE001
                logger.exception("MLflow logging failed; results are in %s", out)
    print(json.dumps({"demo_run_id": demo_id, **summary}, indent=2, sort_keys=True))
    return 0 if demo_passed(summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
