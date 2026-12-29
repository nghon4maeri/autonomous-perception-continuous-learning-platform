"""Train a YOLO detector on KITTI as a Kubeflow TrainJob in minikube and watch the laptop while it runs.

    scripts/k8s_install_training.sh                    # once: Kueue, Trainer, queue, runtime
    image=$(scripts/build_train_image.sh)
    kubectl -n apcl-serving annotate isvc yolo11n serving.kserve.io/stop=true --overwrite   # frees the GPU
    set -a; . ./.env; set +a
    python scripts/run_trainjob.py --image "$image" --epochs 3

The dataset ($APCL_DATA_ROOT) is served to the node, read-only, by a container that this script starts and stops. The
TrainJob is deleted, which stops the training, when free memory on the laptop falls below --min-available-mib or this
script is interrupted. The log and resource samples go to runs/trainjobs/<name>/. Exit 0 only if the job completed,
nothing was OOM-killed and the job is gone from the cluster.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.platform.training.trainjob import NAMESPACE, build_trainjob, detection_args, outcome  # noqa: E402

EXPERIMENT = "apcl/track-a/kitti-trainjob"
MOUNT_POINT = "/apcl-data"
SECRET = "mlflow-trainer"  # noqa: S105 - a name, not a value
SAMPLE_S = 2.0
CALL_S = 5  # one status call; the memory guard waits for these calls, so they must not hang
MAX_FAILED_CALLS = 10
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
DATA_SERVER = "apcl-training-data"  # container name; Docker refuses a second one, so two runs cannot share the mount
DATA_SERVER_FILE = REPO_ROOT / "configs" / "docker" / "data-server.Dockerfile"
SERVED = ("weights", "kitti/object")  # below APCL_DATA_ROOT
SERVED_IF_PRESENT = tuple(f"kitti/tracking/training/{sub}" for sub in ("calib", "image_02", "label_02"))  # flywheel
POD_USER = 10001  # USER of configs/docker/train.Dockerfile
# Lazy, because a plain umount hangs when the server does not answer.
UNMOUNT = f"for m in $(grep -Eo ' {MOUNT_POINT}(/[^ ]*)? ' /proc/mounts | sort -r); do umount -l $m; done"
UNMOUNT_BY_HAND = f"docker stop {DATA_SERVER}; docker exec minikube sh -c \"{UNMOUNT.replace('$', chr(92) + '$')}\""


def kubectl(*args: str, stdin: str | None = None, timeout: float = 60) -> str:
    # stderr is not captured: a refusal by a webhook or quota must be visible.
    cmd = ["kubectl", "--context", "minikube", *args]
    return subprocess.run(cmd, input=stdin, stdout=subprocess.PIPE, text=True, check=True, timeout=timeout).stdout


def docker(*args: str, stdin: str | None = None, timeout: float = 30) -> str:
    cmd = ["docker", *args]
    return subprocess.run(cmd, input=stdin, stdout=subprocess.PIPE, text=True, check=True, timeout=timeout).stdout


def node(command: str) -> str:
    """Run a shell command in the minikube node ("" if it fails or hangs)."""
    cmd = ["docker", "exec", "minikube", "sh", "-c", command]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=CALL_S)
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout if r.returncode == 0 else ""


def exit_on_signals() -> None:
    """Let ``finally`` blocks run when the terminal closes or the process is asked to stop."""
    for sig in STOP_SIGNALS:
        signal.signal(sig, lambda number, _: sys.exit(128 + number))


def ignore_signals() -> None:
    """Called when cleaning up starts: a second Ctrl-C must not leave the job or the data server behind."""
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)


def delete_trainjob(name: str) -> bool:
    """Delete the TrainJob and wait until its pods are gone. If the API server does not answer, kill the training
    container in the node and return False: the TrainJob object is still there."""
    ignore_signals()
    pods = ("pod", "-l", f"jobset.sigs.k8s.io/jobset-name={name}")
    try:
        # Not --cascade=foreground: the Trainer then creates the JobSet again and the deletion never ends.
        kubectl("-n", NAMESPACE, "delete", "trainjob", name, "--ignore-not-found", "--timeout=20s", timeout=25)
        kubectl("-n", NAMESPACE, "wait", *pods, "--for=delete", "--timeout=20s", timeout=25)
    except subprocess.SubprocessError as e:
        killed = node(f"docker ps -q --filter name=k8s_node_{name}- | xargs -r docker kill")
        state = "was killed" if killed else "may still run (`minikube stop` ends it)"
        print(
            f"error: {e}\nThe training container {state}. Delete the job by hand:\n"
            f"  kubectl --context minikube -n {NAMESPACE} delete trainjob {name}",
            file=sys.stderr,
        )
        return False
    return True


def available_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def vram_mib() -> int:
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=CALL_S).stdout.split()[0])


def oom_kills() -> int | None:
    """OOM kills in the whole minikube container (pods, etcd, API server) since it started, None if unknown."""
    events = dict(line.split() for line in node("cat /sys/fs/cgroup/memory.events").splitlines())
    return int(events["oom_kill"]) if "oom_kill" in events else None


def pod_memory_mib(uid: str) -> int | None:
    """Memory of a pod that cannot be reclaimed: anonymous pages plus /dev/shm, without the page cache."""
    name = f"pod{uid.replace('-', '_')}.slice"
    text = node(f"cat $(find /sys/fs/cgroup/kubepods.slice -maxdepth 2 -name '*{name}')/memory.stat")
    stat = dict(line.split() for line in text.splitlines())
    return (int(stat["anon"]) + int(stat["shmem"])) // 2**20 if "anon" in stat else None


def gpu_pods(pods: dict[str, Any]) -> list[str]:
    """Pods that hold the GPU now (scheduled and not finished)."""
    out = []
    for p in pods["items"]:
        limits = [c.get("resources", {}).get("limits", {}) for c in p["spec"]["containers"]]
        active = p["spec"].get("nodeName") and p["status"]["phase"] in ("Pending", "Running")
        if active and any("nvidia.com/gpu" in lim for lim in limits):
            out.append(f"{p['metadata']['namespace']}/{p['metadata']['name']}")
    return out


def summarise(samples: list[dict[str, Any]]) -> dict[str, Any]:
    pod = [s["pod_mib"] for s in samples if s["pod_mib"] is not None]
    vram = [s["vram_mib"] for s in samples if s["vram_mib"] is not None]
    return {
        "duration_s": round(samples[-1]["t"] - samples[0]["t"]) if samples else 0,
        "min_available_mib": min((s["available_mib"] for s in samples), default=None),
        "peak_vram_mib": max(vram, default=None),
        "peak_pod_mib": max(pod, default=None),
    }


def mounted() -> list[str]:
    targets = [line.split()[1] for line in node("cat /proc/mounts").splitlines()]
    return [t for t in targets if t == MOUNT_POINT or t.startswith(f"{MOUNT_POINT}/")]


def server_exists() -> bool:
    return bool(docker("ps", "--all", "--quiet", "--filter", f"name=^{DATA_SERVER}$").strip())


def served_folders(data_root: Path) -> list[str]:
    if missing := [sub for sub in (*SERVED, "kitti/object/ImageSets") if not (data_root / sub).is_dir()]:
        raise RuntimeError(f"no {', '.join(missing)} in {data_root}")
    return [*SERVED, *(sub for sub in SERVED_IF_PRESENT if (data_root / sub).is_dir())]


def data_server_args(data_root: Path, folders: list[str], passwd: Path, image: str) -> list[str]:
    """``docker run`` arguments: only ``folders`` are visible in the container, and nothing in them can be changed.

    Each folder is a mount and an export of its own (diod does not follow mounts below an export), so the mode of a
    private parent folder does not have to be opened for the pods.
    """
    mounts = [a for sub in folders for a in ("--mount", f"type=bind,src={data_root / sub},dst=/data/{sub},readonly")]
    return [
        "run", "--detach", "--rm", "--name", DATA_SERVER, "--network", "minikube", "--memory=256m",
        "--pids-limit=192",  # diod needs about 20 threads per mounted folder; at the limit a mount hangs
        "--user", f"{os.getuid()}:{os.getgid()}", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        *mounts,
        "--mount", f"type=bind,src={passwd},dst=/etc/passwd,readonly",
        image, *(f"--export=/data/{sub}" for sub in folders),
    ]  # fmt: skip


def serve_dataset(data_root: Path, out: Path) -> None:
    """Serve the weights and KITTI folders to the node at MOUNT_POINT. Reachable from the cluster only, no port is published.
    A stop of minikube ends the mounts, not the server; the next call replaces it."""
    folders = served_folders(data_root)
    if mounted():
        raise RuntimeError(
            f"{MOUNT_POINT} is already mounted in the node: by scripts/schedule_retraining.py (--stop ends it), by another run, or by a "
            f"killed one, then: {UNMOUNT_BY_HAND}"
        )
    if server_exists():
        docker("rm", "--force", DATA_SERVER)  # nobody has it mounted
    image = docker("build", "--quiet", "-", stdin=DATA_SERVER_FILE.read_text(), timeout=300).strip()
    passwd = out / "passwd"  # diod looks up the user that the node names when it mounts
    passwd.write_text(f"apcl:x:{os.getuid()}:{os.getgid()}::/:/usr/sbin/nologin\n")
    docker(*data_server_args(data_root, folders, passwd, image))
    try:
        address = docker("inspect", "-f", "{{.NetworkSettings.Networks.minikube.IPAddress}}", DATA_SERVER).strip()
        options = (
            "ro,trans=tcp,port=5640,version=9p2000.L,uname=apcl,access=any,msize=262144,"
            f"dfltuid={os.getuid()},dfltgid={os.getgid()}"
        )
        for sub in folders:
            target = f"{MOUNT_POINT}/{sub}"
            mount = f"timeout -s KILL 3 mount -t 9p -o {options},aname=/data/{sub} {address} {target}"
            for _ in range(5):  # the server needs a moment to listen
                if node(f"mkdir -p {target} && {mount} && echo mounted"):
                    break
                time.sleep(1)
            else:
                raise RuntimeError(f"the node cannot mount {data_root / sub}, see {out / 'data-server.log'}")
        as_pod = f"chroot --userspec={POD_USER}:{POD_USER} / find"  # fails when it may not open one of the folders
        if hidden := [sub for sub in folders if not node(f"{as_pod} {MOUNT_POINT}/{sub} -type d >&2 && echo ok")]:
            raise RuntimeError(f"user {POD_USER} of the pods cannot read {', '.join(hidden)} in {data_root}")
    except BaseException:
        ignore_signals()
        stop_dataset(out)
        raise


def stop_dataset(out: Path) -> None:
    with (out / "data-server.log").open("w") as fh, contextlib.suppress(subprocess.TimeoutExpired):
        subprocess.run(["docker", "logs", DATA_SERVER], stdout=fh, stderr=subprocess.STDOUT, timeout=CALL_S)
    node(UNMOUNT)
    try:
        docker("stop", "--time=2", DATA_SERVER)
    except subprocess.SubprocessError as e:
        print(f"error: {e}\nStop it by hand: docker stop {DATA_SERVER}", file=sys.stderr)
    if mounted():
        node(UNMOUNT)  # an unmount that was waiting for the server can end now
    if left := mounted():
        print(f"error: still mounted in the node: {', '.join(left)}\n{UNMOUNT_BY_HAND}", file=sys.stderr)


@contextlib.contextmanager
def dataset_mount(data_root: Path, out: Path) -> Iterator[None]:
    """The dataset is there while the block runs."""
    serve_dataset(data_root, out)
    try:
        yield
    finally:
        ignore_signals()
        stop_dataset(out)


def apply_object(obj: dict[str, Any]) -> None:
    # Server-side: a client-side apply would copy the content, for example a password, into an annotation.
    kubectl("apply", "--server-side", "--force-conflicts", "-f", "-", stdin=json.dumps(obj))


def apply_secret(namespace: str, name: str, data: dict[str, str]) -> None:
    metadata = {"name": name, "namespace": namespace}
    apply_object({"apiVersion": "v1", "kind": "Secret", "metadata": metadata, "stringData": data})


def watch(name: str, min_available: int, out: Path) -> tuple[str, list[dict[str, Any]]]:
    """Sample until the TrainJob ends or memory runs low. A slow API server does not end the run at once."""
    samples: list[dict[str, Any]] = []
    uid, failed, start = None, 0, time.monotonic()
    with (out / "samples.jsonl").open("w") as fh:
        while True:
            s = {"t": time.monotonic() - start, "available_mib": available_mib(), "vram_mib": None, "pod_mib": None}
            samples.append(s)
            ended = None
            if s["available_mib"] < min_available:  # first, without asking anything that could hang
                ended = f"stopped: only {s['available_mib']} MiB available"
            else:
                try:
                    s["vram_mib"] = vram_mib()
                    s["pod_mib"] = pod_memory_mib(uid) if uid else None
                    if uid is None:
                        found = json.loads(_get("pods", "-l", f"jobset.sigs.k8s.io/jobset-name={name}"))["items"]
                        uid = found[0]["metadata"]["uid"] if found else None
                    ended = outcome(json.loads(_get("trainjob", name)))
                    failed = 0
                except subprocess.SubprocessError as e:
                    failed += 1
                    if failed == MAX_FAILED_CALLS:
                        ended = f"stopped: {failed} status calls failed in a row, last: {e}"
            fh.write(json.dumps(s) + "\n")
            fh.flush()
            if ended:
                return ended, samples
            time.sleep(SAMPLE_S)


def _get(*what: str) -> str:
    return kubectl("-n", NAMESPACE, "get", *what, "-o", "json", timeout=CALL_S)


def pod_log(name: str) -> str:
    """The log of the job's pods, "" if there is none (the pod never started)."""
    with contextlib.suppress(subprocess.SubprocessError):
        return kubectl("-n", NAMESPACE, "logs", "-l", f"jobset.sigs.k8s.io/jobset-name={name}", "--tail=-1")
    return ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True, help="tag printed by scripts/build_train_image.sh")
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--purpose", default="pipeline-check", help="MLflow tag of the run")
    ap.add_argument("--flywheel-run", help="MLflow run with a manifest of extra training frames")
    ap.add_argument("--flywheel-sha256", help="hash of that manifest")
    ap.add_argument("--deadline-s", type=int, default=3600, help="the cluster stops the job after this time")
    ap.add_argument("--min-available-mib", type=int, default=1024)
    args = ap.parse_args(argv)
    if bool(args.flywheel_run) != bool(args.flywheel_sha256):
        ap.error("--flywheel-run and --flywheel-sha256 belong together")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exit_on_signals()
    data_root = Path(os.environ.get("APCL_DATA_ROOT") or Path.home() / "datasets").expanduser()
    password = os.environ.get("APCL_MLFLOW_TRAINER_PASSWORD")
    if not password:
        print("error: APCL_MLFLOW_TRAINER_PASSWORD is not set (load .env)", file=sys.stderr)
        return 2
    if busy := gpu_pods(json.loads(kubectl("get", "pods", "-A", "-o", "json"))):
        print(f"error: the GPU is in use by {', '.join(busy)}", file=sys.stderr)
        return 2

    name = f"{args.model}-{time.strftime('%m%d-%H%M%S')}"
    tags = {"runtime": "trainjob", "trainjob": name, "image": args.image, "purpose": args.purpose}
    flywheel = (args.flywheel_run, args.flywheel_sha256) if args.flywheel_run else None
    job_args = detection_args(args.model, args.epochs, args.seed, args.experiment, tags, flywheel=flywheel)
    job = build_trainjob(name, args.image, job_args, deadline_s=args.deadline_s)
    out = REPO_ROOT / "runs" / "trainjobs" / name
    out.mkdir(parents=True)
    kills_before = oom_kills()
    if kills_before is None:
        raise RuntimeError("the minikube node does not answer")
    apply_secret(NAMESPACE, SECRET, {"username": "apcl-trainer", "password": password})
    with dataset_mount(data_root, out):
        try:
            kubectl("create", "-f", "-", stdin=json.dumps(job))
            print(f"{name}: created, samples in {out.relative_to(REPO_ROOT)}", flush=True)
            verdict, samples = watch(name, args.min_available_mib, out)
            # A run stopped for low memory is deleted at once, without its log.
            log = "" if verdict.startswith("stopped") else pod_log(name)
            (out / "pod.log").write_text(log)
        finally:
            deleted = delete_trainjob(name)
    kills = oom_kills()
    result = {
        "name": name,
        "verdict": verdict,
        "deleted": deleted,
        "oom_kills": None if kills is None else kills - kills_before,
        **summarise(samples),
        "summary": [ln for ln in log.splitlines() if ln.startswith(f"{args.model}: ")],
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if verdict == "Complete" and deleted and result["oom_kills"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
