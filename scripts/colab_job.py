#!/usr/bin/env python
"""Run a job of scripts/kaggle_job.py on a GPU of Google Colab instead of Kaggle. The session is private.

    python scripts/kaggle_job.py build --name people --weights yolo11n --input <files> --gpu0 "<command>"
    set -a; . ./.env; set +a
    python scripts/colab_job.py --name people        # stays until the job ends, then copies the runs to the MLflow server

Needs the Colab CLI (google-colab-cli), logged in. One session has one GPU, so a job may only use --gpu0. A session costs
compute units until it is stopped. That happens when the job has ended and its files are here, when it left none, or after
--max-hours. A lost
connection does not end the job: this program goes on waiting. If this program itself is ended, the session stays, and
``--collect`` waits for it again. ``--collect`` also repeats a failed copy to MLflow.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from mlflow.exceptions import MlflowException

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_entry import ENDED, STARTED  # noqa: E402
from scripts.kaggle_job import DET3D, bring_home, folder_of  # noqa: E402

GPUS = ("T4", "L4", "A100")
RESULTS = ("mlflow.tar", "result.json")
WAIT_S, TRIES = 120, 3


def colab(*args: str, quiet: bool = True, seconds: float | None = None) -> str:
    try:
        done = subprocess.run(["colab", *args], capture_output=quiet, text=True, stdin=subprocess.DEVNULL, timeout=seconds)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"colab {args[0]}: no end after {seconds:.0f} seconds") from e
    if done.returncode:
        raise RuntimeError(f"colab {args[0]}: {((done.stderr or done.stdout or '').strip() or 'see above')[-500:]}")
    return done.stdout or ""


def pack(name: str) -> Path:
    """The bundle and the program that reads it, as one file."""
    out = folder_of(name)
    job = json.loads((out / "bundle" / "job.json").read_text())
    if len(job["queues"]) != 1:
        raise ValueError("a Colab session has one GPU: build the job with --gpu0 only")
    if any(command[0] == DET3D for command in job["queues"][0]):
        raise ValueError("the 3D detector needs the point clouds, which are not loaded here: run it on Kaggle")
    if any(p.startswith("kitti/tracking/") for p in json.loads((out / "bundle" / "inputs" / "kitti_sha256.json").read_text())):
        raise ValueError("this job reads KITTI tracking pictures, which are not loaded here: run it on Kaggle")
    archive = out / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out / "bundle", ".")
        tar.add(out / "notebook" / "kaggle_entry.py", "kaggle_entry.py")
    return archive


def exists(session: str) -> bool:
    try:
        colab("status", "-s", session)
    except RuntimeError as e:
        if "not found" in str(e):
            return False
        raise
    return True


def marker(session: str, name: str, folder: Path) -> list[str] | None:
    """The files that the job had when it wrote this marker, or None when there is no marker (or no connection)."""
    try:
        colab("download", "-s", session, f"/kaggle/working/{name}", str(folder / name))
    except RuntimeError:
        return None
    return json.loads((folder / name).read_text())


def run(name: str, gpu: str, limit: float) -> None:
    """``limit``: time.monotonic() at which the session must be stopped."""
    session = f"apcl-{name}"
    if exists(session):
        raise ValueError(f"the session {session} exists already: --collect its results, or stop it with colab stop -s {session}")
    archive = pack(name)
    try:
        colab("new", "-s", session, "--gpu", gpu)
    except RuntimeError as e:
        raise RuntimeError(f"{e}\nlook at colab sessions: a machine may have been started all the same") from e
    try:
        colab("upload", "-s", session, str(archive), "/content/bundle.tar.gz")
    except BaseException:
        colab("stop", "-s", session)
        raise
    try:
        colab("exec", "-s", session, "-f", str(REPO_ROOT / "scripts" / "colab_entry.py"), "--timeout", "0", quiet=False,
              seconds=max(limit - time.monotonic(), 0))
    except RuntimeError as e:  # the job has failed, or only the connection to it: finish() finds out
        print(e, file=sys.stderr)


def finish(name: str, limit: float) -> None:
    """Wait for the end of the job, bring its files home, stop the session."""
    session, out = f"apcl-{name}", folder_of(name) / "output"
    out.mkdir(parents=True, exist_ok=True)
    started, misses = False, 0
    while (files := marker(session, ENDED, out)) is None:
        try:
            if not exists(session):
                raise LookupError(f"the session {session} is gone, and its results with it")
            started = started or marker(session, STARTED, out) is not None
            misses += not started
        except RuntimeError as e:  # no connection to Colab now; the job does not need it
            print(e, file=sys.stderr)
        if misses >= TRIES:
            colab("stop", "-s", session)
            raise LookupError(f"the job never started; the session {session} is stopped")
        if time.monotonic() > limit:  # its program may be dead without a marker, and the session costs all the same
            files = save(session, out)
            print(f"no end within --max-hours: the session is stopped, {len(files)} files were saved", file=sys.stderr)
            break
        print("the job still runs", flush=True)
        time.sleep(WAIT_S)
    else:
        if set(RESULTS) <= set(files):
            for result in RESULTS:
                colab("download", "-s", session, f"/kaggle/working/{result}", str(out / result))
            with tarfile.open(out / "mlflow.tar") as tar:
                tar.getmembers()  # raises when the file is cut off
    colab("stop", "-s", session)
    if missing := [r for r in RESULTS if r not in files]:
        raise LookupError(f"the job left no {' and no '.join(missing)}; its output above says why. The session is stopped")


def save(session: str, out: Path) -> list[str]:
    """What can be had of the results."""
    saved = []
    for result in RESULTS:
        try:
            colab("download", "-s", session, f"/kaggle/working/{result}", str(out / result))
            saved.append(result)
        except RuntimeError as e:
            print(e, file=sys.stderr)
    return saved


def not_run(name: str) -> list[str]:
    """Commands of the job that have no result."""
    folder = folder_of(name)
    done = [r["command"] for r in json.loads((folder / "output" / "result.json").read_text())]
    return [f"never ran: {' '.join(c)}" for c in json.loads((folder / "bundle" / "job.json").read_text())["queues"][0] if c not in done]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="name of the job that kaggle_job.py built")
    ap.add_argument("--gpu", choices=GPUS, default="T4", help="the others cost more compute units per hour")
    ap.add_argument("--collect", action="store_true", help="wait for a job that was started before, fetch its results and stop it")
    ap.add_argument("--max-hours", type=float, default=10, help="stop the session after this time even if the job has not ended")
    args = ap.parse_args(argv)
    hint = (f"If colab sessions shows apcl-{args.name}, it still costs compute units: go on with --collect, or stop it with "
            f"colab stop -s apcl-{args.name}")
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: sys.exit(f"ended from outside. {hint}"))
    try:
        limit = time.monotonic() + args.max_hours * 3600
        if not args.collect:
            run(args.name, args.gpu, limit)
        # Without a session --collect can still copy the files of an earlier try. A new job never falls back to old files.
        if not args.collect or exists(f"apcl-{args.name}") or not (folder_of(args.name) / "output" / "result.json").exists():
            finish(args.name, limit)
        runs, failed = bring_home(args.name, f"colab/apcl-{args.name}")
        failed += not_run(args.name)
    except (OSError, RuntimeError, ValueError, LookupError, tarfile.TarError, MlflowException, KeyboardInterrupt) as e:
        print(f"error: {e or type(e).__name__}\n{hint}", file=sys.stderr)
        return 1
    print(json.dumps(runs, indent=1))
    if failed:
        print("\n".join(["these commands failed:", *failed]), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
