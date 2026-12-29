#!/usr/bin/env python
"""Run a job of scripts/kaggle_job.py on a GPU of Google Colab instead of Kaggle. The session is private.

    python scripts/kaggle_job.py build --name people --weights yolo11n --input <files> --gpu0 "<command>"
    set -a; . ./.env; set +a
    python scripts/colab_job.py --name people        # stays until the job ends, then copies the runs to the MLflow server

Needs the Colab CLI (google-colab-cli), logged in. One session has one GPU, so a job may only use --gpu0. A session costs
compute units until it is stopped. That happens when the job has ended and its files are here, when it left none, or after
--max-hours. That limit must leave time for the downloads and the setup before a training and for its evaluation after it:
results come home only when a command has ended. A lost
connection does not end the job: this program connects again and goes on waiting. If this program itself is ended, the session
stays, and ``--collect`` waits for it again. ``--collect`` also repeats a failed copy to MLflow.

The last epoch of every training is fetched while it runs (output/checkpoints). If Colab takes the machine away, a new session
goes on from there, at most --restarts times and only if the lost one had finished an epoch. The same command, with --collect or
without, also goes on after --max-hours or after this computer was off. To stop a job for good, end this program first and then the session: a session that
is gone while this program runs is replaced after some minutes. --fresh starts again from the first epoch. Jobs that were built before
src/common/checkpoints.py existed have no checkpoints.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from mlflow.exceptions import MlflowException

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_entry import ENDED, STARTED  # noqa: E402
from scripts.kaggle_job import bring_home, folder_of  # noqa: E402
from src.common.checkpoints import ARCHIVE, MARKER, read_state  # noqa: E402

GPUS = ("T4", "L4", "A100")
RESULTS = ("mlflow.tar", "result.json")
WAIT_S, TRIES = 120, 3
KEEP_S = 120  # between two looks for a new checkpoint while the job runs
PAUSE_S = 300  # before a new session, for a person who stopped the old one on purpose
PART = 15 * 2**20  # an upload of 100 MB was cut off after 30 seconds


class SessionGone(LookupError):
    """Colab has taken the machine away."""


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
    if any(p.startswith("kitti/tracking/") for p in json.loads((out / "bundle" / "inputs" / "kitti_sha256.json").read_text())):
        raise ValueError("this job reads KITTI tracking pictures, which are not loaded here: run it on Kaggle")
    archive = out / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out / "bundle", ".")
        tar.add(out / "notebook" / "kaggle_entry.py", "kaggle_entry.py")
        if saved := progress(name):
            for command in saved:
                tar.add(out / "output" / "checkpoints" / command / ARCHIVE, f"checkpoints/{command}/{ARCHIVE}")
            print(f"going on after epoch: {saved}", flush=True)
    return archive


def progress(name: str) -> dict[str, int]:
    """Folder of a command -> its finished epochs that are safe on this computer."""
    found = {p.parent.name: read_state(p) for p in sorted((folder_of(name) / "output" / "checkpoints").glob(f"*/{ARCHIVE}"))}
    return {command: state["epoch"] for command, state in found.items() if state}


def keep_checkpoints(name: str) -> None:
    """Fetch the checkpoints that are newer than those here. Never fails: the next look will do."""
    session, folder = f"apcl-{name}", folder_of(name)
    for i in range(len(json.loads((folder / "bundle" / "job.json").read_text())["queues"][0])):
        command = f"gpu0-{i}"
        home, there = folder / "output" / "checkpoints" / command, f"/kaggle/working/checkpoints/{command}"
        part = home / f"{ARCHIVE}.part"
        try:
            home.mkdir(parents=True, exist_ok=True)
            colab("download", "-s", session, f"{there}/{MARKER}", str(home / MARKER))
            epoch = json.loads((home / MARKER).read_text())["epoch"]
        except (RuntimeError, OSError, ValueError):  # no epoch yet, or no connection
            continue
        if epoch <= progress(name).get(command, 0):
            continue
        try:
            colab("download", "-s", session, f"{there}/{ARCHIVE}", str(part))
            state = read_state(part)
            if state is None:
                raise OSError("the archive is cut off")
            part.replace(home / ARCHIVE)
            print(f"{command}: epoch {state['epoch']} is safe here", flush=True)
        except (RuntimeError, OSError) as e:
            print(f"{command}: epoch {epoch} is NOT safe here: {e}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def keeping(name: str) -> Iterator[None]:
    """``colab exec`` blocks until the job ends, so a thread fetches the checkpoints meanwhile."""
    stop = threading.Event()

    def look() -> None:
        while not stop.wait(KEEP_S):
            keep_checkpoints(name)

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def upload(session: str, archive: Path) -> None:
    """In parts that colab_entry.py puts together."""
    with archive.open("rb") as whole:
        for number, block in enumerate(iter(lambda: whole.read(PART), b"")):
            part = archive.with_name("part")
            part.write_bytes(block)
            for left in reversed(range(TRIES)):
                try:
                    colab("upload", "-s", session, str(part), f"/content/bundle.tar.gz.{number:03d}")
                    break
                except RuntimeError:
                    if not left:
                        raise
            part.unlink()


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
        upload(session, archive)
    except BaseException:
        colab("stop", "-s", session)
        raise
    try:
        with keeping(name):
            colab("exec", "-s", session, "-f", str(REPO_ROOT / "scripts" / "colab_entry.py"), "--timeout", "0", quiet=False,
                  seconds=max(limit - time.monotonic(), 0))
    except RuntimeError as e:  # the job has failed, or only the connection to it: finish() finds out
        print(e, file=sys.stderr)


def keep_logs(name: str) -> None:
    """Fetch the logs of the commands, for the notebook of the job. The results do not depend on them."""
    logs = folder_of(name) / "output" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for i in range(len(json.loads((folder_of(name) / "bundle" / "job.json").read_text())["queues"][0])):
        try:
            colab("download", "-s", f"apcl-{name}", f"/kaggle/working/logs/gpu0-{i}.log", str(logs / f"gpu0-{i}.log"))
        except (RuntimeError, OSError) as e:
            print(f"no log of command {i}: {e}", file=sys.stderr)


def hold(session: str, held: subprocess.Popen | None) -> subprocess.Popen:
    """Keep a connection to the kernel, a new one when ``held`` has ended. All three sessions whose connection was lost for good were
    taken away within an hour, all four that kept theirs ran to the end. The empty code waits behind the job and changes nothing."""
    if held and held.poll() is None:
        return held
    held = subprocess.Popen(["colab", "exec", "-s", session, "--timeout", "0"], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with contextlib.suppress(OSError), held.stdin:  # it may have ended already
        held.stdin.write(b"pass")
    return held


def finish(name: str, limit: float) -> None:
    held: list[subprocess.Popen] = []
    try:
        wait_and_fetch(name, limit, held)
    finally:
        for process in held:
            process.terminate()
            process.wait()


def wait_and_fetch(name: str, limit: float, held: list[subprocess.Popen]) -> None:
    """Wait for the end of the job, bring its files home, stop the session."""
    session, out = f"apcl-{name}", folder_of(name) / "output"
    out.mkdir(parents=True, exist_ok=True)
    started, misses = False, 0
    while (files := marker(session, ENDED, out)) is None:
        try:
            if not exists(session):
                raise SessionGone(f"the session {session} is gone; epochs that are safe here: {progress(name) or 'none'}")
            started = started or marker(session, STARTED, out) is not None
            misses += not started
        except RuntimeError as e:  # no connection to Colab now; the job does not need it
            print(e, file=sys.stderr)
        if misses >= TRIES:
            colab("stop", "-s", session)
            raise LookupError(f"the job never started; the session {session} is stopped")
        if started:
            held[:] = [hold(session, held[0] if held else None)]
        keep_checkpoints(name)
        if time.monotonic() > limit:  # its program may be dead without a marker, and the session costs all the same
            files = save(session, out)
            keep_logs(name)
            print(f"no end within --max-hours: the session is stopped, {len(files)} files were saved", file=sys.stderr)
            break
        print("the job still runs", flush=True)
        time.sleep(WAIT_S)
    else:
        keep_checkpoints(name)  # a command that failed goes on from its last epoch
        if set(RESULTS) <= set(files):
            for result in RESULTS:
                colab("download", "-s", session, f"/kaggle/working/{result}", str(out / result))
            with tarfile.open(out / "mlflow.tar") as tar:
                tar.getmembers()  # raises when the file is cut off
        keep_logs(name)
    colab("stop", "-s", session)
    if missing := [r for r in RESULTS if r not in files]:
        raise LookupError(f"the job left no {' and no '.join(missing)}; its output above says why. The session is stopped")


def run_to_the_end(name: str, gpu: str, limit: float, restarts: int, collect: bool = False) -> None:
    """A new session when Colab takes one away, as long as each of them gets further than the one before.

    ``collect``: the first one was started before, by a program that has ended. Its epochs count as progress."""
    for left in reversed(range(restarts + 1)):
        before = 0 if collect else sum(progress(name).values())
        if not collect:
            run(name, gpu, limit)
        collect = False
        try:
            return finish(name, limit)
        except SessionGone as e:
            if not left or sum(progress(name).values()) <= before or time.monotonic() > limit:
                raise
            print(f"{e}\na new session goes on in {PAUSE_S} seconds; end this program if you stopped the old one yourself",
                  file=sys.stderr, flush=True)
            time.sleep(PAUSE_S)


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
    ap.add_argument("--collect", action="store_true",
                    help="wait for a job that was started before, fetch its results and stop it; go on in a new session if it is gone")
    ap.add_argument("--max-hours", type=float, default=10, help="stop the session after this time even if the job has not ended")
    ap.add_argument("--restarts", type=int, default=2, help="new sessions at most, when Colab takes the machine away")
    ap.add_argument("--fresh", action="store_true", help="put the checkpoints of an earlier try aside and start with the first epoch")
    args = ap.parse_args(argv)
    if args.fresh and args.collect:
        ap.error("--collect takes the job as it is, --fresh starts a new one")
    hint = (f"If colab sessions shows apcl-{args.name}, it still costs compute units: go on with --collect, or stop it with "
            f"colab stop -s apcl-{args.name}. If it is gone: the same command goes on from the last safe epoch")
    saved = folder_of(args.name) / "output" / "checkpoints"
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: sys.exit(f"ended from outside. {hint}"))
    try:
        limit = time.monotonic() + args.max_hours * 3600
        if args.fresh and saved.exists():
            saved.rename(saved.with_name(f"checkpoints-{time.strftime('%Y%m%d-%H%M%S')}"))
        if not args.collect:
            run_to_the_end(args.name, args.gpu, limit, args.restarts)
        # Without a session --collect can still copy the files of an earlier try. A new job never falls back to old files.
        elif exists(f"apcl-{args.name}") or not (folder_of(args.name) / "output" / "result.json").exists():
            run_to_the_end(args.name, args.gpu, limit, args.restarts, collect=True)
        runs, failed = bring_home(args.name, f"colab/apcl-{args.name}")
        failed += not_run(args.name)
    except (OSError, RuntimeError, ValueError, LookupError, tarfile.TarError, MlflowException, KeyboardInterrupt) as e:
        print(f"error: {e or type(e).__name__}\n{hint}", file=sys.stderr)
        return 1
    print(json.dumps(runs, indent=1))
    if not failed:
        shutil.rmtree(saved, ignore_errors=True)  # the runs are in MLflow
    if failed:
        print("\n".join(["these commands failed:", *failed]), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
