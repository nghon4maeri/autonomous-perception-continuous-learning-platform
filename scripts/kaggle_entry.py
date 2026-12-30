"""What a Kaggle notebook of this project runs. scripts/kaggle_job.py pushes it; it needs only the standard library.

Attached datasets: the bundle of the job (``job.json``, ``code/``, ``inputs/``) and public copies of KITTI. Every KITTI file
that a training reads is compared with the sha256 in the job first, so a copy that differs stops the notebook.
MLflow writes to a local SQLite store, because the tracking server is not reachable from here. The output is written again
after every command, so a later failure or the time limit does not cost the finished runs: ``mlflow.tar``, ``logs/`` and
``result.json`` with the exit codes. ``kaggle_job.py fetch`` copies the runs to the server. ``checkpoints/`` has the last epoch
of every command (src/common/checkpoints.py); a bundle that brings this folder along makes its commands go on from there.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT, OUTPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/apcl")
STAGGER_S = 30  # keeps the start of two trainings apart: less load at once, logs easier to read


def attached(root: Path) -> Iterator[Path]:
    """Folders where Kaggle mounts datasets: <root>/<name> or <root>/datasets/<owner>/<name>, and one level below."""
    for pattern in ("*", "*/*", "datasets/*/*", "datasets/*/*/*"):
        yield from (p for p in sorted(root.glob(pattern)) if p.is_dir())


def find(root: Path, relative: str) -> Path:
    for folder in attached(root):
        if (folder / relative).exists():
            return folder
    raise FileNotFoundError(f"no attached dataset has {relative}")


def link_kitti(root: Path, bundle: Path, data: Path) -> None:
    """The layout that the adapters expect, as links to the attached datasets."""
    detection, tracking = find(root, "training/image_2"), find(root, "training/image_02")
    target = data / "kitti" / "object"
    (target / "training").mkdir(parents=True)
    for name in ("image_2", "label_2", "calib"):
        (target / "training" / name).symlink_to(detection / "training" / name)
    if (detection / "training" / "velodyne").is_dir():  # only the 3D detector reads the point clouds
        (target / "training" / "velodyne").symlink_to(detection / "training" / "velodyne")
    (target / "devkit").mkdir()
    (target / "devkit" / "mapping").symlink_to(find(root, "devkit_object/mapping") / "devkit_object" / "mapping")
    (target / "ImageSets").symlink_to(bundle / "inputs" / "ImageSets")
    (data / "kitti" / "tracking").symlink_to(tracking)


def copy_inputs(source: Path, target: Path) -> None:
    """Packed files were uploaded as <name>.gz.bin, because Kaggle unpacks <name>.gz."""
    shutil.copytree(source, target)
    for path in target.glob("*.gz.bin"):
        path.rename(path.with_suffix(""))


def link_bdd100k(root: Path, data: Path, hashes: Path) -> dict[str, str]:
    """Links the pictures as bdd100k/images/<split>. -> path below ``data`` -> sha256 in the official archive.
    The public copy keeps them in <split>/images, the official archive in <split>."""
    expected = json.loads(gzip.decompress(hashes.read_bytes()))
    first: dict[str, str] = {}  # split -> one of its pictures
    for name in expected:
        split, picture = name.split("/")
        first.setdefault(split, picture)
    (data / "bdd100k" / "images").mkdir(parents=True)
    for split, picture in first.items():
        try:
            folder = find(root, f"{split}/images/{picture}") / split / "images"
        except FileNotFoundError:
            folder = find(root, f"{split}/{picture}") / split
        (data / "bdd100k" / "images" / split).symlink_to(folder)
    return {f"bdd100k/images/{name}": sha256 for name, sha256 in expected.items()}


def link_zod(root: Path, data: Path, hashes: Path) -> dict[str, str]:
    """Links the pictures as zod/images. -> path below ``data`` -> sha256 of the local copy"""
    expected = json.loads(gzip.decompress(hashes.read_bytes()))
    (data / "zod").mkdir(parents=True)
    (data / "zod" / "images").symlink_to(find(root, next(iter(expected))))
    return {f"zod/images/{name}": sha256 for name, sha256 in expected.items()}


def verify(data: Path, expected: Mapping[str, str]) -> None:
    """``expected``: path below ``data`` -> sha256."""

    def wrong(item: tuple[str, str]) -> str | None:
        path, sha256 = item
        try:
            return None if hashlib.sha256((data / path).read_bytes()).hexdigest() == sha256 else path
        except OSError:
            return path

    with ThreadPoolExecutor(8) as pool:
        bad = [p for p in pool.map(wrong, expected.items()) if p]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(expected)} dataset files are missing or differ, e.g. {bad[:3]}")
    print(f"{len(expected)} dataset files are identical to the local copy", flush=True)


def check_velodyne(data: Path, inputs: Path, output: Path, scans: int) -> str:
    """The point clouds have no local copy to compare with. Their number, names and size (16 bytes a point) are checked,
    and their hashes are written to the output; with that file among the inputs (--input) a later run compares them.
    -> the sha256 of that file"""
    folder = data / "kitti" / "object" / "training" / "velodyne"
    names = sorted(p.name for p in folder.glob("*.bin"))
    if names != [f"{i:06d}.bin" for i in range(scans)]:
        raise SystemExit(f"expected the point clouds 000000.bin to {scans - 1:06d}.bin, found {len(names)} files in {folder}")

    def read(name: str) -> tuple[int, str]:
        content = (folder / name).read_bytes()
        return len(content), hashlib.sha256(content).hexdigest()

    with ThreadPoolExecutor(8) as pool:
        found = dict(zip(names, pool.map(read, names), strict=True))
    if broken := [n for n, (size, _) in found.items() if not size or size % 16]:
        raise SystemExit(f"{len(broken)} point clouds are empty or cut off, e.g. {broken[:3]}")
    hashes = {n: sha256 for n, (_, sha256) in found.items()}
    manifest = json.dumps(hashes, indent=0)
    (output / "velodyne_sha256.json").write_text(manifest)
    known = inputs / "velodyne_sha256.json"
    if known.exists():
        expected = json.loads(known.read_text())
        if differ := sorted(n for n in {*expected, *hashes} if expected.get(n) != hashes.get(n)):
            raise SystemExit(f"{len(differ)} point clouds differ from the earlier run, e.g. {differ[:3]}")
        print(f"{len(hashes)} point clouds are identical to those of the earlier run", flush=True)
    else:
        print(f"{len(hashes)} point clouds have a valid size; nothing to compare them with yet", flush=True)
    return hashlib.sha256(manifest.encode()).hexdigest()


def get_weights(folder: Path, weights: Mapping[str, Mapping[str, str]]) -> None:
    folder.mkdir(parents=True)
    for name, w in weights.items():
        urllib.request.urlretrieve(w["url"], folder / f"{name}.pt")
        if hashlib.sha256((folder / f"{name}.pt").read_bytes()).hexdigest() != w["sha256"]:
            raise SystemExit(f"{name}.pt is not the expected file")


def get_toolkit(folder: Path, archives: Mapping[str, str]) -> Path:
    """Unpack a CUDA compiler. ``archives``: address -> sha256. -> the folder for CUDA_HOME"""
    folder.mkdir(parents=True)
    for url, sha256 in archives.items():
        archive = folder.parent / url.rsplit("/", 1)[1]
        urllib.request.urlretrieve(url, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != sha256:
            raise SystemExit(f"{archive.name} is not the expected file")
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        archive.unlink()
    (folder / "lib64").symlink_to("lib")  # where PyTorch looks for libcudart
    return folder


def install(app: Path, venv: Path, lock: str = "train-cu121.txt") -> Path:
    """The versions of the training image, or of another lock file that has the full MLflow. The full package is needed
    here: the small one cannot create a store."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = [sys.executable, "-m", "uv"]
    subprocess.run([*uv, "venv", "-q", "--python", "3.12", str(venv)], check=True)
    python, requirements = venv / "bin" / "python", app / "requirements"
    pip = [*uv, "pip", "install", "-q", "--python", str(python)]
    # The strategy the file was made with: torch comes from the index of PyTorch, everything else from PyPI.
    subprocess.run([*pip, "--index-strategy", "unsafe-best-match", "--require-hashes", "-r",
                    str(requirements / lock)], check=True)
    if lock != "train-cu121.txt":
        return python
    version = subprocess.run([str(python), "-c", "import mlflow; print(mlflow.__version__)"],
                             check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run([*pip, f"mlflow=={version}", "jsonschema"], check=True)
    return python


def environment(app: Path, data: Path, store: Path, commit: str) -> dict[str, str]:
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**30
    return {
        **os.environ, "PYTHONPATH": str(app), "PYTHONUNBUFFERED": "1", "APCL_DATA_ROOT": str(data), "APCL_GIT_COMMIT": commit,
        "APCL_HARDWARE": f"{os.environ.get('APCL_PLACE', 'Kaggle notebook')}, {os.cpu_count()} vCPU, {ram}GB RAM",
        "MLFLOW_TRACKING_URI": f"sqlite:///{store / 'mlflow.db'}", "APCL_MLFLOW_ARTIFACT_ROOT": str(store / "artifacts"),
        "YOLO_CONFIG_DIR": str(WORK / "ultralytics"), "MPLCONFIGDIR": str(WORK / "matplotlib"),
        "MPLBACKEND": "Agg",  # a notebook may set its own, which the new environment does not have
    }  # fmt: skip


def save(store: Path, output: Path, results: list[dict]) -> None:
    """The state of now. The database is copied by SQLite, because the training on the other GPU may be writing to it."""
    snapshot = output / "mlflow.db"
    with contextlib.closing(sqlite3.connect(store / "mlflow.db")) as db, contextlib.closing(sqlite3.connect(snapshot)) as copy:
        db.backup(copy)
    with tarfile.open(output / "mlflow.tar.part", "w") as tar:
        tar.add(snapshot, "mlflow/mlflow.db")
        if (store / "artifacts").is_dir():
            tar.add(store / "artifacts", "mlflow/artifacts")
    snapshot.unlink()
    (output / "mlflow.tar.part").replace(output / "mlflow.tar")
    (output / "result.json").write_text(json.dumps(results, indent=1))


def run_queue(
    gpu: int, commands: list[list[str]], python: Path, app: Path, env: dict[str, str], logs: Path,
    finished: Callable[[dict], None],
) -> None:
    """One GPU, one command after the other. A failed command does not stop the next one."""
    time.sleep(gpu * STAGGER_S)
    for i, command in enumerate(commands):
        with (logs / f"gpu{gpu}-{i}.log").open("w") as log:
            words = [w.format(work=WORK / f"gpu{gpu}-{i}", weights=WORK / "weights", inputs=app.parent / "inputs") for w in command]
            print(f"gpu {gpu}: {' '.join(command)}", flush=True)
            started = time.monotonic()
            code = subprocess.run([str(python), *words], cwd=app, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu), "APCL_CHECKPOINTS": str(logs.parent / "checkpoints" / f"gpu{gpu}-{i}")},
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"gpu {gpu}: exit code {code} after {time.monotonic() - started:.0f} s", flush=True)
        finished({"gpu": gpu, "command": command, "exit_code": code})


def report_progress(logs: Path, done: threading.Event) -> None:
    while not done.wait(120):
        for log in sorted(logs.glob("*.log"))[-2:]:
            lines = log.read_text(errors="replace").replace("\r", "\n").strip().splitlines()
            print(f"[{log.stem}] {lines[-1][-200:] if lines else ''}", flush=True)


def main() -> int:
    bundle = find(INPUT, "job.json")
    job = json.loads((bundle / "job.json").read_text())
    app, data, store, logs = WORK / "app", WORK / "data", WORK / "mlflow", OUTPUT / "logs"
    for folder in (WORK, store, logs):
        folder.mkdir(parents=True)
    shutil.copytree(bundle / "code", app)
    copy_inputs(bundle / "inputs", WORK / "inputs")
    if (bundle / "checkpoints").is_dir():
        shutil.copytree(bundle / "checkpoints", OUTPUT / "checkpoints")
    subprocess.run(["nvidia-smi", "-L"], check=True)
    link_kitti(INPUT, bundle, data)
    verify(data, json.loads((bundle / "inputs" / "kitti_sha256.json").read_text()))
    if "bdd100k" in job:
        verify(data, link_bdd100k(INPUT, data, WORK / "inputs" / job["bdd100k"]))
    if "zod" in job:
        verify(data, link_zod(INPUT, data, WORK / "inputs" / job["zod"]))
    get_weights(WORK / "weights", job["weights"])
    manifest = check_velodyne(data, WORK / "inputs", OUTPUT, job["velodyne"]) if "velodyne" in job else None
    python = install(app, WORK / "venv", job.get("requirements", "train-cu121.txt"))
    env = environment(app, data, store, job["commit"])
    if "toolkit" in job:
        env["CUDA_HOME"] = str(get_toolkit(WORK / "cuda", job["toolkit"]))
    if manifest:
        env["APCL_VELODYNE_MANIFEST_SHA256"] = manifest
    subprocess.run([str(python), "-c", "import mlflow; mlflow.search_experiments()"], cwd=app, env=env, check=True)  # tables
    done = threading.Event()
    threading.Thread(target=report_progress, args=(logs, done), daemon=True).start()
    results: list[dict] = []
    lock = threading.Lock()

    def finished(result: dict) -> None:
        with lock:
            results.append(result)
            save(store, OUTPUT, results)

    with ThreadPoolExecutor(len(job["queues"])) as pool:
        futures = [pool.submit(run_queue, g, q, python, app, env, logs, finished) for g, q in enumerate(job["queues"])]
        for f in futures:
            f.result()
    done.set()
    return 0  # a failed command is in result.json: `fetch` reports it, and Kaggle keeps the output of the others


if __name__ == "__main__":
    raise SystemExit(main())
