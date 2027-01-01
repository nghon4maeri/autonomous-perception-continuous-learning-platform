#!/usr/bin/env python
"""Run trainings on the GPUs of Kaggle and bring the results back to MLflow. Everything that is uploaded is public.

    python scripts/kaggle_job.py build --name teacher --weights yolo11m yolo11l \\
        --gpu0 "scripts/train_teacher.py --model yolo11m --weights-dir {weights} --work-dir {work}" \\
        --gpu1 "scripts/train_teacher.py --model yolo11l --weights-dir {weights} --work-dir {work}"
    python scripts/kaggle_job.py push --name teacher       # look at runs/kaggle/teacher/ first: this publishes it
    python scripts/kaggle_job.py status --name teacher
    set -a; . ./.env; set +a
    python scripts/kaggle_job.py fetch --name teacher      # copies the runs to the MLflow server, prints their new ids

The bundle holds committed files only (``git archive``), a list of KITTI file hashes and the files given with --input. KITTI
itself comes from public Kaggle datasets and is checked against these hashes in the notebook. Needs the Kaggle CLI, logged
in. The latency budget is defined for the local GPU, so run scripts/measure_latency.py on the copied runs afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.adapters.paths import resolve_dataset_root  # noqa: E402

CODE = ("src", "datasets/adapters", "configs/detection", "configs/training", "schemas/kafka", "scripts/train_detection.py",
        "scripts/train_teacher.py", "requirements/train-cu121.txt", "scripts/train_det3d.py", "requirements/det3d-cu121.txt", "scripts/frame_selection.py", "LICENSE", "THIRD_PARTY_NOTICES.txt",
        "scripts/train_sim_to_real.py", "configs/carla/scenarios")
DET3D, DET3D_REQUIREMENTS, DET3D_SCANS = "scripts/train_det3d.py", "det3d-cu121.txt", 7481  # its own environment and data
# The notebook's own CUDA is a major version too new for PyTorch. These packages of NVIDIA's conda channel hold a compiler
# and headers that work with CUDA 12.1 and with a recent gcc; they are unpacked, not installed.
TOOLKIT_URL = "https://conda.anaconda.org/nvidia/linux-64/{}.tar.bz2"
TOOLKIT = {
    "cuda-nvcc-12.4.131-0": "8342cc8ca1d82923bf46ee42f6f61e53b7b0f16cc5189573259ab9a655b78997",
    "cuda-cudart-12.4.127-0": "5b229895b7684dfe8f923742036e15ebf9a6a0d304aa32e3792c12931a94c82b",
    "cuda-cudart-dev-12.4.127-0": "1cd8b5e46d89bef1c618fc58e7540dd113eee2e5d409554795d808b4fe6e2e2c",
}
KITTI = ("garymk/kitti-3d-object-detection-dataset", "leducnhuan/kitti-tracking")  # object benchmark with devkit, tracking
BDD100K, BDD100K_HASHES = "marquis03/bdd100k", "bdd100k_sha256.json.gz"  # attached when these hashes are among the inputs
ZOD_HASHES = "zod_sha256.json.gz"  # the same for the pictures of ZOD, which only scripts/colab_entry.py loads
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}.pt"
MAX_HOURS = 11
NOTE = (
    "Public training job of the APCL project: code, frame lists and file hashes. It contains no picture of a real street; "
    "pictures of the CARLA simulator (assets CC-BY), if any, were rendered for this project. KITTI (CC BY-NC-SA 3.0, "
    "www.cvlibs.net/datasets/kitti), BDD100K (Copyright 2018 The Regents of the University of California, for education, research "
    "and not-for-profit use) and the Ultralytics weights (AGPL-3.0) come from their own public sources."
)


def folder_of(name: str) -> Path:
    """APCL_JOBS_DIR: where the jobs are kept instead, for one with large inputs. Set it for every command of that job."""
    return Path(os.environ.get("APCL_JOBS_DIR") or REPO_ROOT / "runs" / "kaggle") / name


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def kaggle(*args: str) -> str:
    done = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"kaggle {' '.join(args[:2])}: {(done.stderr or done.stdout).strip()[-500:]}")
    return done.stdout


def user() -> str:
    for line in kaggle("config", "view").splitlines():
        if line.startswith("- username: ") and not line.endswith(" None"):
            return line.removeprefix("- username: ").strip()
    raise RuntimeError("the Kaggle CLI is not logged in")


def kitti_hashes(frames: list[str], calib: bool = False) -> dict[str, str]:
    """Path below the data root -> sha256, for the whole object training set and the given tracking frames."""
    detection, tracking = resolve_dataset_root("kitti"), resolve_dataset_root("kitti_tracking")
    files = {f"kitti/object/{p.relative_to(detection)}": p for folder in ("training/image_2", "training/label_2", "devkit/mapping", *(["training/calib"] if calib else []))
             for p in sorted((detection / folder).glob("*.*"))
             if folder != "devkit/mapping" or p.name in ("train_mapping.txt", "train_rand.txt")}
    files |= {f"kitti/tracking/{f}": tracking / f for f in frames}
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(files, pool.map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), files.values()), strict=True))


def frames_of(inputs: list[Path]) -> list[str]:
    """Tracking pictures named by a flywheel manifest among the inputs, and the label files of their sequences."""
    manifests = [json.loads(p.read_text()) for p in inputs if p.name == "flywheel_manifest.json"]
    refs = [f["ref"].split("/") for m in manifests for f in m["frames"]]
    pictures = [f"{split}/image_02/{sequence}/{frame}.png" for _, split, sequence, frame in refs]
    return pictures + sorted({f"{split}/label_02/{sequence}.txt" for _, split, sequence, _ in refs})


def check_command(command: str) -> list[str]:
    """The words of a command that may be published and that works next to another one."""
    words = shlex.split(command)
    if local := [w for w in words if "=/" in w or w.startswith(("/", "~")) or str(Path.home()) in w]:
        raise ValueError(f"local paths would be published and do not exist on Kaggle: {local}; use {{weights}}, {{work}}, {{inputs}}")
    if words[0].endswith("train_detection.py") and not any(
        a == "--yolo-out" and b.startswith("{work}/") for a, b in zip(words, words[1:], strict=False)
    ):
        raise ValueError("train_detection.py needs --yolo-out {work}/yolo: by default both GPUs would rebuild the same folder")
    for word in words:
        word.format(work="", weights="", inputs="")  # KeyError or ValueError for other braces
    return words


def build(name: str, queues: list[list[str]], inputs: list[Path], weights: list[str], weights_dir: Path) -> Path:
    if changed := git("status", "--porcelain", "--", *CODE, "scripts/kaggle_entry.py"):
        raise ValueError(f"commit these files first, the notebook must run a known version:\n{changed}")
    commands = [[check_command(c) for c in q] for q in queues if q]
    scripts = {c[0] == DET3D for q in commands for c in q}
    if len(scripts) > 1:
        raise ValueError(f"{DET3D} needs its own environment: give it a job of its own")
    det3d = scripts == {True}
    if not weights and not det3d:
        raise ValueError("name the --weights the 2D trainings start from")
    out = folder_of(name)
    if out.exists():
        raise ValueError(f"{out} exists; use another --name")
    bundle, notebook = out / "bundle", out / "notebook"
    (bundle / "inputs" / "ImageSets").mkdir(parents=True)
    notebook.mkdir()
    archive = out / "code.tar"
    subprocess.run(["git", "archive", "--output", str(archive), "HEAD", "--", *CODE], cwd=REPO_ROOT, check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(bundle / "code", filter="data")
    archive.unlink()
    for split in ("train", "val"):
        shutil.copy(resolve_dataset_root("kitti") / "ImageSets" / f"{split}.txt", bundle / "inputs" / "ImageSets")
    for p in inputs:
        # Kaggle unpacks what ends in .gz, but the runs record the hash of the packed file; the notebook restores the name
        shutil.copy(p, bundle / "inputs" / (f"{p.name}.bin" if p.suffix == ".gz" else p.name))
    (bundle / "inputs" / "kitti_sha256.json").write_text(json.dumps(kitti_hashes(frames_of(inputs), calib=det3d), indent=0))
    job = {"commit": git("rev-parse", "HEAD"), "queues": commands,
           "weights": {w: {"url": WEIGHTS_URL.format(w), "sha256": hashlib.sha256((weights_dir / f"{w}.pt").read_bytes()).hexdigest()}
                       for w in weights}}
    if det3d:  # the point clouds have no local copy: the notebook counts them and records their hashes
        job |= {"requirements": DET3D_REQUIREMENTS, "velodyne": DET3D_SCANS,
                "toolkit": {TOOLKIT_URL.format(name): sha256 for name, sha256 in TOOLKIT.items()}}
    if BDD100K_HASHES in {p.name for p in inputs}:
        job["bdd100k"] = BDD100K_HASHES
    if ZOD_HASHES in {p.name for p in inputs}:
        job["zod"] = ZOD_HASHES
    (bundle / "job.json").write_text(json.dumps(job, indent=1))
    shutil.copy(REPO_ROOT / "scripts" / "kaggle_entry.py", notebook)
    return out


def dataset_state(dataset: str) -> str:
    """Empty while Kaggle does not know the dataset, which is also so for some seconds after it was created."""
    try:
        return kaggle("datasets", "status", dataset).strip().lower()
    except RuntimeError as e:
        if "403" in str(e) or "404" in str(e):
            return ""
        raise


def push(name: str) -> str:
    """Publish the bundle as a dataset and start the notebook. -> its address"""
    out = folder_of(name)
    if "zod" in json.loads((out / "bundle" / "job.json").read_text()):
        raise ValueError("Kaggle has no copy of ZOD to attach: run this job with scripts/colab_job.py")
    owner = user()
    dataset, notebook = f"{owner}/apcl-{name}-bundle", f"{owner}/apcl-{name}"
    (out / "bundle" / "dataset-metadata.json").write_text(json.dumps({
        "title": f"APCL {name} bundle", "id": dataset, "licenses": [{"name": "other"}], "description": NOTE,
    }))
    created = out / "dataset_created"  # an earlier push of this same bundle may have stopped after this step
    if not created.exists():
        if dataset_state(dataset):
            raise RuntimeError(f"{dataset} exists and holds another bundle; build again with another --name")
        kaggle("datasets", "create", "-p", str(out / "bundle"), "--public", "--dir-mode", "tar", "--keep-tabular")
        created.touch()
    for _ in range(60):
        if "ready" in (state := dataset_state(dataset)):
            break
        if "error" in state:
            raise RuntimeError(f"{dataset}: {state}")
        time.sleep(10)
    else:
        raise RuntimeError(f"{dataset} is not ready after 10 minutes: {state or 'not visible'}")
    extra = [BDD100K] if "bdd100k" in json.loads((out / "bundle" / "job.json").read_text()) else []
    (out / "notebook" / "kernel-metadata.json").write_text(json.dumps({
        "id": notebook, "title": f"APCL {name}", "code_file": "kaggle_entry.py", "language": "python", "kernel_type": "script",
        "is_private": "false", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [dataset, *KITTI, *extra], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }))
    return kaggle("kernels", "push", "-p", str(out / "notebook"), "--timeout", str(MAX_HOURS * 3600)).strip()


def fetch(name: str) -> tuple[dict[str, str], list[str]]:
    """-> ({run id on Kaggle: run id on the server}, commands that failed)"""
    out = folder_of(name) / "output"
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{user()}/apcl-{name}", "-p", str(out), "--force")
    return bring_home(name, f"kaggle/apcl-{name}")


def bring_home(name: str, origin: str) -> tuple[dict[str, str], list[str]]:
    """Copy the runs in the downloaded output to the MLflow server. Returns the same as ``fetch``."""
    from src.platform.tracking.import_runs import import_runs
    from src.platform.tracking.mlflow_helpers import resolve_tracking_uri

    out = folder_of(name) / "output"
    with tarfile.open(out / "mlflow.tar") as tar:
        tar.extractall(out, filter="data")
    failed = [f"gpu {r['gpu']}: {' '.join(r['command'])}: exit code {r['exit_code']}"
              for r in json.loads((out / "result.json").read_text()) if r["exit_code"]]
    runs = import_runs(out / "mlflow", origin, resolve_tracking_uri())
    try:
        from scripts.job_notebook import runs_of, save

        print(f"kept as {save(folder_of(name), origin, runs_of(origin))}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001 - the runs are safe; the notebook can be made again
        print(f"no notebook in experiments/notebooks: {e!r}; scripts/job_notebook.py makes it", file=sys.stderr)
    return runs, failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = ap.add_subparsers(dest="action", required=True)
    for action in ("build", "push", "status", "fetch"):
        actions.add_parser(action).add_argument("--name", required=True, help="short name of the job, e.g. teacher")
    p = actions.choices["build"]
    p.add_argument("--gpu0", action="append", default=[], metavar="COMMAND", help="script with its arguments; repeat to queue more")
    p.add_argument("--gpu1", action="append", default=[], metavar="COMMAND")
    p.add_argument("--input", nargs="*", default=[], type=Path, help="files for {inputs}, e.g. a flywheel manifest")
    p.add_argument("--weights", nargs="*", default=[], help="Ultralytics models, e.g. yolo11m; not needed for the 3D detector")
    p.add_argument("--weights-dir", type=Path, default=None, help="local copies, for their hash (default: $APCL_DATA_ROOT/weights)")
    args = ap.parse_args(argv)
    try:
        if args.action == "build":
            weights_dir = args.weights_dir or resolve_dataset_root("kitti").parents[1] / "weights"
            print(build(args.name, [args.gpu0, args.gpu1], args.input, args.weights, weights_dir))
        elif args.action == "push":
            print(push(args.name))
        elif args.action == "status":
            print(kaggle("kernels", "status", f"{user()}/apcl-{args.name}").strip())
        else:
            runs, failed = fetch(args.name)
            print(json.dumps(runs, indent=1))
            if failed:
                print("\n".join(["these commands failed, see output/logs/:", *failed]), file=sys.stderr)
                return 1
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
