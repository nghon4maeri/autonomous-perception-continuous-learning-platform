#!/usr/bin/env python
"""Train PointPillar (LiDAR 3D boxes) from scratch on the official KITTI object train split and evaluate it on val.

    python scripts/train_det3d.py --work-dir <directory> [--smoke]

The model is OpenPCDet's, cloned and patched into --work-dir (src/perception/detection/openpcdet_patches.py). It runs in
the environment of requirements/det3d-cu121.txt on a GPU with a CUDA 12 toolkit; in this project that is a Kaggle
notebook (scripts/kaggle_job.py) or a Colab session (scripts/colab_job.py). The published config puts the sampled boxes on
the road of the scan. That needs --road-planes; without it they keep their own height, and the published numbers are not
comparable.
The result is AP at 40 recall positions, 3D and bird's eye view, from OpenPCDet's KITTI evaluation.

--smoke runs one epoch on the first frames of both official lists, to see that everything works and how long it takes.
Its run goes to a smoke experiment with source=fixture. Its numbers are not results.

With $APCL_CHECKPOINTS set (src/common/checkpoints.py) every epoch is kept there, and a training that finds its own checkpoint
goes on from it. --max-hours and the logged seconds are then those of the last part only.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from datasets.adapters.kitti.adapter import KITTIDetectionAdapter  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.common.checkpoints import Checkpoints, key_of  # noqa: E402
from src.perception.detection import openpcdet_patches as openpcdet  # noqa: E402
from src.platform.tracking.mlflow_helpers import (  # noqa: E402
    hash_config_file,
    log_required_params,
    start_apcl_run,
)

EXPERIMENT, SMOKE_EXPERIMENT = "apcl/track-a/kitti-detection3d", "apcl/track-a/smoke-detection3d"
CLASSES = ("Car", "Pedestrian", "Cyclist")
MODEL_YAML = "cfgs/kitti_models/pointpillar.yaml"  # below tools/ of OpenPCDet, as the paths in it
CONFIG_YAML = "cfgs/kitti_models/pointpillar_apcl.yaml"
LOOK_S = 60  # between two looks for a new checkpoint
SMOKE_FRAMES = 64  # of each list; the first 64 of train hold all three classes, which the box sampling needs
PROTOCOL = "KITTI AP at 40 recall positions, 3D and BEV, easy/moderate/hard, official 3DOP val; OpenPCDet kitti_object_eval_python"


def check_toolkit() -> str:
    """The CUDA ops are compiled here, so the compiler must be there and match the CUDA major version of torch."""
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() = False: training and the evaluation need a GPU")
    print(f"torch.cuda.is_available() = True ({torch.cuda.get_device_name(0)})", flush=True)
    # CUDA_HOME first, as PyTorch does: the nvcc on the PATH may belong to another version
    home = os.getenv("CUDA_HOME")
    nvcc = shutil.which("nvcc", path=f"{home}/bin") if home else shutil.which("nvcc") or shutil.which("nvcc", path="/usr/local/cuda/bin")
    if not nvcc:
        raise RuntimeError("no nvcc: the CUDA ops cannot be compiled on this machine")
    text = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    found = re.search(r"release (\d+)\.(\d+)", text)
    major = torch.version.cuda.split(".")[0]
    if not found or found[1] != major:
        raise RuntimeError(f"nvcc {found[0] if found else text!r} does not match CUDA {torch.version.cuda} of torch")
    return f"{found[1]}.{found[2]}"


def run(command: Sequence[str], cwd: Path, root: Path, hours: float | None = None) -> float:
    """A step of OpenPCDet, with OpenPCDet and nothing of this repo on the path; stopped after ``hours``. -> seconds"""
    print(f"$ {' '.join(command)}", flush=True)
    started = time.monotonic()
    subprocess.run([sys.executable, *command], cwd=cwd, env={**os.environ, "PYTHONPATH": str(root)}, check=True,
                   timeout=hours and hours * 3600)
    return time.monotonic() - started


# The evaluation compiles this GPU kernel only when it needs it, which is after the training. Two boxes that half overlap.
CHECK_OVERLAP = """\
import numpy as np
from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou import rotate_iou_gpu_eval
iou = rotate_iou_gpu_eval(np.array([[0, 0, 2, 4, 0.0]]), np.array([[0, 0, 2, 4, 0.0], [1, 0, 2, 4, 0.0]]))
assert np.allclose(iou, [[1, 1 / 3]], atol=1e-3), iou
"""


# What train.py will read: a change of the published config that does not arrive would show only after hours.
CHECK_POINTS = """\
import sys
from pcdet.config import cfg, cfg_from_yaml_file
cfg_from_yaml_file(sys.argv[1], cfg)
found = ",".join(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
assert found == sys.argv[2], found
"""


def log_weights(checkpoints: Sequence[Path]) -> None:
    """The weights alone, which can be loaded without running code from the file (src/perception/detection/pointpillars.py)."""
    for path in checkpoints:
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]  # made by the training above
            alone = path.with_name("weights.pth")
            torch.save({"model_state": state, "epoch": int(path.stem.rsplit("_", 1)[1])}, alone)
            mlflow.log_artifact(str(alone), "weights")
            return
        except Exception as e:  # the checkpoints are safe already; this must not cost the results
            print(f"no weights.pth from {path.name}: {e!r}", flush=True)


def epoch_of(checkpoint: Path) -> int:
    return int(checkpoint.stem.rsplit("_", 1)[1])


def by_epoch(output: Path) -> list[Path]:
    return sorted((output / "ckpt").glob("checkpoint_epoch_*.pth"), key=epoch_of)


def keep_newest(output: Path, checkpoints: Checkpoints, done: int) -> int:
    """Copy the newest checkpoint if it is newer than ``done`` epochs. -> the epochs that are safe now"""
    newest = by_epoch(output)[-1:]
    if not newest or epoch_of(newest[0]) <= done:
        return done
    try:
        torch.load(newest[0], map_location="cpu", weights_only=False)  # made by the training; fails while it is still written
        checkpoints.save(epoch_of(newest[0]), newest)
    except Exception as e:  # the next look will do; this must not cost the training
        print(f"{newest[0].name} not kept yet: {e!r}", flush=True)
        return done
    return epoch_of(newest[0])


@contextmanager
def keeping(output: Path, checkpoints: Checkpoints | None, done: int) -> Iterator[None]:
    """train.py has no hook for its epochs, so a thread looks for new checkpoints while it runs."""
    if checkpoints is None:
        yield
        return
    stop = threading.Event()

    def look() -> None:
        safe = done
        while not stop.wait(LOOK_S):
            safe = keep_newest(output, checkpoints, safe)
        keep_newest(output, checkpoints, safe)

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def keep(output: Path) -> None:
    """Log what the training has left, also after a failure or a stop: hours of GPU time are in these files."""
    checkpoints = by_epoch(output)
    for path in checkpoints[-2:]:  # two: the last one is broken if the stop came while it was written
        mlflow.log_artifact(str(path), "weights")
    log_weights(checkpoints[:-3:-1])
    for path in (*output.glob("train_*.log"), *output.glob("eval/eval_with_train/epoch_*/val/result.pkl")):
        mlflow.log_artifact(str(path))


def clone(root: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()

    if root.exists():
        raise ValueError(f"{root} exists; use an empty --work-dir")
    root.mkdir(parents=True)
    git("init", "-q")
    git("fetch", "-q", "--depth", "1", openpcdet.REPOSITORY, openpcdet.COMMIT)
    git("checkout", "-q", "FETCH_HEAD")
    if (head := git("rev-parse", "HEAD")) != openpcdet.COMMIT:
        raise RuntimeError(f"OpenPCDet is at {head}, not {openpcdet.COMMIT}")


def read_planes(archive: Path, ids: Sequence[str]) -> dict[str, str]:
    """The road plane files of these scans, from the archive that OpenPCDet links to. -> scan -> text

    A file has three lines of header and then a, b, c, d of ax + by + cz + d = 0 in the rectified camera frame (y down)."""
    planes = {}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        if missing := [i for i in ids if f"planes/{i}.txt" not in names]:
            raise ValueError(f"{archive.name} has no road plane for {len(missing)} of {len(ids)} scans, e.g. {missing[:3]}")
        for i in ids:
            planes[i] = z.read(f"planes/{i}.txt").decode()
            try:
                a, b, c, d = (float(v) for v in planes[i].splitlines()[3].split())
            except (IndexError, ValueError) as e:
                raise ValueError(f"planes/{i}.txt does not hold four numbers in line 4") from e
            # a road: the normal has length 1 and is closer to the vertical than to anything else
            if not (math.isfinite(d) and abs(math.hypot(a, b, c) - 1) < 0.01 and abs(b) > 0.7):
                raise ValueError(f"planes/{i}.txt is not a road: {a} {b} {c} {d}")
    return planes


def lay_out(root: Path, kitti: Path, lists: dict[str, list[str]], planes: dict[str, str] | None = None) -> None:
    """``data/kitti`` of OpenPCDet: the KITTI folders as links, our split lists instead of the ones it ships, the road planes."""
    data = root / "data" / "kitti"
    if (data / "ImageSets").exists():
        shutil.rmtree(data / "ImageSets")
    (data / "ImageSets").mkdir(parents=True)
    for split, ids in lists.items():
        (data / "ImageSets" / f"{split}.txt").write_text("".join(f"{i}\n" for i in ids))
    if not (kitti / "training" / "velodyne").is_dir():
        raise FileNotFoundError(f"no point clouds in {kitti / 'training' / 'velodyne'}")
    if planes is None:
        (data / "training").symlink_to((kitti / "training").resolve())
        return
    # A folder of its own: the dataset may be read-only, and planes that it brings along must not be used instead of ours.
    (data / "training" / "planes").mkdir(parents=True)
    for folder in (kitti / "training").iterdir():
        if folder.name != "planes":
            (data / "training" / folder.name).symlink_to(folder.resolve())
    for i, text in planes.items():
        (data / "training" / "planes" / f"{i}.txt").write_text(text)


def write_config(tools: Path, intensity: bool = True, road_planes: bool = False) -> Path:
    """The published PointPillar config, on demand without the road planes or without the intensity of the points."""
    config = yaml.safe_load((tools / MODEL_YAML).read_text())
    augmentations = config["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]
    sampling = [a for a in augmentations if a["NAME"] == "gt_sampling" and a.get("USE_ROAD_PLANE") is True]
    if len(sampling) != 1:
        raise openpcdet.PatchError(f"{MODEL_YAML}: expected one gt_sampling that uses road planes")
    sampling[0]["USE_ROAD_PLANE"] = road_planes
    measured = ["x", "y", "z", "intensity"]
    config["DATA_CONFIG"]["POINT_FEATURE_ENCODING"] = {
        "encoding_type": "absolute_coordinates_encoding", "src_feature_list": measured,
        "used_feature_list": measured if intensity else measured[:3],
    }
    path = tools / CONFIG_YAML
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def evaluate(root: Path, result_pkl: Path) -> dict[str, float]:
    """AP40 of the predictions train.py saved for val, per class, metric and difficulty."""
    sys.path.insert(0, str(root))
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval

    # Both pickles were written by this process's own steps a moment ago.
    infos = pickle.loads((root / "data" / "kitti" / "kitti_infos_val.pkl").read_bytes())
    detections = pickle.loads(result_pkl.read_bytes())
    if [d["frame_id"] for d in detections] != [i["point_cloud"]["lidar_idx"] for i in infos]:
        raise ValueError("the predictions are not those of the val frames, in order")
    _, values = kitti_eval.get_official_eval_result([i["annos"] for i in infos], detections, list(CLASSES))
    return metrics_of(values)


def metrics_of(values: dict) -> dict[str, float]:
    """OpenPCDet's ``Car_3d/moderate_R40`` -> ``AP40_3d_Car_moderate``; 2D boxes and orientation are left out."""
    return {f"AP40_{m}_{c}_{d}": float(values[f"{c}_{m}/{d}_R40"])
            for c in CLASSES for m in ("3d", "bev") for d in ("easy", "moderate", "hard")}


def train(args: argparse.Namespace) -> str:
    toolkit = check_toolkit()
    kitti = resolve_dataset_root("kitti", args.kitti_root)
    adapters = {s: KITTIDetectionAdapter(root=kitti, split=s, profile="local-gpu") for s in ("train", "val")}
    lists = {s: a.list_sequences() for s, a in adapters.items()}  # raises if the official lists overlap
    if args.smoke:
        lists = {s: ids[:SMOKE_FRAMES] for s, ids in lists.items()}
    epochs = args.epochs or (1 if args.smoke else None)
    planes = read_planes(args.road_planes, [i for ids in lists.values() for i in ids]) if args.road_planes else None

    work = args.work_dir.expanduser().resolve()
    root, tools = work / "OpenPCDet", work / "OpenPCDet" / "tools"
    clone(root)
    openpcdet.apply(root)
    openpcdet.set_seed(root, args.seed)
    build_s = run(["build_ops.py", "build_ext", "--inplace"], root, root)
    run(["-c", CHECK_OVERLAP], root, root)
    lay_out(root, kitti, lists, planes)
    config = write_config(tools, intensity=not args.no_intensity, road_planes=planes is not None)
    loaded = yaml.safe_load(config.read_text())
    run(["-c", CHECK_POINTS, CONFIG_YAML, ",".join(loaded["DATA_CONFIG"]["POINT_FEATURE_ENCODING"]["used_feature_list"])], tools, root)
    settings = loaded["OPTIMIZATION"]
    epochs, batch = epochs or settings["NUM_EPOCHS"], args.batch_size or settings["BATCH_SIZE_PER_GPU"]

    smoke = args.smoke
    planes_sha256 = hashlib.sha256(args.road_planes.read_bytes()).hexdigest() if planes else "none"
    output = root / "output" / "kitti_models" / Path(CONFIG_YAML).stem / "apcl"
    checkpoints = Checkpoints.from_env(key_of({
        "openpcdet": openpcdet.COMMIT, "config": hash_config_file(config), "epochs": epochs, "batch": batch, "lists": lists,
        "planes": planes_sha256, "seed": args.seed, "scans": os.getenv("APCL_VELODYNE_MANIFEST_SHA256"),
    }))
    resumed = checkpoints.restore(output / "ckpt") if checkpoints else 0
    if resumed:
        print(f"going on after epoch {resumed}", flush=True)
    name = "pointpillar" + ("-no-intensity" if args.no_intensity else "") + ("-road-planes" if planes else "") + f"-seed{args.seed}" + ("-smoke" if smoke else "")
    with start_apcl_run(
        SMOKE_EXPERIMENT if smoke else EXPERIMENT, name, track="A",
        dataset="kitti", split="train", source="fixture" if smoke else "real",
        tags={"resumed_from_epoch": str(resumed)} if resumed else None,
    ) as active:  # fmt: skip
        log_required_params(split_hash=adapters["train"].compute_split_hash(), seed=args.seed, dataset_id="kitti",
                            profile="local-gpu", model_config_hash=hash_config_file(config))  # fmt: skip
        mlflow.log_params({
            "val_split_hash": adapters["val"].compute_split_hash(), "model": "pointpillar", "epochs": epochs,
            "batch_size": batch, "train_frames": len(lists["train"]), "val_frames": len(lists["val"]),
            "openpcdet_commit": openpcdet.COMMIT, "road_planes": planes is not None, "pretrained": False, "cuda_toolkit": toolkit,
            "intensity": not args.no_intensity,
            "road_planes_sha256": planes_sha256,
            "subset": f"first {SMOKE_FRAMES} of each list" if smoke else "none",  # split_hash is that of the full list
            "velodyne_manifest_sha256": os.getenv("APCL_VELODYNE_MANIFEST_SHA256", "not checked"),
        })  # fmt: skip
        mlflow.set_tags({"eval_protocol": PROTOCOL + (" — smoke subset, not a result" if smoke else ""),
                         "git_commit": os.getenv("APCL_GIT_COMMIT", "unknown")})
        mlflow.log_artifact(str(config))

        seconds = {"build_ops": build_s}
        seconds["create_infos"] = run(
            ["-m", "pcdet.datasets.kitti.kitti_dataset", "create_kitti_infos", "tools/cfgs/dataset_configs/kitti_dataset.yaml"],
            root, root)
        try:
            with keeping(output, checkpoints, resumed):  # train.py goes on from the newest file in ckpt/ by itself
                seconds["train_and_predict"] = run(
                    ["train.py", "--cfg_file", CONFIG_YAML, "--batch_size", str(batch), "--epochs", str(epochs),
                     "--workers", str(args.workers), "--fix_random_seed", "--wo_gpu_stat", "--num_epochs_to_eval", "0",
                     "--max_ckpt_save_num", "3", "--extra_tag", "apcl"], tools, root, args.max_hours)
        finally:
            mlflow.log_metrics({f"seconds_{k}": v for k, v in seconds.items()})
            keep(output)

        metrics = evaluate(root, output / "eval" / "eval_with_train" / f"epoch_{epochs}" / "val" / "result.pkl")
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"protocol": PROTOCOL, "smoke": smoke, "metrics": metrics}, "evaluation.json")
    if smoke:
        print("smoke run: the pipeline works; its AP values are not results")
    return active.info.run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path, help="OpenPCDet, its data index and checkpoints, outside the repo")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_FRAMES} frames of each list, one epoch")
    ap.add_argument("--epochs", type=int, default=None, help="default: the config file (smoke: 1)")
    ap.add_argument("--no-intensity", action="store_true",
                    help="only x, y, z: a simulated intensity says nothing about the real one, and a model relies on it")
    ap.add_argument("--road-planes", type=Path, default=None, metavar="ZIP",
                    help="train_planes.zip, linked in docs/GETTING_STARTED.md of OpenPCDet: sampled boxes are put on the road")
    ap.add_argument("--seed", type=int, default=openpcdet.SEED)
    ap.add_argument("--batch-size", type=int, default=None, help="default: the config file")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=9.5, help="stop the training then and keep its last checkpoint")
    ap.add_argument("--kitti-root", default=None)
    print(f"run id: {train(ap.parse_args(argv))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
