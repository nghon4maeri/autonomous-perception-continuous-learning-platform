"""scripts/train_det3d.py without OpenPCDet, CUDA or point clouds."""

import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
import torch
import yaml

from scripts import train_det3d as det3d
from src.common import checkpoints as cp


def _toolkit(monkeypatch, release, cuda=True, nvcc="/usr/local/cuda/bin/nvcc"):
    monkeypatch.setattr(det3d.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(det3d.torch.cuda, "get_device_name", lambda i: "T4")
    monkeypatch.setattr(det3d.torch.version, "cuda", "12.1")
    monkeypatch.setattr(det3d.shutil, "which", lambda *a, **k: nvcc)
    out = f"nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release {release}, V{release}.1"
    monkeypatch.setattr(det3d.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))


def test_compiler_must_match_the_cuda_of_torch(monkeypatch):
    _toolkit(monkeypatch, "12.5")
    assert det3d.check_toolkit() == "12.5"
    for kwargs, message in ({"release": "11.8"}, "does not match"), ({"release": "12.1", "nvcc": None}, "no nvcc"), (
            {"release": "12.1", "cuda": False}, "need a GPU"):  # fmt: skip
        _toolkit(monkeypatch, **kwargs)
        with pytest.raises(RuntimeError, match=message):
            det3d.check_toolkit()


def test_compiler_of_cuda_home_comes_before_the_one_on_the_path(monkeypatch, tmp_path):
    asked = []
    _toolkit(monkeypatch, "12.4")
    monkeypatch.setattr(det3d.shutil, "which", lambda name, path=None: asked.append(path) or f"{path}/{name}")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    assert det3d.check_toolkit() == "12.4" and asked == [f"{tmp_path}/bin"]


TRAIN = "set_random_seed(666 + cfg.LOCAL_RANK)\nseed=666 if args.fix_random_seed else None\n"


def _upstream(root):
    """The files of OpenPCDet that the script reads or replaces."""
    (root / "data/kitti/ImageSets").mkdir(parents=True)
    (root / "data/kitti/ImageSets/test.txt").write_text("999999\n")
    model = root / "tools" / det3d.MODEL_YAML
    model.parent.mkdir(parents=True)
    model.write_text(yaml.safe_dump({
        "DATA_CONFIG": {"DATA_AUGMENTOR": {"AUG_CONFIG_LIST": [{"NAME": "gt_sampling", "USE_ROAD_PLANE": True}]}},
        "OPTIMIZATION": {"BATCH_SIZE_PER_GPU": 4, "NUM_EPOCHS": 80},
    }))  # fmt: skip
    (root / "tools/train.py").write_text(TRAIN)


def test_openpcdet_gets_our_lists_and_no_road_planes(tmp_path):
    root, kitti = tmp_path / "OpenPCDet", tmp_path / "kitti"
    _upstream(root)
    with pytest.raises(FileNotFoundError, match="point clouds"):
        det3d.lay_out(root, kitti, {"train": ["000000"]})
    (kitti / "training/velodyne").mkdir(parents=True)
    det3d.lay_out(root, kitti, {"train": ["000000", "000003"], "val": ["000001"]})
    assert sorted(p.name for p in (root / "data/kitti/ImageSets").iterdir()) == ["train.txt", "val.txt"]
    assert (root / "data/kitti/ImageSets/train.txt").read_text() == "000000\n000003\n"
    assert (root / "data/kitti/training/velodyne").is_dir()
    config = det3d.write_config(root / "tools")
    assert yaml.safe_load(config.read_text())["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]["USE_ROAD_PLANE"] is False
    (root / "tools" / det3d.MODEL_YAML).write_text(config.read_text())
    with pytest.raises(det3d.openpcdet.PatchError, match="road planes"):
        det3d.write_config(root / "tools")


PLANE = "# Matrix\nWIDTH 4\nHEIGHT 1\n-7.05e-03 -9.998e-01 -1.98e-02 1.68e+00\n"


def _planes(path, texts):
    with zipfile.ZipFile(path, "w") as z:
        for scan, text in texts.items():
            z.writestr(f"planes/{scan}.txt", text)
    return path


def test_openpcdet_gets_the_road_planes_of_the_archive_and_not_those_of_the_dataset(tmp_path):
    root, kitti = tmp_path / "OpenPCDet", tmp_path / "kitti"
    _upstream(root)
    for name in ("velodyne", "calib", "planes"):
        (kitti / "training" / name).mkdir(parents=True)
    (kitti / "training/planes/000000.txt").write_text("old")
    planes = det3d.read_planes(_planes(tmp_path / "p.zip", {"000000": PLANE, "000007": PLANE}), ["000000"])
    det3d.lay_out(root, kitti, {"train": ["000000"]}, planes)
    training = root / "data/kitti/training"
    assert sorted(p.name for p in training.iterdir()) == ["calib", "planes", "velodyne"]
    assert [p.name for p in (training / "planes").iterdir()] == ["000000.txt"]
    assert (training / "planes/000000.txt").read_text() == PLANE
    assert (kitti / "training/planes/000000.txt").read_text() == "old"
    config = yaml.safe_load(det3d.write_config(root / "tools", road_planes=True).read_text())
    assert config["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]["USE_ROAD_PLANE"] is True


@pytest.mark.parametrize(("line", "message"), [
    ("0 -1 0", "four numbers"), ("0 -1 0 x", "four numbers"), ("0 -1 0 nan", "not a road"), ("nan -1 0 1.6", "not a road"),
    ("0 -2 0 1.6", "not a road"), ("1 0 0 1.6", "not a road"),
])
def test_file_that_is_no_road_plane_is_refused(tmp_path, line, message):
    archive = _planes(tmp_path / "p.zip", {"000000": f"# Matrix\nWIDTH 4\nHEIGHT 1\n{line}\n"})
    with pytest.raises(ValueError, match=message):
        det3d.read_planes(archive, ["000000"])


def test_scan_without_a_road_plane_stops_before_the_training(tmp_path):
    with pytest.raises(ValueError, match="no road plane for 1 of 2 scans"):
        det3d.read_planes(_planes(tmp_path / "p.zip", {"000000": PLANE}), ["000000", "000001"])


@pytest.mark.parametrize("intensity", [True, False])
def test_config_names_what_a_point_has(tmp_path, intensity):
    _upstream(tmp_path)
    points = yaml.safe_load(det3d.write_config(tmp_path / "tools", intensity).read_text())["DATA_CONFIG"]["POINT_FEATURE_ENCODING"]
    assert points["src_feature_list"] == ["x", "y", "z", "intensity"]
    assert points["used_feature_list"] == ["x", "y", "z"] + ["intensity"] * intensity


def test_metrics_are_ap40_in_3d_and_bev_only():
    values = {f"{c}_{m}/{d}_R40": 1.5 for c in det3d.CLASSES for m in ("3d", "bev", "image", "aos")
              for d in ("easy", "moderate", "hard")}  # fmt: skip
    metrics = det3d.metrics_of(values)
    assert len(metrics) == 18 and metrics["AP40_bev_Cyclist_hard"] == 1.5


def _checkpoint() -> bytes:
    """As OpenPCDet stores it: the state of the optimizer holds numbers of numpy, which a safe load refuses."""
    out = io.BytesIO()
    torch.save({"model_state": {"w": torch.ones(2)}, "optimizer_state": {"lr": np.float64(0.1)}}, out)
    return out.getvalue()


def _prepare(tmp_path, monkeypatch, fails=False):
    """The steps of OpenPCDet replaced by the files they leave. -> the commands, filled while the script runs"""
    kitti = tmp_path / "data/kitti/object"
    (kitti / "training/velodyne").mkdir(parents=True)
    (kitti / "ImageSets").mkdir()
    (kitti / "ImageSets/train.txt").write_text("".join(f"{i:06d}\n" for i in range(100)))
    (kitti / "ImageSets/val.txt").write_text("".join(f"{i:06d}\n" for i in range(100, 170)))
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setattr(det3d, "check_toolkit", lambda: "12.1")
    monkeypatch.setattr(det3d, "clone", _upstream)
    monkeypatch.setattr(det3d.openpcdet, "apply", lambda root: None)
    commands = []

    def run(command, cwd, root, hours=None):
        commands.append(command)
        if command[0] == "train.py":
            epochs = command[command.index("--epochs") + 1]
            output = root / "output/kitti_models/pointpillar_apcl/apcl"
            (output / "ckpt").mkdir(parents=True)
            for epoch in {9, 10, int(epochs)} if fails else {int(epochs)}:
                (output / "ckpt" / f"checkpoint_epoch_{epoch}.pth").write_bytes(b"cut off" if fails and epoch == 10 else _checkpoint())
            result = output / f"eval/eval_with_train/epoch_{epochs}/val/result.pkl"
            result.parent.mkdir(parents=True)
            result.write_bytes(b"r")
            assert hours == 9.5
            if fails:
                raise det3d.subprocess.TimeoutExpired("train.py", 1)
        return 1.0

    monkeypatch.setattr(det3d, "run", run)
    monkeypatch.setattr(det3d, "evaluate", lambda root, result: {"AP40_3d_Car_moderate": 0.0})
    return commands


def test_stopped_training_keeps_its_last_checkpoints(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch, fails=True)
    with pytest.raises(det3d.subprocess.TimeoutExpired):
        det3d.main(["--work-dir", str(tmp_path / "work"), "--epochs", "8"])
    client = mlflow.tracking.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    (found,) = client.search_runs([client.get_experiment_by_name(det3d.EXPERIMENT).experiment_id])
    assert found.info.status == "FAILED"
    # the last two by number: as text, epoch 8 would come after epoch 10
    assert [a.path for a in client.list_artifacts(found.info.run_id, "weights")] == [
        "weights/checkpoint_epoch_10.pth", "weights/checkpoint_epoch_9.pth", "weights/weights.pth"]
    weights = client.download_artifacts(found.info.run_id, "weights/weights.pth", str(tmp_path))
    assert torch.load(weights, weights_only=True)["epoch"] == 9  # the last one was cut off
    assert "result.pkl" in {a.path for a in client.list_artifacts(found.info.run_id)}


def test_lost_training_goes_on_from_its_last_good_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv(cp.ENV, str(tmp_path / "keep"))
    _prepare(tmp_path, monkeypatch, fails=True)
    monkeypatch.setattr(det3d, "LOOK_S", 0.01)
    output = tmp_path / "work/OpenPCDet/output/kitti_models/pointpillar_apcl/apcl"
    first = det3d.run

    def run(command, cwd, root, hours=None):
        try:
            return first(command, cwd, root, hours)
        finally:
            if command[0] == "train.py":
                (output / "ckpt/checkpoint_epoch_10.pth").unlink()  # the one that is cut off; 9 is good

    monkeypatch.setattr(det3d, "run", run)
    arguments = ["--epochs", "12", "--work-dir"]
    with pytest.raises(det3d.subprocess.TimeoutExpired):
        det3d.main([*arguments, str(tmp_path / "work")])
    assert cp.read_state(tmp_path / "keep" / cp.ARCHIVE)["epoch"] == 12

    kept = cp.Checkpoints(tmp_path / "keep", cp.read_state(tmp_path / "keep" / cp.ARCHIVE)["key"])
    kept.save(9, [output / "ckpt/checkpoint_epoch_9.pth"])  # as if the machine had been lost earlier
    _prepare_again = []

    def second(command, cwd, root, hours=None):
        if command[0] == "train.py":
            _prepare_again.extend(p.name for p in (tmp_path / "new/OpenPCDet/output/kitti_models/pointpillar_apcl/apcl/ckpt").iterdir())
        return 1.0

    monkeypatch.setattr(det3d, "run", second)
    det3d.main([*arguments, str(tmp_path / "new")])
    assert _prepare_again == ["checkpoint_epoch_9.pth"]
    client = mlflow.tracking.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = client.search_runs([client.get_experiment_by_name(det3d.EXPERIMENT).experiment_id])
    assert [r.data.tags.get("resumed_from_epoch") for r in runs] == ["9", None]
    with pytest.raises(ValueError, match="other settings"):
        det3d.main(["--epochs", "13", "--work-dir", str(tmp_path / "third")])


def test_seed_reaches_the_training_and_its_record(tmp_path, monkeypatch):
    monkeypatch.setenv(cp.ENV, str(tmp_path / "keep"))
    _prepare(tmp_path, monkeypatch)
    det3d.main(["--work-dir", str(tmp_path / "work"), "--seed", "1666"])
    train = (tmp_path / "work/OpenPCDet/tools/train.py").read_text()
    assert train == TRAIN.replace("666", "1666")
    client = mlflow.tracking.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    (found,) = client.search_runs([client.get_experiment_by_name(det3d.EXPERIMENT).experiment_id])
    assert found.data.params["seed"] == "1666" and found.info.run_name.endswith("-seed1666")
    with pytest.raises(ValueError, match="other settings"):  # the checkpoint of another seed is not continued
        det3d.main(["--work-dir", str(tmp_path / "other")])


def test_checkpoint_that_is_still_written_is_not_kept(tmp_path):
    (tmp_path / "ckpt").mkdir()
    kept = cp.Checkpoints(tmp_path / "keep", "k")
    assert det3d.keep_newest(tmp_path, kept, 0) == 0
    (tmp_path / "ckpt/checkpoint_epoch_2.pth").write_bytes(_checkpoint()[:200])
    assert det3d.keep_newest(tmp_path, kept, 1) == 1 and not (tmp_path / "keep").exists()
    (tmp_path / "ckpt/checkpoint_epoch_2.pth").write_bytes(_checkpoint())
    assert det3d.keep_newest(tmp_path, kept, 1) == 2 == det3d.keep_newest(tmp_path, kept, 2)


@pytest.mark.parametrize("smoke", [True, False])
def test_run_is_logged_with_what_the_rules_require(tmp_path, monkeypatch, smoke):
    commands = _prepare(tmp_path, monkeypatch)
    planes = _planes(tmp_path / "p.zip", {f"{i:06d}": PLANE for i in range(170)})
    args = ["--work-dir", str(tmp_path / "work")] + (["--smoke", "--no-intensity", "--road-planes", str(planes)] if smoke else [])
    assert det3d.main(args) == 0

    client = mlflow.tracking.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(det3d.SMOKE_EXPERIMENT if smoke else det3d.EXPERIMENT)
    (found,) = client.search_runs([experiment.experiment_id])
    params, tags = found.data.params, found.data.tags
    assert found.info.status == "FINISHED"
    assert {"split_hash", "seed", "hardware", "dataset_id", "profile", "model_config_hash"} <= set(params)
    assert (tags["track"], tags["dataset"], tags["split"], tags["source"]) == ("A", "kitti", "train", "fixture" if smoke else "real")
    assert (params["train_frames"], params["val_frames"], params["epochs"]) == (("64", "64", "1") if smoke else ("100", "70", "80"))
    assert found.data.metrics["AP40_3d_Car_moderate"] == 0.0
    assert {a.path for a in client.list_artifacts(found.info.run_id)} == {
        "evaluation.json", "pointpillar_apcl.yaml", "result.pkl", "weights"}
    assert params["road_planes"] == str(smoke) and ("road-planes" in found.info.run_name) is smoke
    assert params["road_planes_sha256"] == (hashlib.sha256(planes.read_bytes()).hexdigest() if smoke else "none")
    config = yaml.safe_load(Path(client.download_artifacts(found.info.run_id, "pointpillar_apcl.yaml", str(tmp_path))).read_text())
    assert config["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]["USE_ROAD_PLANE"] is smoke
    laid_out = tmp_path / "work/OpenPCDet/data/kitti/training/planes"
    assert (len(list(laid_out.iterdir())) == 128) if smoke else not laid_out.exists()  # 64 of each list
    assert params["intensity"] == str(not smoke) and ("no-intensity" in found.info.run_name) is smoke
    weights = client.download_artifacts(found.info.run_id, "weights/weights.pth", str(tmp_path))
    assert torch.load(weights, weights_only=True)["model_state"]["w"].tolist() == [1, 1]
    assert [c[0] for c in commands] == ["build_ops.py", "-c", "-c", "-m", "train.py"]
    assert commands[2][-1] == ("x,y,z" if smoke else "x,y,z,intensity")
    assert ("not a result" in tags["eval_protocol"]) is smoke
