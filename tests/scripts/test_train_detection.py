"""scripts/train_detection.py on a tiny synthetic KITTI fixture (CPU, no real data, fake trainer)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load("smoke_train_detection")
td = _load("train_detection")


@pytest.fixture
def kitti(tmp_path):
    root = tmp_path / "kitti"
    smoke.make_fixture(root, n_train=6, n_val=3)
    return root


@pytest.fixture
def weights(tmp_path):
    d = tmp_path / "weights"
    d.mkdir()
    for m in ("yolov8n", "yolo11n"):
        (d / f"{m}.pt").write_bytes(m.encode())
    return d


class FakeTrainer:
    calls: list = []
    active = 0
    max_active = 0

    def __init__(self, model_name, profile):
        self.model_name, self.profile = model_name, profile

    def train(self, **kw):
        FakeTrainer.active += 1
        FakeTrainer.max_active = max(FakeTrainer.max_active, FakeTrainer.active)
        FakeTrainer.calls.append({"model": self.model_name, "profile": self.profile, **kw})
        FakeTrainer.active -= 1
        return SimpleNamespace(run_id=f"rid-{self.model_name}", metrics={"mAP50": 0.5}, duration_s=3.0)


@pytest.fixture(autouse=True)
def fake_trainer(monkeypatch):
    FakeTrainer.calls, FakeTrainer.active, FakeTrainer.max_active = [], 0, 0
    monkeypatch.setattr(td, "YOLOTrainer", FakeTrainer)
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: True)


def _argv(tmp_path, kitti, weights, *extra):
    return ["--kitti-root", str(kitti), "--yolo-out", str(tmp_path / "yolo"),
            "--weights-dir", str(weights), "--mlflow-uri", f"sqlite:///{tmp_path / 'm.db'}", *extra]


def test_trains_both_models_sequentially_with_hashes_and_weights(tmp_path, kitti, weights, capsys):
    assert td.main(_argv(tmp_path, kitti, weights, "--epochs", "3")) == 0
    assert [c["model"] for c in FakeTrainer.calls] == ["yolov8n", "yolo11n"]
    assert FakeTrainer.max_active == 1
    c = FakeTrainer.calls[0]
    assert c["experiment_name"] == "apcl/track-a/kitti-detection"
    assert c["source"] == "real" and c["profile"] == "local-gpu" and c["seed"] == 42
    assert c["split_hash"] != c["val_split_hash"]
    assert c["weights"] == weights / "yolov8n.pt"
    assert c["extra_params"] == {"epochs": 3}
    assert Path(c["config_path"]).name == "yolov8n_kitti.yaml"
    assert Path(c["dataset_yaml"]).is_file()
    out = capsys.readouterr().out
    assert "run_id=rid-yolov8n" in out and "val_mAP50=0.5000" in out and "duration=3s" in out


def test_local_gpu_uses_full_split_not_dev_cap(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    s = td.dataset_stats(tmp_path / "yolo")
    assert s["train"]["images"] == 6 and s["val"]["images"] == 3  # > local-dev cap of 5 for train
    assert s["train"]["labels"] == 6


def test_hashes_match_adapter(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights))
    from datasets.adapters.kitti.adapter import KITTIDetectionAdapter
    c = FakeTrainer.calls[0]
    assert c["split_hash"] == KITTIDetectionAdapter(root=kitti, split="train", profile="local-gpu").compute_split_hash()
    assert c["val_split_hash"] == KITTIDetectionAdapter(root=kitti, split="val", profile="local-gpu").compute_split_hash()


def test_images_are_symlinks(tmp_path, kitti, weights):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert all(p.is_symlink() for p in (tmp_path / "yolo" / "images" / "train").glob("*.png"))


def test_dry_run_does_not_train_and_writes_manifest(tmp_path, kitti, weights, capsys):
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    assert FakeTrainer.calls == []
    m = json.loads((tmp_path / "yolo" / td.MANIFEST_NAME).read_text())
    assert m["counts"] == {"train": 6, "val": 3}
    assert "dry-run" in capsys.readouterr().out


def test_dataset_reused_when_manifest_matches(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    marker = tmp_path / "yolo" / "labels" / "train" / "marker.keep"
    marker.write_text("x")
    capsys.readouterr()
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert "reused" in capsys.readouterr().out
    assert marker.exists()


def test_dataset_rebuilt_when_split_changes(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    (kitti / "ImageSets" / "val.txt").write_text("000008\n")  # was 000006..000008
    capsys.readouterr()
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    assert "rebuilt" in capsys.readouterr().out
    assert td.dataset_stats(tmp_path / "yolo")["val"]["labels"] == 1


def test_no_cuda_on_local_gpu_exits_nonzero(tmp_path, kitti, weights, monkeypatch):
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: False)
    assert td.main(_argv(tmp_path, kitti, weights)) == td.EXIT_NO_CUDA
    assert FakeTrainer.calls == []


def test_dry_run_allowed_without_cuda(tmp_path, kitti, weights, monkeypatch):
    monkeypatch.setattr(td.torch.cuda, "is_available", lambda: False)
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0


def test_missing_mlflow_uri_fails_clearly(tmp_path, kitti, weights, monkeypatch, capsys):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    argv = [a for a in _argv(tmp_path, kitti, weights)[:-2]]
    assert td.main(argv) == td.EXIT_USAGE
    assert "MLFLOW_TRACKING_URI" in capsys.readouterr().err


def test_missing_weights_file_is_usage_error(tmp_path, kitti, weights, capsys):
    (weights / "yolo11n.pt").unlink()
    assert td.main(_argv(tmp_path, kitti, weights)) == td.EXIT_USAGE
    assert "yolo11n.pt" in capsys.readouterr().err
    assert FakeTrainer.calls == []


def test_yolo_out_inside_repo_rejected(tmp_path, kitti, weights):
    argv = _argv(tmp_path, kitti, weights, "--dry-run")
    argv[argv.index("--yolo-out") + 1] = str(td.REPO_ROOT / "yolo_tmp")
    assert td.main(argv) == td.EXIT_USAGE
    assert not (td.REPO_ROOT / "yolo_tmp").exists()


def test_single_model_failure_is_reported_and_nonzero(tmp_path, kitti, weights, monkeypatch, capsys):
    def boom(self, **kw):
        raise RuntimeError("oom")
    monkeypatch.setattr(FakeTrainer, "train", boom)
    assert td.main(_argv(tmp_path, kitti, weights, "--models", "yolov8n")) == 1
    assert "FAILED RuntimeError: oom" in capsys.readouterr().out


def test_experiment_tags_and_loader_options_reach_the_trainer(tmp_path, kitti, weights):
    rc = td.main(_argv(tmp_path, kitti, weights, "--models", "yolo11n", "--epochs", "3", "--workers", "2",
                        "--no-cache",
                        "--experiment", "apcl/track-a/kitti-trainjob", "--tag", "runtime=trainjob"))
    assert rc == 0
    (call,) = FakeTrainer.calls
    assert call["extra_params"] == {"epochs": 3, "workers": 2, "cache": False}
    assert call["experiment_name"] == "apcl/track-a/kitti-trainjob"
    assert call["tags"] == {"runtime": "trainjob"}


@pytest.mark.parametrize("extra", [
    ("--tag", "novalue"), ("--tag", "=x"), ("--tag", "a=1", "--tag", "a=2"), ("--tag", "source=fixture"),
    ("--tag", "promotion=true"),
])
def test_bad_or_reserved_tag_is_a_usage_error(tmp_path, kitti, weights, extra):
    assert td.main(_argv(tmp_path, kitti, weights, *extra)) == 2
    assert not FakeTrainer.calls


def test_labels_of_the_fixed_size_version_are_rebuilt(tmp_path, kitti, weights, capsys):
    """Manifest version 1 marks labels that were normalised with a wrong image size."""
    out = tmp_path / "yolo"
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    label = next((out / "labels" / "train").glob("*.txt"))
    good, before = label.read_text(), td.labels_sha256(out, "train")
    label.write_text("0 0.1 0.1 0.1 0.1")
    assert td.labels_sha256(out, "train") != before
    manifest = out / td.MANIFEST_NAME
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"version": 1}))
    capsys.readouterr()
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0
    assert "rebuilt" in capsys.readouterr().out
    assert label.read_text() == good and td.labels_sha256(out, "train") == before


def test_label_hashes_reach_the_trainer(tmp_path, kitti, weights):
    assert td.main(_argv(tmp_path, kitti, weights)) == 0
    out = tmp_path / "yolo"
    assert FakeTrainer.calls[0]["data_params"] == {
        "train_labels_sha256": td.labels_sha256(out, "train"), "val_labels_sha256": td.labels_sha256(out, "val"),
    }


def test_directory_that_is_not_ours_is_left_alone(tmp_path, kitti, weights, capsys):
    photo = tmp_path / "yolo" / "images" / "photo.png"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"x")
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 2
    assert photo.read_bytes() == b"x"
    assert "refusing to replace" in capsys.readouterr().err


def test_interrupted_build_is_replaced(tmp_path, kitti, weights, monkeypatch):
    real = td.KITTIYOLOAdapter.build
    monkeypatch.setattr(td.KITTIYOLOAdapter, "build", lambda self: (real(self), 1 / 0))
    with pytest.raises(ZeroDivisionError):
        td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    monkeypatch.setattr(td.KITTIYOLOAdapter, "build", real)
    assert td.main(_argv(tmp_path, kitti, weights, "--dry-run")) == 0


def test_fixture_labels_match_the_drawn_boxes(tmp_path, kitti, weights):
    """Labels in another scale than the image would be cut to slivers at the image edge."""
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    lines = [ln for p in (tmp_path / "yolo" / "labels").rglob("*.txt") for ln in p.read_text().splitlines()]
    assert lines
    for w, h in (map(float, ln.split()[3:]) for ln in lines):
        assert min(w, h) >= 20 / smoke.IMG - 1e-3 and max(w, h) <= 50 / smoke.IMG + 1e-3


@pytest.mark.parametrize("where", ["kitti", "kitti/yolo", "."])
def test_output_is_kept_out_of_the_raw_data(tmp_path, kitti, weights, capsys, where):
    argv = _argv(tmp_path, kitti, weights, "--dry-run")
    argv[argv.index("--yolo-out") + 1] = str(tmp_path / where)
    before = sorted(p for p in tmp_path.rglob("*"))
    assert td.main(argv) == 2
    assert "separate from the KITTI data" in capsys.readouterr().err
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_dataset_of_another_kitti_copy_is_rebuilt(tmp_path, kitti, weights, capsys):
    td.main(_argv(tmp_path, kitti, weights, "--dry-run"))
    other = tmp_path / "copy"
    kitti.rename(other)
    capsys.readouterr()
    assert td.main(_argv(tmp_path, other, weights, "--dry-run")) == 0
    assert "rebuilt" in capsys.readouterr().out
