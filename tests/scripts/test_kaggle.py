"""scripts/kaggle_job.py and scripts/kaggle_entry.py without network, Kaggle or GPU."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest

from scripts import kaggle_entry as entry
from scripts import kaggle_job as job


@pytest.fixture(params=["{name}", "datasets/owner/{name}"])  # Kaggle has used both
def mounted(tmp_path, request):
    """The attached datasets as Kaggle shows them."""
    root = tmp_path / "input"

    def folder(name):
        return root / request.param.format(name=name)

    files = {
        "bundle": ["job.json", "inputs/ImageSets/train.txt"],
        "kitti-3d": ["training/image_2/000001.png", "training/label_2/000001.txt", "training/calib/000001.txt",
                     "devkit_object/mapping/train_rand.txt"],
        "tracking": ["kitti_tracking/training/image_02/0000/000001.png"],
    }
    for name, paths in files.items():
        for p in paths:
            (folder(name) / p).parent.mkdir(parents=True, exist_ok=True)
            (folder(name) / p).write_text(p)
    return root


LABELS = "kitti/tracking/training/label_02/0000.txt"
TRAIN = "scripts/train_detection.py --yolo-out {work}/yolo"
EXPECTED = ("kitti/object/training/image_2/000001.png", "kitti/object/training/label_2/000001.txt",
            "kitti/object/training/calib/000001.txt", "kitti/object/devkit/mapping/train_rand.txt",
            "kitti/object/ImageSets/train.txt", "kitti/tracking/training/image_02/0000/000001.png")


def test_links_give_the_layout_of_the_adapters(mounted, tmp_path):
    data = tmp_path / "data"
    entry.link_kitti(mounted, entry.find(mounted, "job.json"), data)
    assert all((data / p).is_file() for p in EXPECTED)


def test_missing_dataset_is_named(mounted):
    with pytest.raises(FileNotFoundError, match="velodyne"):
        entry.find(mounted, "training/velodyne")


def test_changed_or_missing_kitti_file_stops_the_notebook(tmp_path):
    (tmp_path / "a").write_text("a")
    good = hashlib.sha256(b"a").hexdigest()
    entry.verify(tmp_path, {"a": good})
    for wrong in ({"a": "0" * 64}, {"a": good, "b": good}):
        with pytest.raises(SystemExit, match="1 of"):
            entry.verify(tmp_path, wrong)


def test_queue_goes_on_after_a_failure_and_fills_the_placeholders(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "WORK", tmp_path)
    app = tmp_path / "app"
    app.mkdir()
    (app / "a.py").write_text("import os, sys; print(sys.argv[1:], os.environ['CUDA_VISIBLE_DEVICES']); sys.exit(len(sys.argv) - 2)")
    commands = [["a.py", "{weights}", "x"], ["a.py", "{work}"]]
    done = []
    entry.run_queue(0, commands, Path(sys.executable), app, {}, tmp_path, done.append)
    assert [(r["gpu"], r["command"], r["exit_code"]) for r in done] == [(0, commands[0], 1), (0, commands[1], 0)]
    assert (tmp_path / "gpu0-1.log").read_text().strip() == f"['{tmp_path / 'gpu0-1'}'] 0"


def test_notebook_needs_only_the_standard_library():
    tree = ast.parse(Path(entry.__file__).read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert {n.split(".")[0] for n in names} <= sys.stdlib_module_names


@pytest.fixture
def kitti(tmp_path, monkeypatch):
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(job, "folder_of", lambda name: tmp_path / "jobs" / name)
    for p in EXPECTED + ("kitti/object/ImageSets/val.txt", "weights/yolo11n.pt", LABELS):
        (tmp_path / "data" / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "data" / p).write_text(p)
    real = job.git
    monkeypatch.setattr(job, "git", lambda *a: "" if a[0] == "status" else real(*a))
    return tmp_path


def _manifest(tmp_path):
    path = tmp_path / "flywheel_manifest.json"
    path.write_text(json.dumps({"frames": [{"ref": "tracking/training/0000/000001"}]}))
    return path


def test_bundle_has_committed_code_and_hashes_but_no_pictures(kitti, monkeypatch):
    # New files are not committed yet while this test runs for the first time.
    monkeypatch.setattr(job, "CODE", ("src/common", "requirements/train-cu121.txt"))
    out = job.build("t", [["scripts/a.py --x {work}"], []], [_manifest(kitti)], ["yolo11n"], kitti / "data/weights")
    files = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert {"bundle/job.json", "bundle/code/src/common/latency.py", "notebook/kaggle_entry.py"} <= files
    assert not [f for f in files if f.endswith((".png", ".pt", ".env"))]
    content = json.loads((out / "bundle/job.json").read_text())
    assert content["queues"] == [[["scripts/a.py", "--x", "{work}"]]] and len(content["commit"]) == 40
    assert content["weights"]["yolo11n"]["sha256"] == hashlib.sha256(b"weights/yolo11n.pt").hexdigest()
    hashes = json.loads((out / "bundle/inputs/kitti_sha256.json").read_text())
    assert set(hashes) == {*EXPECTED, LABELS} - {"kitti/object/training/calib/000001.txt", "kitti/object/ImageSets/train.txt"}
    entry.verify(kitti / "data", hashes)
    with pytest.raises(ValueError, match="exists"):
        job.build("t", [["a"]], [], ["yolo11n"], kitti / "data/weights")


def test_uncommitted_code_is_not_published(kitti, monkeypatch):
    monkeypatch.setattr(job, "git", lambda *a: " M src/x.py")
    with pytest.raises(ValueError, match="commit these files first"):
        job.build("t", [["a"]], [], [], kitti)


def test_not_logged_in_is_an_error(monkeypatch):
    monkeypatch.setattr(job, "kaggle", lambda *a: "- username: None\n")
    with pytest.raises(RuntimeError, match="not logged in"):
        job.user()


@pytest.mark.parametrize("command, word", [
    ("scripts/train_teacher.py --weights-dir /srv/weights", "local paths"), ("scripts/a.py --x=/srv", "local paths"),
    (f"scripts/a.py {Path.home()}/x", "local paths"), ("scripts/a.py ~/x", "local paths"),
    ("scripts/train_detection.py --seed 42", "--yolo-out"), ("scripts/train_detection.py --yolo-out out", "--yolo-out"),
])
def test_commands_that_leak_or_collide_are_refused(command, word):
    with pytest.raises(ValueError, match=word):
        job.check_command(command)


def test_unknown_placeholder_is_refused_and_a_good_command_kept():
    with pytest.raises(KeyError):
        job.check_command("scripts/a.py {home}")
    assert job.check_command(TRAIN) == TRAIN.split()


def test_lock_file_is_installed_with_its_own_index_strategy(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(entry.subprocess, "run", lambda c, **k: calls.append(c) or SimpleNamespace(stdout="3.18.2\n"))
    entry.install(tmp_path, tmp_path / "venv")
    locked = next(c for c in calls if "--require-hashes" in c)
    header = (job.REPO_ROOT / "requirements/train-cu121.txt").read_text().split("--index-strategy ")[1].split()[0]
    assert locked[locked.index("--index-strategy") + 1] == header
    assert "mlflow==3.18.2" in calls[-1]


def test_output_is_complete_after_every_command_and_reaches_the_server(tmp_path, monkeypatch):
    store, output = tmp_path / "store", tmp_path / "job/output"
    for folder in (store, output):
        folder.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    name = "apcl/track-a/kitti-detection"
    exp = mlflow.create_experiment(name, artifact_location=(store / "artifacts" / name.replace("/", "__")).as_uri())
    results = []
    for seed in (42, 43):
        with mlflow.start_run(experiment_id=exp):
            mlflow.log_param("seed", seed)
            mlflow.log_text("w", "best.pt")
        results.append({"gpu": 0, "command": ["a.py", str(seed)], "exit_code": seed - 42})
        entry.save(store, output, results)
    assert sorted(p.name for p in output.iterdir()) == ["mlflow.tar", "result.json"]
    monkeypatch.setattr(job, "folder_of", lambda n: tmp_path / "job")
    monkeypatch.setattr(job, "kaggle", lambda *a: "- username: someone\n")
    server = f"sqlite:///{tmp_path / 'server.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", server)
    mlflow.tracking.MlflowClient(server).create_experiment(name, artifact_location=(tmp_path / "art").as_uri())
    runs, failed = job.fetch("t")
    assert len(runs) == 2 and failed == ["gpu 0: a.py 43: exit code 1"]
    assert all((tmp_path / "art" / r / "artifacts/best.pt").is_file() for r in runs.values())


@pytest.fixture
def pushed(tmp_path, monkeypatch):
    """push() against a fake Kaggle: call it with the answers of `datasets status` (the last one repeats) -> all CLI calls"""
    for folder in ("bundle", "notebook"):
        (tmp_path / folder).mkdir()
    monkeypatch.setattr(job, "folder_of", lambda n: tmp_path)
    monkeypatch.setattr(job.time, "sleep", lambda s: None)
    calls = []

    def push(*states):
        def kaggle(*args):
            calls.append(args)
            if args[:2] != ("datasets", "status"):
                return "- username: someone\n"
            asked = sum(c[:2] == ("datasets", "status") for c in calls)
            state = states[min(asked, len(states)) - 1]
            if state.isdigit():
                raise RuntimeError(f"kaggle datasets status: {state} Client Error")
            return state

        calls.clear()
        monkeypatch.setattr(job, "kaggle", kaggle)
        job.push("t")
        return calls

    return push


def test_push_is_public_and_waits_for_the_dataset(tmp_path, pushed):
    calls = pushed("403", "403", "pending", "ready")
    created = [c for c in calls if c[:2] == ("datasets", "create")]
    assert len(created) == 1 and "--public" in created[0] and calls[-1][:2] == ("kernels", "push")
    meta = json.loads((tmp_path / "notebook/kernel-metadata.json").read_text())
    assert meta["id"] == "someone/apcl-t" and meta["is_private"] == "false" and meta["enable_gpu"] == "true"
    assert meta["dataset_sources"][0] == "someone/apcl-t-bundle"
    # the same bundle again: not created twice
    again = pushed("ready")
    assert not [c for c in again if c[:2] == ("datasets", "create")] and again[-1][:2] == ("kernels", "push")


@pytest.mark.parametrize("states, message", [
    (["ready"], "another bundle"),  # built again under a name that is in use: Kaggle would train the old bundle
    (["404", "error"], "error"),
    (["403"], "not visible"),
    (["500"], "500"),
])
def test_push_starts_no_notebook_without_its_own_dataset(pushed, states, message):
    with pytest.raises(RuntimeError, match=message):
        pushed(*states)
