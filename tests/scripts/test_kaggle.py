"""scripts/kaggle_job.py and scripts/kaggle_entry.py without network, Kaggle or GPU."""

import ast
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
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
    (app / "a.py").write_text("import os, sys; print(sys.argv[1:], os.environ['CUDA_VISIBLE_DEVICES'], os.environ['APCL_CHECKPOINTS']); sys.exit(len(sys.argv) - 2)")
    commands = [["a.py", "{weights}", "x"], ["a.py", "{work}"]]
    done = []
    logs = tmp_path / "logs"
    logs.mkdir()
    entry.run_queue(0, commands, Path(sys.executable), app, {}, logs, done.append)
    assert [(r["gpu"], r["command"], r["exit_code"]) for r in done] == [(0, commands[0], 1), (0, commands[1], 0)]
    assert (logs / "gpu0-1.log").read_text().strip() == f"['{tmp_path / 'gpu0-1'}'] 0 {tmp_path / 'checkpoints/gpu0-1'}"


def test_checkpoints_of_the_bundle_reach_the_command_they_belong_to(tmp_path, monkeypatch):
    bundle, output = tmp_path / "input/bundle", tmp_path / "output"
    for folder in ("code", "inputs", "checkpoints/gpu0-0"):
        (bundle / folder).mkdir(parents=True)
    (bundle / "code/a.py").write_text("import os, pathlib; print(pathlib.Path(os.environ['APCL_CHECKPOINTS'], 'checkpoint.tar').read_text())")
    (bundle / "checkpoints/gpu0-0/checkpoint.tar").write_text("epoch 7")
    (bundle / "inputs/kitti_sha256.json").write_text("{}")
    (bundle / "job.json").write_text(json.dumps({"commit": "c", "weights": {}, "queues": [[["a.py"]]]}))
    for name, value in (("INPUT", tmp_path / "input"), ("OUTPUT", output), ("WORK", tmp_path / "work")):
        monkeypatch.setattr(entry, name, value)
    for name in ("link_kitti", "save"):
        monkeypatch.setattr(entry, name, lambda *a: None)
    monkeypatch.setattr(entry, "install", lambda *a: Path(sys.executable))
    real = entry.subprocess.run
    monkeypatch.setattr(entry.subprocess, "run", lambda c, **k: real(c, **k) if c[1] == "a.py" else None)
    assert entry.main() == 0
    assert (output / "logs/gpu0-0.log").read_text().strip() == "epoch 7"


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

    (tmp_path / "bundle" / "job.json").write_text("{}")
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


def test_push_attaches_bdd100k_only_when_the_job_needs_it(tmp_path, pushed):
    pushed("404", "ready")
    meta = tmp_path / "notebook/kernel-metadata.json"
    assert job.BDD100K not in json.loads(meta.read_text())["dataset_sources"]
    (tmp_path / "bundle/job.json").write_text('{"bdd100k": "h"}')
    pushed("ready")
    assert job.BDD100K in json.loads(meta.read_text())["dataset_sources"]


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


DET3D = "scripts/train_det3d.py --work-dir {work} --smoke"


def test_det3d_job_has_its_own_environment_hashes_calib_and_needs_no_weights(kitti, monkeypatch):
    monkeypatch.setattr(job, "CODE", ("src/common", "requirements/train-cu121.txt"))
    earlier = kitti / "velodyne_sha256.json"
    earlier.write_text("{}")
    out = job.build("d", [[DET3D], []], [earlier], [], kitti / "data/weights")
    content = json.loads((out / "bundle/job.json").read_text())
    assert content["requirements"] == "det3d-cu121.txt" and content["velodyne"] == 7481 and content["weights"] == {}
    assert "kitti/object/training/calib/000001.txt" in json.loads((out / "bundle/inputs/kitti_sha256.json").read_text())
    assert (out / "bundle/inputs/velodyne_sha256.json").exists()


def test_det3d_does_not_share_a_job_with_the_image_trainings(kitti):
    with pytest.raises(ValueError, match="job of its own"):
        job.build("m", [[DET3D], [TRAIN]], [], [], kitti)


def test_det3d_job_publishes_its_script_and_lock_file():
    assert {job.DET3D, f"requirements/{job.DET3D_REQUIREMENTS}"} <= set(job.CODE)
    assert all((job.REPO_ROOT / p).exists() for p in job.CODE)


def test_2d_job_without_weights_is_refused(kitti, monkeypatch):
    monkeypatch.setattr(job, "git", lambda *a: "")
    with pytest.raises(ValueError, match="--weights"):
        job.build("t", [["scripts/train_teacher.py"]], [], [], kitti / "data/weights")


def test_weights_are_optional_on_the_command_line(monkeypatch):
    seen = []
    monkeypatch.setattr(job, "build", lambda *a: seen.append(a) or "out")
    assert job.main(["build", "--name", "d", "--gpu0", DET3D, "--weights-dir", "x"]) == 0
    assert seen[0][3] == []


def test_point_clouds_are_linked_when_the_dataset_has_them(mounted, tmp_path):
    scan = entry.find(mounted, "training/image_2") / "training" / "velodyne" / "000000.bin"
    scan.parent.mkdir()
    scan.write_bytes(b"\0" * 16)
    entry.link_kitti(mounted, entry.find(mounted, "job.json"), tmp_path / "data")
    assert (tmp_path / "data/kitti/object/training/velodyne/000000.bin").is_file()


def test_point_clouds_are_counted_recorded_and_compared_with_an_earlier_run(tmp_path):
    scans = tmp_path / "data/kitti/object/training/velodyne"
    inputs, output = tmp_path / "inputs", tmp_path / "output"
    for folder in (scans, inputs, output):
        folder.mkdir(parents=True)
    for i in range(2):
        (scans / f"{i:06d}.bin").write_bytes(bytes([i]) * 32)

    def check(n=2):
        return entry.check_velodyne(tmp_path / "data", inputs, output, n)

    digest = check()
    manifest = (output / "velodyne_sha256.json").read_bytes()
    assert digest == hashlib.sha256(manifest).hexdigest()
    assert json.loads(manifest)["000001.bin"] == hashlib.sha256(b"\1" * 32).hexdigest()
    (inputs / "velodyne_sha256.json").write_bytes(manifest)
    assert check() == digest
    (scans / "000001.bin").write_bytes(b"\2" * 32)
    with pytest.raises(SystemExit, match="1 point clouds differ"):
        check()
    (scans / "000001.bin").write_bytes(b"\2" * 30)
    with pytest.raises(SystemExit, match="cut off"):
        check()
    with pytest.raises(SystemExit, match="found 2"):
        check(3)


def test_det3d_environment_is_its_lock_file_alone(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(entry.subprocess, "run", lambda c, **k: calls.append(c) or SimpleNamespace(stdout=""))
    entry.install(tmp_path, tmp_path / "venv", job.DET3D_REQUIREMENTS)
    assert "--require-hashes" in calls[-1] and calls[-1][-1].endswith("det3d-cu121.txt")
    text = (job.REPO_ROOT / "requirements" / job.DET3D_REQUIREMENTS).read_text()
    assert text.split("--index-strategy ")[1].split()[0] == calls[-1][calls[-1].index("--index-strategy") + 1]
    assert {"numpy==1.26.4", "torch==2.5.1+cu121", "mlflow==3.18.2", "spconv-cu121==2.3.8"} <= {
        line.split(" ")[0] for line in text.splitlines()}


@pytest.mark.parametrize("below", ["", "images/"])  # the official archive and the public copy
def test_bdd100k_pictures_are_linked_and_compared_with_the_official_archive(mounted, tmp_path, below):
    names = {"train/a-1.jpg": f"train/{below}a-1.jpg", "val/b-2.jpg": f"val/{below}b-2.jpg"}
    for name, place in names.items():
        (mounted / "bdd" / place).parent.mkdir(parents=True, exist_ok=True)
        (mounted / "bdd" / place).write_text(name)
    hashes = {n: hashlib.sha256(n.encode()).hexdigest() for n in names}
    (tmp_path / "h.gz").write_bytes(gzip.compress(json.dumps(hashes).encode()))
    expected = entry.link_bdd100k(mounted, tmp_path / "data", tmp_path / "h.gz")
    entry.verify(tmp_path / "data", expected)
    assert sorted(expected) == ["bdd100k/images/train/a-1.jpg", "bdd100k/images/val/b-2.jpg"]
    (mounted / "bdd" / names["val/b-2.jpg"]).write_text("other")
    with pytest.raises(SystemExit, match="1 of 2"):
        entry.verify(tmp_path / "data", expected)


def test_zod_pictures_are_linked_compared_and_only_for_colab(mounted, tmp_path, kitti, monkeypatch):
    (mounted / "zod").mkdir()
    (mounted / "zod/000001.jpg").write_text("a")
    hashes = tmp_path / job.ZOD_HASHES
    hashes.write_bytes(gzip.compress(json.dumps({"000001.jpg": hashlib.sha256(b"a").hexdigest()}).encode()))
    expected = entry.link_zod(mounted, tmp_path / "data", hashes)
    entry.verify(tmp_path / "data", expected)
    assert list(expected) == ["zod/images/000001.jpg"]
    monkeypatch.setattr(job, "CODE", ("src/common", "requirements/train-cu121.txt"))
    out = job.build("z", [["scripts/frame_selection.py train --work-dir {work}"]], [hashes], ["yolo11n"], kitti / "data/weights")
    assert json.loads((out / "bundle/job.json").read_text())["zod"] == job.ZOD_HASHES
    with pytest.raises(ValueError, match="colab_job.py"):
        job.push("z")


def test_missing_bdd100k_pictures_are_named(mounted, tmp_path):
    (tmp_path / "h.gz").write_bytes(gzip.compress(b'{"train/a-1.jpg": "0"}'))
    with pytest.raises(FileNotFoundError, match="train/a-1.jpg"):
        entry.link_bdd100k(mounted, tmp_path / "data", tmp_path / "h.gz")


def test_bdd100k_is_attached_when_its_hashes_are_an_input(kitti, monkeypatch):
    monkeypatch.setattr(job, "CODE", ("src/common", "requirements/train-cu121.txt"))
    (kitti / job.BDD100K_HASHES).write_bytes(b"x")
    out = job.build("b", [["scripts/frame_selection.py pick --work-dir {work}"]], [kitti / job.BDD100K_HASHES], ["yolo11n"], kitti / "data/weights")
    assert json.loads((out / "bundle/job.json").read_text())["bdd100k"] == job.BDD100K_HASHES
    # Kaggle unpacks *.gz, so it is uploaded under another name and gets its own name back in the notebook
    assert not list((out / "bundle/inputs").glob("*.gz"))
    entry.copy_inputs(out / "bundle/inputs", kitti / "work")
    assert (kitti / "work" / job.BDD100K_HASHES).read_bytes() == b"x"
    assert (kitti / "work/ImageSets/train.txt").is_file() and not list((kitti / "work").glob("*.bin"))


def _archive(path, files):
    with tarfile.open(path, "w:bz2") as tar:
        for name in files:
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(name), 0o755
            tar.addfile(info, io.BytesIO(name.encode()))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_det3d_job_brings_its_own_compiler(kitti, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "CODE", ("src/common", "requirements/train-cu121.txt"))
    out = job.build("t3", [[DET3D]], [], [], kitti / "data/weights")
    toolkit = json.loads((out / "bundle/job.json").read_text())["toolkit"]
    assert len(toolkit) == 3 and all(u.startswith("https://conda.anaconda.org/nvidia/") and len(h) == 64 for u, h in toolkit.items())

    (tmp_path / "web").mkdir()
    archives = {"https://x/a.tar.bz2": _archive(tmp_path / "web/a.tar.bz2", ["bin/nvcc"]),
                "https://x/b.tar.bz2": _archive(tmp_path / "web/b.tar.bz2", ["lib/libcudart.so"])}
    monkeypatch.setattr(entry.urllib.request, "urlretrieve", lambda url, to: shutil.copy(tmp_path / "web" / Path(url).name, to))
    home = entry.get_toolkit(tmp_path / "work/cuda", archives)
    assert (home / "bin/nvcc").is_file() and (home / "lib64/libcudart.so").is_file() and not list((tmp_path / "work").glob("*.bz2"))
    with pytest.raises(SystemExit, match="not the expected file"):
        entry.get_toolkit(tmp_path / "other/cuda", {"https://x/a.tar.bz2": "0" * 64})


def test_a_job_with_large_inputs_can_be_kept_elsewhere(monkeypatch, tmp_path):
    monkeypatch.delenv("APCL_JOBS_DIR", raising=False)
    assert job.folder_of("a") == job.REPO_ROOT / "runs/kaggle/a"
    monkeypatch.setenv("APCL_JOBS_DIR", str(tmp_path))
    assert job.folder_of("a") == tmp_path / "a"
