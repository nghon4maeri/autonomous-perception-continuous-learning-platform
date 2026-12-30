"""scripts/colab_job.py and scripts/colab_entry.py without Colab, Kaggle or GPU."""

import functools
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from scripts import colab_entry as entry
from scripts import colab_job as job
from src.common.checkpoints import ARCHIVE, MARKER, Checkpoints, read_state

FILES = {
    "training/image_2/000001.png": b"p" * 5000, "training/label_2/000001.txt": b"label", "training/calib/000001.txt": b"calib",
    "training/velodyne/000001.bin": b"v" * 9000, "testing/image_2/000001.png": b"t", "devkit_object/mapping/train_rand.txt": b"1",
}


def _zip(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return data.getvalue()


class _Server(BaseHTTPRequestHandler):
    def __init__(self, content, asked, parts, *args):
        self.content, self.asked, self.parts = content, asked, parts
        super().__init__(*args)

    def do_GET(self):  # noqa: N802
        first, last = (int(v) for v in self.headers["Range"].removeprefix("bytes=").split("-"))
        self.asked.append((first, last))
        body = self.content[first : last + 1] if self.parts else self.content
        self.send_response(206 if self.parts else 200)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(self.content)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    servers = []

    def start(content, parts=True):
        asked = []
        server = HTTPServer(("127.0.0.1", 0), functools.partial(_Server, content, asked, parts))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/", asked

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("lidar", [False, True])
def test_only_the_needed_part_of_an_archive_is_loaded(serve, tmp_path, monkeypatch, lidar):
    monkeypatch.setattr(entry, "BLOCK", 1000)
    monkeypatch.setattr(entry, "INPUT", tmp_path)
    content = _zip(FILES)
    url, asked = serve(content)
    monkeypatch.setattr(entry, "ADDRESS", url + "{}")
    entry.attach({"velodyne": 1} if lidar else {})
    found = {str(p.relative_to(tmp_path / "kitti-3d")): p.read_bytes() for p in (tmp_path / "kitti-3d").rglob("*.*")}
    assert found == {n: c for n, c in FILES.items() if (lidar or "velodyne" not in n) and "testing" not in n}
    assert (tmp_path / "kitti-tracking/training/image_02").is_dir()
    if not lidar:
        assert sum(last - first + 1 for first, last in asked) < len(content) - 5000  # most of the point cloud was skipped


def test_only_the_wanted_pictures_of_a_packed_tar_are_kept(tmp_path):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as tar:
        for name in ("1.jpg", "2.jpg", "3.jpg"):
            info = tarfile.TarInfo(f"1280x720_images/{name}")
            info.size = len(name)
            tar.addfile(info, io.BytesIO(name.encode()))
    packed.seek(0)
    assert entry.unpack_some(packed, {"1.jpg", "3.jpg", "9.jpg"}, tmp_path / "zod") == 2
    assert {p.name: p.read_text() for p in (tmp_path / "zod").iterdir()} == {"1.jpg": "1.jpg", "3.jpg": "3.jpg"}


def test_job_with_zod_loads_its_pictures_from_the_packed_tar(serve, tmp_path, monkeypatch):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as tar:
        for name in ("1.jpg", "2.jpg"):
            info = tarfile.TarInfo(f"1280x720_images/{name}")
            info.size = 5
            tar.addfile(info, io.BytesIO(name.encode()))
    monkeypatch.setattr(entry, "INPUT", tmp_path)
    monkeypatch.setattr(entry, "BLOCK", 50)
    monkeypatch.setattr(entry, "ADDRESS", serve(_zip(FILES))[0] + "{}")
    monkeypatch.setattr(entry, "ZOD", serve(packed.getvalue())[0])
    (tmp_path / "bundle/inputs").mkdir(parents=True)
    (tmp_path / "bundle/inputs/zod_sha256.json.gz.bin").write_bytes(gzip.compress(b'{"2.jpg": "0"}'))  # as kaggle_job.py names it
    entry.attach({"zod": "zod_sha256.json.gz"})
    assert [p.name for p in (tmp_path / "zod").iterdir()] == ["2.jpg"]


def test_block_is_asked_for_again_after_a_pause(serve, monkeypatch):
    remote, pauses = entry.RemoteFile(serve(b"content")[0]), []
    opened, answers = remote._open, [OSError("503"), OSError("503")]
    monkeypatch.setattr(entry.time, "sleep", pauses.append)
    monkeypatch.setattr(remote, "_open", lambda *a: (_ for _ in ()).throw(answers.pop()) if answers else opened(*a))
    assert remote.read() == b"content" and pauses == [5, 10]


def test_server_without_parts_is_an_error(serve):
    url, _ = serve(b"x" * 100, parts=False)
    with pytest.raises(OSError, match="does not give parts"):
        entry.RemoteFile(url)


def test_session_needs_only_the_standard_library():
    imported = {line.split()[1].split(".")[0] for line in Path(entry.__file__).read_text().splitlines() if line.startswith(("import ", "from "))}
    assert imported <= set(sys.stdlib_module_names)


def test_program_of_kaggle_gets_the_folder_with_the_data(tmp_path, monkeypatch):
    with tarfile.open(tmp_path / "whole", "w:gz") as tar:
        for name, text in (("job.json", "{}"), ("kaggle_entry.py", "INPUT = None\ndef main():\n    return str(INPUT)\n")):
            data = tarfile.TarInfo(name)
            data.size = len(text)
            tar.addfile(data, io.BytesIO(text.encode()))
    whole = (tmp_path / "whole").read_bytes()
    for number in range(12):  # .010 comes after .009
        (tmp_path / f"bundle.tar.gz.{number:03d}").write_bytes(whole[number * 20 : (number + 1) * 20 if number < 11 else None])
    monkeypatch.setattr(entry, "BUNDLE", tmp_path / "bundle.tar.gz")
    monkeypatch.setattr(entry, "INPUT", tmp_path / "input")
    monkeypatch.setattr(entry, "attach", lambda job: None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("APCL_PLACE", "")
    monkeypatch.delitem(sys.modules, "kaggle_entry", raising=False)
    assert entry.train() == str(tmp_path / "input")
    sys.modules.pop("kaggle_entry")


@pytest.mark.parametrize("fails", [False, True])
def test_end_of_the_job_is_marked_also_after_an_error(tmp_path, monkeypatch, fails):
    monkeypatch.setattr(entry, "OUTPUT", tmp_path / "working")

    def train():
        if fails:
            raise SystemExit("files differ")
        (tmp_path / "working/result.json").write_text("[]")
        return 0

    monkeypatch.setattr(entry, "train", train)
    if fails:
        with pytest.raises(SystemExit):
            entry.main()
    else:
        assert entry.main() == 0
    assert json.loads((tmp_path / "working" / entry.ENDED).read_text()) == [entry.STARTED, *([] if fails else ["result.json"])][:: 1 if fails else -1]
    assert json.loads((tmp_path / "working" / entry.STARTED).read_text()) == []


HOLD = job.hold  # the fixture replaces it
FIRST, SECOND = ["scripts/frame_selection.py", "a"], ["scripts/frame_selection.py", "b"]


class Colab:
    """The Colab CLI: one session, whose job ends after ``looks`` looks at it."""

    def __init__(self, looks=0, files=job.RESULTS, done=(FIRST,), fails=(), started=99, outage=()):
        self.started, self.outage, self.asked = started, outage, 0  # outage: the questions for the status that fail
        self.log = None
        self.there, self.sent, self.dies = None, [], []  # folder with the checkpoints of the job; uploaded bytes; epochs at which it is lost
        self.calls, self.lives, self.looks, self.files, self.done, self.fails = [], False, looks, files, done, set(fails)

    def __call__(self, *args, quiet=True, seconds=None):
        what = args[0]
        if what == "status":
            self.asked += 1
            if self.asked in self.outage:
                raise RuntimeError("colab status: no network")
            if not self.lives:
                raise RuntimeError("colab status: Session not found.")
            return ""
        if what == "download" and not self.lives:
            raise RuntimeError("colab download: Session not found.")
        if what == "download" and "/checkpoints/" in args[3]:
            if self.there is None or not (source := self.there / args[3].rsplit("/", 1)[1]).exists():
                raise RuntimeError("colab download: no such file")
            Path(args[4]).write_bytes(source.read_bytes())
            return ""
        if what == "download" and "/logs/" in args[3]:
            if self.log is None:
                raise RuntimeError("colab download: no such file")
            Path(args[4]).write_text(self.log)
            return ""
        self.calls.append(what)
        if what == "upload":
            self.sent.append(Path(args[3]).read_bytes())
        if what == "exec" and self.dies:
            Checkpoints(self.there, "k").save(self.dies.pop(0), [Path(__file__)])
            job.keep_checkpoints("people")  # what the thread does
            self.lives = False
            raise RuntimeError("colab exec: connection lost")
        if what in self.fails:
            raise RuntimeError(f"colab {what}: broken")
        if what in ("new", "stop"):
            self.lives = what == "new"
        if what == "download":
            name, target = args[3].rsplit("/", 1)[1], Path(args[4])
            if name in (entry.ENDED, entry.STARTED):
                self.calls.pop()
            if name == entry.STARTED:
                self.started -= 1
                if self.started < 0:
                    raise RuntimeError("colab download: no such file")
                target.write_text("[]")
            elif name == entry.ENDED:
                self.looks -= 1
                if self.looks >= 0:
                    raise RuntimeError("colab download: no such file")
                target.write_text(json.dumps(self.files))
            elif name == "result.json":
                target.write_text(json.dumps([{"command": c} for c in self.done]))
            else:
                with tarfile.open(target, "w"):
                    pass
        return ""


@pytest.fixture
def built(tmp_path, monkeypatch):
    """A job as kaggle_job.py builds it."""
    monkeypatch.setattr(job, "folder_of", lambda name: tmp_path / name)
    monkeypatch.setattr(job, "WAIT_S", 0)
    monkeypatch.setattr(job, "PAUSE_S", 0)
    monkeypatch.setattr(job, "hold", lambda session, held: held or subprocess.Popen(["true"]))
    monkeypatch.setattr(job.signal, "signal", lambda *_: None)

    def build(colab, queues=((FIRST,),), hashes=()):
        folder = tmp_path / "people"
        (folder / "bundle/inputs").mkdir(parents=True)
        (folder / "notebook").mkdir()
        (folder / "notebook/kaggle_entry.py").write_text("")
        (folder / "bundle/job.json").write_text(json.dumps({"queues": queues}))
        (folder / "bundle/inputs/kitti_sha256.json").write_text(json.dumps(dict.fromkeys(hashes, "")))
        monkeypatch.setattr(job, "colab", colab)
        monkeypatch.setattr(job, "bring_home", lambda name, origin: (colab.calls.append(origin), ({"a": "b"}, []))[1])
        return folder

    return build


WHOLE = ["new", "upload", "exec", "download", "download", "stop", "colab/apcl-people"]


def test_job_runs_comes_home_and_the_session_is_stopped(built):
    colab = Colab()
    folder = built(colab)
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE
    with tarfile.open(folder / "bundle.tar.gz") as tar:
        assert {"./job.json", "kaggle_entry.py"} <= set(tar.getnames())


def test_lost_machine_is_replaced_and_the_training_goes_on(built, tmp_path, monkeypatch):
    colab = Colab()
    folder = built(colab)
    colab.there, colab.dies = tmp_path / "there", [3, 7]
    packed = []
    original = job.pack
    monkeypatch.setattr(job, "pack", lambda name: (packed.append(job.progress(name)), original(name))[1])
    assert job.main(["--name", "people"]) == 0
    assert packed == [{}, {"gpu0-0": 3}, {"gpu0-0": 7}] and colab.calls == ["new", "upload", "exec"] * 2 + WHOLE
    with tarfile.open(fileobj=io.BytesIO(colab.sent[-1])) as tar:
        assert f"checkpoints/gpu0-0/{ARCHIVE}" in tar.getnames()
    assert not (folder / "output/checkpoints").exists()  # the runs are in MLflow now


@pytest.mark.parametrize(("epochs", "sessions"), [([3, 3, 9], 2), ([1, 2, 3, 4], 3)])
def test_machine_that_is_lost_again_and_again_does_not_cost_without_end(built, tmp_path, capsys, epochs, sessions):
    colab = Colab()
    folder = built(colab)
    colab.there, colab.dies = tmp_path / "there", epochs
    assert job.main(["--name", "people"]) == 1 and colab.calls.count("new") == sessions
    assert "goes on from the last safe epoch" in capsys.readouterr().err
    assert read_state(folder / f"output/checkpoints/gpu0-0/{ARCHIVE}")["epoch"] == 3


def test_checkpoint_that_is_cut_off_does_not_replace_a_good_one_and_is_reported(built, tmp_path, capsys):
    colab = Colab()
    built(colab)
    colab.there, colab.lives = tmp_path / "there", True
    Checkpoints(colab.there, "k").save(3, [Path(__file__)])
    job.keep_checkpoints("people")
    Checkpoints(colab.there, "k").save(4, [Path(__file__)])
    (colab.there / ARCHIVE).write_bytes((colab.there / ARCHIVE).read_bytes()[:5000])
    job.keep_checkpoints("people")
    assert json.loads((colab.there / MARKER).read_text())["epoch"] == 4 and job.progress("people") == {"gpu0-0": 3}
    assert "epoch 4 is NOT safe here" in capsys.readouterr().err
    folder = job.folder_of("people")
    (folder / "output/checkpoints/gpu0-0" / f"{ARCHIVE}.part").write_text("left over")
    with tarfile.open(job.pack("people")) as tar:
        assert [n for n in tar.getnames() if "checkpoints" in n] == [f"checkpoints/gpu0-0/{ARCHIVE}"]


def test_log_of_the_command_comes_home_and_a_missing_one_does_no_harm(built):
    colab = Colab()
    built(colab)
    colab.log = "epoch 40"
    assert job.main(["--name", "people"]) == 0
    assert (job.folder_of("people") / "output/logs/gpu0-0.log").read_text() == "epoch 40"


def test_job_that_failed_leaves_its_last_epoch_here(built, tmp_path):
    colab = Colab(files=[])
    built(colab)
    colab.there = tmp_path / "there"
    Checkpoints(colab.there, "k").save(6, [Path(__file__)])
    assert job.main(["--name", "people"]) == 1 and job.progress("people") == {"gpu0-0": 6}


def test_checkpoints_are_fetched_while_the_job_runs(built, monkeypatch):
    built(Colab())
    looked = threading.Event()
    monkeypatch.setattr(job, "KEEP_S", 0.01)
    monkeypatch.setattr(job, "keep_checkpoints", lambda name: looked.set())
    with job.keeping("people"):
        assert looked.wait(5)


def test_fresh_start_puts_the_old_checkpoints_aside(built, tmp_path, monkeypatch):
    folder = built(Colab())
    Checkpoints(folder / "output/checkpoints/gpu0-0", "k").save(5, [Path(__file__)])
    seen = []
    monkeypatch.setattr(job, "run", lambda name, gpu, limit: seen.append(job.progress(name)))
    monkeypatch.setattr(job, "finish", lambda name, limit: (_ for _ in ()).throw(LookupError("stop here")))
    assert job.main(["--name", "people", "--fresh"]) == 1 and seen == [{}]
    (old,) = (folder / "output").glob("checkpoints-*")
    assert read_state(old / "gpu0-0" / ARCHIVE)["epoch"] == 5


def test_large_bundle_is_sent_in_parts_and_a_part_is_tried_again(built, tmp_path, monkeypatch):
    colab = Colab()
    built(colab)
    monkeypatch.setattr(job, "PART", 1000)
    (tmp_path / "bundle.tar.gz").write_bytes(content := bytes(range(250)) * 10)
    original, failures = colab.__call__, [1]

    def flaky(*args, **options):
        if failures:
            failures.pop()
            raise RuntimeError("colab upload: timed out")
        return original(*args, **options)

    monkeypatch.setattr(job, "colab", flaky)
    job.upload("s", tmp_path / "bundle.tar.gz")
    assert b"".join(colab.sent) == content and [len(p) for p in colab.sent] == [1000, 1000, 500]


def test_lidar_detector_may_run_here(built):
    command = ["scripts/train_det3d.py", "--work-dir", "{work}"]
    colab = Colab(done=(command,))
    built(colab, queues=[[command]])
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE


def test_lost_connection_does_not_end_the_job(built):
    colab = Colab(looks=3, fails=["exec"])
    built(colab)
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE and colab.looks == -1


def test_connection_is_held_until_the_job_ends(built, monkeypatch, tmp_path):
    """The fake colab waits like the real one behind a busy kernel; the first one loses its connection."""
    fake = tmp_path / "bin/colab"
    fake.parent.mkdir()
    fake.write_text(f"""#!/bin/sh
echo "$@ $(cat)" >> {tmp_path}/held
[ "$(wc -l < {tmp_path}/held)" = 1 ] || exec sleep 60
""")
    fake.chmod(0o755)
    colab = Colab(looks=6, fails=["exec"])
    original, processes = HOLD, []
    built(colab)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    monkeypatch.setattr(job, "WAIT_S", 0.3)
    monkeypatch.setattr(job, "hold", lambda *a: (processes.append(original(*a)), processes[-1])[1])
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE
    assert (tmp_path / "held").read_text() == "exec -s apcl-people --timeout 0 pass\n" * 2
    assert len(set(map(id, processes))) == 2 and all(p.poll() is not None for p in processes)


def test_network_that_fails_while_waiting_does_not_end_the_waiting(built):
    colab = Colab(looks=6, fails=["exec"], outage=(3, 4, 5, 6))
    built(colab)
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE


def test_job_that_never_started_does_not_keep_the_session(built, capsys):
    colab = Colab(looks=99, fails=["exec"], started=0)
    built(colab)
    assert job.main(["--name", "people"]) == 1 and not colab.lives and colab.looks == 96
    assert "never started" in capsys.readouterr().err


def test_job_that_was_seen_running_is_never_taken_for_one_that_did_not_start(built):
    colab = Colab(looks=12, fails=["exec"], started=1)
    built(colab)
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE


def test_time_limit_also_ends_a_job_that_hangs_with_a_good_connection(monkeypatch):
    original = subprocess.run
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    monkeypatch.setattr(job.subprocess, "run", lambda command, **options: original(sleep, **options))
    with pytest.raises(RuntimeError, match="no end after 0 seconds"):
        job.colab("exec", seconds=0.2)


@pytest.mark.parametrize("saved", [True, False])
def test_job_without_an_end_is_stopped_after_its_time_and_what_there_is_is_saved(built, saved):
    colab = Colab(looks=99, fails=["exec"] if saved else ["exec", "download"])
    built(colab, queues=[[FIRST, SECOND]])
    assert job.main(["--name", "people", "--max-hours", "0"]) == 1 and not colab.lives
    assert ("colab/apcl-people" in colab.calls) is saved


def test_command_that_never_ran_is_a_failure(built, capsys):
    built(Colab(), queues=[[FIRST, SECOND]])
    assert job.main(["--name", "people"]) == 1
    assert "never ran: scripts/frame_selection.py b" in capsys.readouterr().err


def test_job_without_results_does_not_keep_the_session(built, capsys):
    colab = Colab(files=[], fails=["exec"])
    built(colab)
    assert job.main(["--name", "people"]) == 1 and colab.calls == ["new", "upload", "exec", "stop"]
    assert "left no mlflow.tar and no result.json" in capsys.readouterr().err


def test_results_that_did_not_come_home_keep_the_session_until_they_do(built, monkeypatch, capsys):
    colab = Colab()
    built(colab)
    original = colab.__call__

    def broken(*args, quiet=True, seconds=None):
        if args[0] == "download" and "mlflow.tar" in args[3]:
            raise RuntimeError("colab download: broken")
        return original(*args, quiet=quiet)

    monkeypatch.setattr(job, "colab", broken)
    assert job.main(["--name", "people"]) == 1 and colab.lives and "--collect" in capsys.readouterr().err
    monkeypatch.setattr(job, "colab", colab)
    assert job.main(["--name", "people"]) == 1 and colab.lives  # not a second session with the same name
    assert job.main(["--name", "people", "--collect"]) == 0 and not colab.lives


def test_copy_to_mlflow_is_repeated_without_a_session(built, monkeypatch):
    colab = Colab()
    built(colab)
    copy = job.bring_home
    monkeypatch.setattr(job, "bring_home", lambda *_: (_ for _ in ()).throw(job.MlflowException("server is down")))
    assert job.main(["--name", "people"]) == 1 and not colab.lives
    monkeypatch.setattr(job, "bring_home", copy)
    assert job.main(["--name", "people", "--collect"]) == 0 and colab.calls == WHOLE


def test_collect_goes_on_when_the_session_is_gone(built, tmp_path):
    colab = Colab()
    folder = built(colab)
    Checkpoints(tmp_path / "there", "k").save(5, [Path(__file__)])
    (folder / "output/checkpoints/gpu0-0").mkdir(parents=True)
    (folder / f"output/checkpoints/gpu0-0/{ARCHIVE}").write_bytes((tmp_path / "there" / ARCHIVE).read_bytes())
    assert job.main(["--name", "people", "--collect"]) == 0 and colab.calls == WHOLE


def test_collect_starts_nothing_when_no_epoch_is_here(built, capsys):
    colab = Colab()
    built(colab)
    assert job.main(["--name", "people", "--collect"]) == 1 and not colab.calls
    assert "is gone" in capsys.readouterr().err


def test_new_job_whose_machine_is_lost_does_not_take_old_files(built, capsys):
    colab = Colab(looks=9)
    folder = built(colab)
    (folder / "output").mkdir()
    (folder / "output/result.json").write_text(json.dumps([{"command": FIRST}]))
    original = colab.__call__

    def lost(*args, quiet=True, seconds=None):
        answer = original(*args, quiet=quiet)
        colab.lives = colab.lives and args[0] != "exec"
        return answer

    job.colab = lost  # set back by the fixture
    assert job.main(["--name", "people"]) == 1
    assert "is gone" in capsys.readouterr().err and "colab/apcl-people" not in colab.calls


def test_session_without_a_job_is_stopped(built):
    colab = Colab(fails=["upload"])
    built(colab)
    assert job.main(["--name", "people"]) == 1 and colab.calls == ["new", *["upload"] * job.TRIES, "stop"]


@pytest.mark.parametrize(("change", "message"), [
    ({"queues": [[FIRST], [SECOND]]}, "one GPU"),
    ({"hashes": ["kitti/tracking/training/image_02/0000/000001.png"]}, "tracking pictures"),
])
def test_job_that_cannot_run_there_starts_no_session(built, capsys, change, message):
    colab = Colab()
    built(colab, **change)
    assert job.main(["--name", "people"]) == 1
    assert message in capsys.readouterr().err and colab.calls == []
