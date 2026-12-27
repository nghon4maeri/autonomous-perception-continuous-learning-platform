"""scripts/colab_job.py and scripts/colab_entry.py without Colab, Kaggle or GPU."""

import functools
import io
import json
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


def test_only_the_needed_part_of_an_archive_is_loaded(serve, tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "BLOCK", 1000)
    monkeypatch.setattr(entry, "INPUT", tmp_path)
    content = _zip(FILES)
    url, asked = serve(content)
    monkeypatch.setattr(entry, "ADDRESS", url + "{}")
    entry.attach({})
    found = {str(p.relative_to(tmp_path / "kitti-3d")): p.read_bytes() for p in (tmp_path / "kitti-3d").rglob("*.*")}
    assert found == {n: c for n, c in FILES.items() if "velodyne" not in n and "testing" not in n}
    assert (tmp_path / "kitti-tracking/training/image_02").is_dir()
    assert sum(last - first + 1 for first, last in asked) < len(content) - 5000  # most of the point cloud was skipped


def test_server_without_parts_is_an_error(serve):
    url, _ = serve(b"x" * 100, parts=False)
    with pytest.raises(OSError, match="does not give parts"):
        entry.RemoteFile(url)


def test_session_needs_only_the_standard_library():
    imported = {line.split()[1].split(".")[0] for line in Path(entry.__file__).read_text().splitlines() if line.startswith(("import ", "from "))}
    assert imported <= set(sys.stdlib_module_names)


def test_program_of_kaggle_gets_the_folder_with_the_data(tmp_path, monkeypatch):
    with tarfile.open(tmp_path / "bundle.tar.gz", "w:gz") as tar:
        for name, text in (("job.json", "{}"), ("kaggle_entry.py", "INPUT = None\ndef main():\n    return str(INPUT)\n")):
            data = tarfile.TarInfo(name)
            data.size = len(text)
            tar.addfile(data, io.BytesIO(text.encode()))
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


FIRST, SECOND = ["scripts/frame_selection.py", "a"], ["scripts/frame_selection.py", "b"]


class Colab:
    """The Colab CLI: one session, whose job ends after ``looks`` looks at it."""

    def __init__(self, looks=0, files=job.RESULTS, done=(FIRST,), fails=(), started=99, outage=()):
        self.started, self.outage, self.asked = started, outage, 0  # outage: the questions for the status that fail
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
        self.calls.append(what)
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


def test_lost_connection_does_not_end_the_job(built):
    colab = Colab(looks=3, fails=["exec"])
    built(colab)
    assert job.main(["--name", "people"]) == 0 and colab.calls == WHOLE and colab.looks == -1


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
    assert job.main(["--name", "people"]) == 1 and colab.calls == ["new", "upload", "stop"]


@pytest.mark.parametrize(("change", "message"), [
    ({"queues": [[FIRST], [SECOND]]}, "one GPU"), ({"queues": [[[job.DET3D]]]}, "3D detector"),
    ({"hashes": ["kitti/tracking/training/image_02/0000/000001.png"]}, "tracking pictures"),
])
def test_job_that_cannot_run_there_starts_no_session(built, capsys, change, message):
    colab = Colab()
    built(colab, **change)
    assert job.main(["--name", "people"]) == 1
    assert message in capsys.readouterr().err and colab.calls == []
