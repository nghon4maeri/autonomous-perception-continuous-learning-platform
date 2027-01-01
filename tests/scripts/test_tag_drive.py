"""scripts/tag_drive.py with the stand-in in a real process of its own, and with fakes for the GPU."""

import io
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts import tag_drive as td
from src.platform.labeling import drive_tags
from src.platform.monitoring.log_monitor_service import LocalObjectStore

DAY = "2026-12-30"


def png(value=100):
    out = io.BytesIO()
    Image.fromarray(np.full((40, 60, 3), value, np.uint8)).save(out, "PNG")
    return out.getvalue()


class Raw:
    def __init__(self, **other):
        self.other, self.asked = other, []

    def get_object(self, Bucket, Key):  # noqa: N803 - the names of boto3
        self.asked.append((Bucket, Key))
        return {"Body": io.BytesIO(self.other.get(Key.rsplit("_", 1)[1][:6], png()))}


@pytest.fixture
def store(tmp_path, monkeypatch):
    rows = pd.DataFrame([{"object_uri": f"s3://apcl-raw/a/0000_{i:06d}.png", "sequence_id": "0000", "frame_id": f"{i:06d}", "status": "ok", "timestamp": 1.0 + i,
                          "request_id": str(i), "kafka_partition": 0, "kafka_offset": i} for i in range(30)])
    store, data = LocalObjectStore(tmp_path / "silver"), io.BytesIO()
    rows.to_parquet(data)
    store.put(f"inference-logs/dt={DAY}/a.parquet", data.getvalue())
    return store


def args(*more):
    return td.parse_args(["--dt", DAY, "--model", "stand-in", "--store", "local:x", *more])


def no_gpu():
    pytest.fail("the stand-in has no GPU")


def test_the_chain_runs_in_a_process_of_its_own(store):
    raw = Raw(**{"000010": b"broken"})
    r = td.tag(args(), store, raw, no_gpu)
    assert (r["pictures"], r["tagged"], r["left_out"], r["no_tags"]) == (3, 2, 1, 0) and raw.asked[0] == ("apcl-raw", "a/0000_000000.png")
    kept = drive_tags.load(store, DAY)
    assert list(kept["frame_id"]) == ["000000", "000020"] and set(kept["model"]) == {"stand-in"} and kept["prompt_hash"].str.len().min() > 8
    with pytest.raises(RuntimeError, match="none of the pictures"):  # only the broken one has no tags yet
        td.tag(args(), store, raw, no_gpu)
    assert td.tag(args(), store, Raw(), no_gpu)["pictures"] == 1 and len(drive_tags.load(store, DAY)) == 3
    assert td.tag(args("--sequence", "0007"), store, raw, no_gpu)["pictures"] == 0


def real(monkeypatch, *more):
    monkeypatch.setenv("HF_HOME", "/weights")
    monkeypatch.setenv("APCL_VLM_PYTHON", "/env/python")
    return td.parse_args(["--dt", DAY, *more])


def answers(what):
    def run(python, folder, model, share, timeout_s, env):
        return {p.name: what for p in folder.glob("*.img")}
    return run


GOOD = json.dumps({"weather": "unknown", "timeofday": "night", "scene": "highway"})


def test_unknown_is_kept_and_other_answers_are_thrown_away(store, monkeypatch):
    a = real(monkeypatch)
    assert a.model == "qwen3-vl-2b-fp8"
    monkeypatch.setattr(td, "run_worker", answers('{"weather": "sunny"}'))
    with pytest.raises(RuntimeError, match="were tags"):
        td.tag(a, store, Raw(), lambda: 0.1)
    assert drive_tags.load(store, DAY) is None
    monkeypatch.setattr(td, "run_worker", answers(GOOD))
    r = td.tag(a, store, Raw(), lambda: 0.1)
    assert r["tags"]["weather"] == {"unknown": 3} and set(drive_tags.load(store, DAY)["revision"].str.len()) == {40}


def test_a_gpu_in_use_is_left_alone(store, monkeypatch):
    monkeypatch.setattr(td, "run_worker", lambda *a: pytest.fail("started"))
    with pytest.raises(RuntimeError, match="in use"):
        td.tag(real(monkeypatch), store, Raw(), lambda: 3.0)


def test_memory_that_does_not_come_back_is_an_error(store, monkeypatch):
    monkeypatch.setattr(td, "run_worker", answers(GOOD))
    monkeypatch.setattr(td, "wait_for_gpu", lambda read, before: (_ for _ in ()).throw(RuntimeError("still in use")))
    with pytest.raises(RuntimeError, match="tags are stored.*still"):
        td.tag(real(monkeypatch), store, Raw(), lambda: 0.1)
    assert len(drive_tags.load(store, DAY)) == 3  # the answers are not lost
    values = iter([5.0, 4.0, 0.1])
    monkeypatch.undo()
    assert td.wait_for_gpu(lambda: next(values), 0.1, wait_s=5) == 0.1
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        td.wait_for_gpu(lambda: 5.0, 0.1, wait_s=0)


@pytest.fixture
def program(tmp_path):
    """A python that is not one: it starts a child that ignores SIGTERM, as a server with workers may."""
    path = tmp_path / "python"
    path.write_text(f"#!/bin/sh\n{sys.executable} -c \"import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\" &\n"
                    f"echo $! > {tmp_path}/child\n${{AFTER:-wait}}\n")
    path.chmod(0o755)
    return path


def gone(pid):
    for _ in range(50):
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as f:
                if f.read().split()[2] == "Z":
                    return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize(("env", "timeout", "why"), [({"AFTER": "wait"}, 1.5, "not ready"), ({"AFTER": "exit 3"}, 30, "code 3")])
def test_nothing_of_the_model_is_left(tmp_path, program, monkeypatch, env, timeout, why):
    end = td._end
    monkeypatch.setattr(td, "_end", lambda proc: end(proc, 0.5))
    folder = tmp_path / "f"
    folder.mkdir()
    with pytest.raises(RuntimeError, match=why):
        td.run_worker(str(program), folder, "m", 0.5, timeout, {"PATH": os.environ["PATH"]} | env)
    assert gone(int((tmp_path / "child").read_text()))


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_the_model_ends_when_the_job_is_stopped(tmp_path, program, sig):
    """In a real process, with a second signal while it cleans up."""
    (tmp_path / "f").mkdir()
    code = (
        "import signal, sys\nfrom pathlib import Path\nfrom scripts import tag_drive as t\n"
        "end = t._end_group\nt._end_group = lambda p, g: end(p, 0.5)\n"
        "def tag(*a): t.run_worker(sys.argv[1], Path(sys.argv[2]), 'm', 0.5, 60, {'PATH': '/usr/bin:/bin'})\n"
        "t.tag = tag\nt.main(['--dt', '2026-12-30', '--model', 'stand-in', '--store', 'local:x'])\n")
    env = os.environ | {"PYTHONPATH": str(td.REPO_ROOT), "APCL_S3_READER_SECRET_KEY": "x"}
    job = subprocess.Popen([sys.executable, "-c", code, str(program), str(tmp_path / "f")], cwd=tmp_path, env=env, stderr=subprocess.PIPE)
    child = tmp_path / "child"
    for _ in range(300):
        if (child.exists() and child.read_text().strip()) or job.poll() is not None:
            break
        time.sleep(0.1)
    assert job.poll() is None, job.stderr.read().decode()[-500:]
    job.send_signal(sig)
    time.sleep(0.2)
    job.send_signal(sig)
    assert job.wait(20) != 0 and gone(int(child.read_text()))


def test_the_model_gets_no_secrets_and_no_network(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("APCL_SLACK_BOT_TOKEN", "x")
    env = td.environment("/weights")
    assert "x" not in env.values() and env["HF_HUB_OFFLINE"] == "1" and env["XDG_CACHE_HOME"].startswith("/weights/")


@pytest.mark.parametrize("wrong", [[], ["--dt", "soon"], ["--dt", DAY, "--gpu-share", "0.95"], ["--dt", DAY, "--every", "0"],
                                   ["--dt", DAY], ["--dt", DAY, "--model", "stand-in"],
                                   *(["--dt", DAY, "--model", "stand-in", "--store", s] for s in ("/some/folder", "S3", "local:"))])
def test_wrong_settings(wrong, monkeypatch, capsys):
    monkeypatch.delenv("APCL_VLM_PYTHON", raising=False)
    with pytest.raises(SystemExit):
        td.parse_args(wrong)
    assert "error" in capsys.readouterr().err


def test_the_program_of_the_model_needs_nothing_else(tmp_path):
    """The environment with vLLM has neither pandas nor boto3."""
    (tmp_path / "000000.img").write_bytes(png())
    code = ("import sys; sys.modules.update(dict.fromkeys(('pandas', 'boto3', 'mlflow', 'pyarrow'))); "
            f"from scripts import tag_drive as t; sys.exit(t.main(['--worker', {str(tmp_path)!r}, '--model', 'stand-in']))")
    subprocess.run([sys.executable, "-c", code], cwd=td.REPO_ROOT, check=True, timeout=60)
    assert set(json.loads((tmp_path / td.ANSWERS).read_text())) == {"000000.img"}


def test_the_model_stops_when_the_job_was_killed(tmp_path):
    (tmp_path / "000000.img").write_bytes(png())
    with pytest.raises(SystemExit, match="gone"):
        td.main(["--worker", str(tmp_path), "--model", "stand-in", "--parent", "999999999"])
    assert not (tmp_path / td.ANSWERS).exists()


def test_an_error_is_one_line(store, monkeypatch, capsys):
    monkeypatch.setattr("src.platform.storage.minio_client.get_client", lambda *a, **k: Raw())
    monkeypatch.setattr(td, "tag", lambda *a: (_ for _ in ()).throw(RuntimeError("the reason")))
    before = {s: signal.getsignal(s) for s in td.STOPPED_BY}
    try:
        assert td.main(["--dt", DAY, "--model", "stand-in", "--store", "local:x"]) == 1
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
    assert capsys.readouterr().err == "error: the reason\n"
