"""The notebook that is kept of a job: what ran, how it ended, and which runs came out of it."""

import json
from pathlib import Path

import pytest

from scripts import job_notebook, kaggle_job

COMMAND = ["scripts/train.py", "--settings", "configs/a.yaml"]


@pytest.fixture
def folder(tmp_path) -> Path:
    job = tmp_path / "people"
    for name, text in {
        "bundle/job.json": json.dumps({"commit": "abcdef0123", "queues": [[COMMAND, ["scripts/train.py", "--b"]], []]}),
        "bundle/code/scripts/train.py": "print('training')\n", "bundle/code/configs/a.yaml": "epochs: 3\n",
        "notebook/kaggle_entry.py": "print('entry')\n",
        # the results are not in the order of the queue
        "output/result.json": json.dumps([{"gpu": 0, "command": ["scripts/train.py", "--b"], "exit_code": 1},
                                          {"gpu": 0, "command": COMMAND, "exit_code": 0}]),
        "output/logs/gpu0-0.log": "epoch 10%\repoch 100%\n\x1b[1mdone\x1b[0m\r\n\n",
    }.items():
        (job / name).parent.mkdir(parents=True, exist_ok=True)
        (job / name).write_text(text)
    return job


def read(path: Path) -> tuple[str, list[str]]:
    cells = json.loads(path.read_text())["cells"]
    return "\n".join("".join(c["source"]) for c in cells), ["".join(o["text"]) for c in cells for o in c.get("outputs", [])]


def test_notebook_holds_command_result_scores_log_and_code(folder, tmp_path):
    run = {"id": "r1", "name": "n", "experiment": "apcl/track-a/x", "status": "FINISHED", "start": "today", "details": {"eval_protocol": "smoke, not a result"}, "scores": {"mAP50": 0.51234}}
    text, outputs = read(job_notebook.save(folder, "colab/apcl-people", [run], tmp_path / "kept"))
    assert "`scripts/train.py --settings configs/a.yaml` | 0 |" in text and "`scripts/train.py --b` | 1 |" in text
    assert "`r1`" in text and "| mAP50 | 0.5123 |" in text and "smoke, not a result" in text and "abcdef0" in text and "colab/apcl-people" in text
    assert all(part in text for part in ("print('training')", "print('entry')", "epochs: 3"))
    assert outputs == ["epoch 100%\ndone"]


def test_job_that_failed_before_its_first_result_is_kept_with_the_log_of_kaggle(folder, tmp_path):
    (folder / "output/result.json").unlink()
    (folder / "output/logs/gpu0-0.log").unlink()
    pieces = [{"stream_name": "stderr", "time": 1, "data": "not the"}, {"stream_name": "stderr", "time": 2, "data": " same files: /kaggle/input/datasets/somebody/apcl-people-bundle/a\n"},
              {"stream_name": "stderr", "time": 3, "data": "/usr/lib/mistune.py:435: SyntaxWarning\n  cells\n[NbConvertApp] Writing\n"}]
    (folder / "output/apcl-people.log").write_text(json.dumps(pieces))
    text, outputs = read(job_notebook.save(folder, "kaggle/apcl-people", [], tmp_path / "kept"))
    assert text.count("no result") == 2 and "no finished run" in text and outputs == ["not the same files: /kaggle/input/datasets/<account>/apcl-people-bundle/a"]


def test_protocol_is_found_in_the_tags_and_a_job_without_output_folder_uses_the_log_of_colab(folder, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = mlflow.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.create_experiment("apcl/track-a/x", artifact_location=str(tmp_path / "artifacts"))
    for origin in ("colab/apcl-people", "colab/apcl-other"):
        run = client.create_run(experiment, tags={"origin": origin, "eval_protocol": "val split", "source_run_id": "old"})
        client.log_param(run.info.run_id, "epochs", 3)
    (found,) = job_notebook.runs_of("colab/apcl-people")
    assert found["details"] == {"run id in the log": "old", "epochs": "3", "eval_protocol": "val split"}
    (folder / "output/logs/gpu0-0.log").unlink()
    assert "No log" in read(job_notebook.save(folder, "colab/apcl-people", [found], tmp_path / "kept"))[0]
    (folder / "colab.log").write_text("from colab")
    monkeypatch.setattr(job_notebook, "NOTEBOOKS", tmp_path / "kept")
    text, outputs = read(job_notebook.save(folder, "colab/apcl-people", [found]))
    assert outputs == ["from colab"] and "eval_protocol: val split" in text


def test_results_come_home_even_if_the_notebook_cannot_be_made(tmp_path, monkeypatch, capsys):
    import tarfile

    from src.platform.tracking import import_runs

    out = tmp_path / "people/output"
    out.mkdir(parents=True)
    (out / "result.json").write_text("[]")
    tarfile.open(out / "mlflow.tar", "w").close()
    monkeypatch.setattr(kaggle_job, "folder_of", lambda name: tmp_path / name)
    monkeypatch.setattr(import_runs, "import_runs", lambda *_: {"old": "new"})
    monkeypatch.setattr(job_notebook, "runs_of", lambda origin: [])
    assert kaggle_job.bring_home("people", "kaggle/apcl-people") == ({"old": "new"}, [])  # there is no job.json
    assert "no notebook in experiments/notebooks" in capsys.readouterr().err


def test_scores_of_the_best_epoch_are_marked(tmp_path):
    folder = tmp_path / "job"
    (folder / "bundle").mkdir(parents=True)
    (folder / "bundle" / "job.json").write_text(json.dumps({"queues": [[["scripts/x.py"]]], "commit": "a" * 40}))
    run = {"name": "n", "id": "i", "experiment": "e", "status": "FINISHED", "start": "s", "details": {}}
    text = job_notebook.save(folder, "colab/x", [run | {"scores": {"last_kitti_mAP50": 0.7, "mAP50": 0.8}}], tmp_path).read_text()
    assert "| last_kitti_mAP50 | 0.7000 |" in text and "| mAP50 (best epoch on val, not comparable) | 0.8000 |" in text
    assert "| mAP50 | 0.8000 |" in job_notebook.save(folder, "colab/x", [run | {"scores": {"mAP50": 0.8}}], tmp_path).read_text()
