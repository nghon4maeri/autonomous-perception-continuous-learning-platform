#!/usr/bin/env python
"""Keep what a job on Kaggle or Colab ran, and what came out, as a notebook to read: experiments/notebooks/<name>.ipynb.

    set -a; . ./.env; set +a
    python scripts/job_notebook.py --name det3d-xyz --origin kaggle/apcl-det3d-xyz

scripts/kaggle_job.py and scripts/colab_job.py do this themselves when they fetch results. The command is for jobs that
failed before that. The jobs ran as scripts; the notebook is put together afterwards from the files of runs/kaggle/<name>:
the code is a copy of what was sent, the output is the end of each log, the scores come from the MLflow server.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

NOTEBOOKS = REPO_ROOT / "experiments" / "notebooks"
LAST_LINES, WIDTH = 25, 220
KAGGLE_ENDS = re.compile(r"^.*(mistune\.py|/nbconvert/|\[NbConvertApp\]).*", re.M)  # Kaggle turns the script into a page, after its end
ACCOUNT = re.compile(r"(?<=/kaggle/input/datasets/)[^/\s]+(?=/apcl-)")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def last_lines(log: Path) -> str:
    """The end of a log as a person saw it: a progress bar only in its last state, no colours."""
    text = log.read_bytes().decode(errors="replace")  # read_text would make a new line of every step of a bar
    if text.startswith("[{"):  # the log of a Kaggle notebook is a list of pieces of text
        text = "".join(piece["data"] for piece in json.loads(text))
    if ends := KAGGLE_ENDS.search(text):
        text = text[: ends.start()]
    text = ACCOUNT.sub("<account>", text)
    lines = [ANSI.sub("", line.rstrip("\r").rsplit("\r", 1)[-1]).rstrip()[:WIDTH] for line in text.split("\n")]
    return "\n".join([line for line in lines if line][-LAST_LINES:])


def runs_of(origin: str) -> list[dict]:
    """The runs on the MLflow server that came from this job, oldest first."""
    from mlflow.tracking import MlflowClient

    from src.platform.tracking.mlflow_helpers import resolve_tracking_uri

    client = MlflowClient(resolve_tracking_uri())
    names = {e.experiment_id: e.name for e in client.search_experiments()}
    found = client.search_runs(list(names), f"tags.origin = '{origin}'", order_by=["attributes.start_time ASC"])
    return [{"id": r.info.run_id, "name": r.info.run_name, "experiment": names[r.info.experiment_id], "status": r.info.status,
             "start": datetime.fromtimestamp(r.info.start_time / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC"),
             "details": {"run id in the log": r.data.tags.get("source_run_id", "unknown")} | {
                 k: v for k, v in sorted((r.data.params | r.data.tags).items()) if "protocol" in k or k in ("epochs", "train_epochs")},
             "scores": {k: v for k, v in sorted(r.data.metrics.items()) if "AP" in k}} for r in found]


def cell(kind: str, text: str, output: str | None = None) -> dict:
    made = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        made |= {"execution_count": None, "outputs": [] if output is None else [
            {"output_type": "stream", "name": "stdout", "text": output.splitlines(keepends=True)}]}
    return made


def save(folder: Path, origin: str, runs: list[dict], target: Path | None = None) -> Path:
    """``folder``: the folder of the job with ``bundle/``, ``notebook/`` and, if it got that far, ``output/``."""
    target = target or NOTEBOOKS
    job = json.loads((folder / "bundle" / "job.json").read_text())
    code, output = folder / "bundle" / "code", folder / "output"
    commands = {f"gpu{g}-{i}": c for g, queue in enumerate(job["queues"]) for i, c in enumerate(queue)}
    results = json.loads((output / "result.json").read_text()) if (output / "result.json").is_file() else []
    codes = {(r["gpu"], *r["command"]): r["exit_code"] for r in results}  # not in the order of the queue
    head = [f"# {folder.name}", "", f"Ran as a script at `{origin}`, code of commit `{job['commit'][:7]}`. Put together afterwards by "
            "`scripts/job_notebook.py`; do not run it from here.", "", "| Command | Exit code |", "|---|---|"]
    for name, words in commands.items():
        ended = codes.get((int(name[3]), *words), "no result")
        head.append(f"| {name}: `{shlex.join(words)}` | {ended} |")
    cells = [cell("markdown", "\n".join(head))]
    table = ["## Runs on the MLflow server", ""]
    for r in runs:
        table += [f"**{r['name']}**, `{r['id']}`, {r['experiment']}, {r['status']}, started {r['start']}", ""]
        table += [f"{k}: {v}\n" for k, v in r["details"].items()]
        if r["scores"]:
            both = any(k.startswith("last_") for k in r["scores"])  # then the others are of the best epoch, which the val split chose
            table += ["| Metric | Last value |", "|---|---|", *(
                f"| {k}{' (best epoch on val, not comparable)' if both and not k.startswith('last_') else ''} | {v:.4f} |"
                for k, v in r["scores"].items()), ""]
    cells.append(cell("markdown", "\n".join(table if runs else [*table, "None: the job left no finished run."])))
    logs = sorted((output / "logs").glob("*.log")) or sorted(output.glob("*.log")) or sorted(folder.glob("colab.log"))
    if not logs:
        cells.append(cell("markdown", "No log of this job was kept."))
    for log in logs:
        words = commands.get(log.stem)
        cells.append(cell("code", f"# end of {log.name}" + (f"\n!python {shlex.join(words)}" if words else ""), last_lines(log)))
    cells.append(cell("markdown", "## Code as it was sent"))
    settings = {w for words in commands.values() for w in words if w.endswith((".yaml", ".yml"))}
    for path in [folder / "notebook" / "kaggle_entry.py", *(code / s for s in sorted({c[0] for c in commands.values()} | settings))]:
        if path.is_file():
            name = path.name if path.parent.name == "notebook" else str(path.relative_to(code))
            text = path.read_text()
            cells.append(cell("code", f"# {name}\n{text}") if path.suffix == ".py" else cell("markdown", f"`{name}`\n\n```yaml\n{text}\n```"))
    cells.append(cell("markdown", f"`job.json`\n\n```json\n{json.dumps(job, indent=1)}\n```"))
    for number, made in enumerate(cells):
        made["id"] = f"cell-{number}"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{folder.name}.ipynb"
    path.write_text(json.dumps({"cells": cells, "metadata": {"language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5},
                               indent=1, ensure_ascii=False) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="name of the job, a folder of runs/kaggle")
    ap.add_argument("--origin", required=True, help="the tag origin of its runs, e.g. kaggle/apcl-teacher or colab/apcl-people-n")
    args = ap.parse_args(argv)
    print(save(REPO_ROOT / "runs" / "kaggle" / args.name, args.origin, runs_of(args.origin)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
