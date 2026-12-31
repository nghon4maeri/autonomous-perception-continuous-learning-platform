#!/usr/bin/env python
"""One table of all experiments, the ones that failed too, from experiments/*/spec.yaml, after checking the MLflow runs they name.

    set -a; . ./.env; set +a
    python scripts/experiment_table.py --out <folder>          # experiments.md, experiments.json, experiments.tex
    python scripts/experiment_table.py --out <folder> --offline   # without MLflow; the table says that nothing was checked

Every word and number is copied from the specs, none is computed or shortened here. An experiment that has ended must say with ``rule_met`` whether its rule,
written before the results, was met ("no rule" when there was none), and it must name at least one run. A run must be on the server, finished, and hold the parameters
split_hash and seed. Whatever is wrong is printed and stands in the JSON file, and the exit code is 1.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENDED, OPEN = ("complete", "negative"), ("draft", "planned", "running")
NO_RULE = "no rule"  # a first look, for which nothing was fixed before
RUN_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
NEARLY = re.compile(r"\b[0-9a-fA-F]{30,34}\b")  # with a letter too few or too many, or in capitals
LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
         "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
Lookup = Callable[[str], dict[str, Any] | None]


def read(spec: Path) -> tuple[dict[str, Any], list[str]]:
    """-> (row of the table, what is wrong with the spec)"""
    text = spec.read_text()
    raw = yaml.safe_load(text)["experiment"]
    status, met, problems = raw.get("status"), raw.get("rule_met"), []
    if status not in (*ENDED, *OPEN):
        problems.append(f"unknown status {status!r}")
    conclusion = raw.get("conclusion") or raw.get("decision")
    runs = sorted(set(RUN_ID.findall(text)))  # also those in comments
    if status in ENDED:
        if met not in (True, False, NO_RULE):
            problems.append(f"has ended and does not say rule_met: true, false or {NO_RULE}")
        if status == "negative" and met is True:
            problems.append("is negative although its rule was met")
        problems += [f"has ended without {what}" for what, there in (("a conclusion", conclusion), ("a run in MLflow", runs)) if not there]
    elif met is not None:
        problems.append(f"is {status} and says rule_met already")
    results = {k: raw[k] for k in raw if k in ("result", "results", "first_result", "second_result")}
    if status in OPEN and conclusion:
        problems.append(f"is {status} and has a conclusion already")
    problems += [f"names {i}, which is not a run id" for i in sorted(set(NEARLY.findall(text))) if not RUN_ID.fullmatch(i)]
    return {
        "experiment": spec.parent.name, "status": status, "rule_met": met, "hypothesis": raw.get("hypothesis"), "dataset": raw.get("dataset"),
        "split": raw.get("split"), "split_hash": raw.get("split_hash"), "seed": raw.get("seed"), "conclusion": conclusion, "results": results or None,
        "mlflow_experiment": raw.get("mlflow_experiment"), "runs": runs, "spec": f"experiments/{spec.parent.name}/spec.yaml",
    }, problems


def check_run(run: dict[str, Any] | None) -> list[str]:
    if run is None:
        return ["is not on the server"]
    out = [] if run["status"] == "FINISHED" else [f"has the status {run['status']}"]
    if run["deleted"]:
        out.append("was deleted")
    return out + [f"has no parameter {name}" for name in ("split_hash", "seed") if name not in run["params"]]


def collect(folder: Path, lookup: Lookup | None) -> dict[str, Any]:
    rows, problems = [], []
    for spec in sorted(folder.glob("*/spec.yaml")):
        row, wrong = read(spec)
        if lookup is not None:
            for i in row["runs"]:
                wrong += [f"run {i} {p}" for p in check_run(lookup(i))]
        rows.append(row)
        problems += [f"{row['experiment']}: {w}" for w in wrong]
    if not rows:
        raise FileNotFoundError(f"no */spec.yaml in {folder}")
    return {"runs_checked": lookup is not None, "problems": problems, "experiments": rows}


def outcome(row: dict[str, Any]) -> str:
    if row["status"] in OPEN:
        return "running" if row["status"] == "running" else "open, names runs" if row["runs"] else "not started"
    return {True: "rule met", False: "rule not met", NO_RULE: NO_RULE}.get(row["rule_met"], "not stated")


def summary(table: dict[str, Any]) -> str:
    kinds = [outcome(r) for r in table["experiments"]]
    count = ", ".join(f"{kinds.count(k)} {k}" for k in ("rule met", "rule not met", NO_RULE, "not stated", "running", "open, names runs", "not started") if k in kinds)
    checked = "The runs were looked up in MLflow" if table["runs_checked"] else "The runs were NOT looked up in MLflow"
    return f"{len(kinds)} experiments: {count}. {checked}; {len(table['problems'])} problems."


def cells(row: dict[str, Any]) -> list[str]:
    """Experiment, dataset, outcome, conclusion and runs. The first 8 characters name a run; the JSON file has all 32."""
    return [" ".join(str(c).split()) for c in (
        row["experiment"], row["dataset"] or "", outcome(row), row["conclusion"] or "", " ".join(i[:8] for i in row["runs"]))]


HEAD = ["Experiment", "Data", "Outcome", "Conclusion", "MLflow runs"]


def markdown(table: dict[str, Any]) -> str:
    rows = [HEAD, ["---"] * len(HEAD), *([c.replace("|", "\\|") for c in cells(r)] for r in table["experiments"])]
    lines = [summary(table), "", *(f"| {' | '.join(r)} |" for r in rows)]
    if table["problems"]:
        lines += ["", "Problems:", *(f"- {p}" for p in table["problems"])]
    return "\n".join(lines) + "\n"


def latex(table: dict[str, Any]) -> str:
    """A longtable. Needs the packages longtable and booktabs."""
    def line(values: list[str]) -> str:
        return " & ".join("".join(LATEX.get(ch, ch) for ch in v) for v in values) + r" \\"

    return "\n".join([
        f"% {summary(table)}", *(f"% problem: {p}" for p in table["problems"]),
        r"\begin{longtable}{p{.15\linewidth}p{.15\linewidth}p{.09\linewidth}p{.41\linewidth}p{.1\linewidth}}", r"\toprule", line(HEAD), r"\midrule", r"\endhead",
        *(line(cells(r)) for r in table["experiments"]), r"\bottomrule", r"\end{longtable}"]) + "\n"


def mlflow_lookup() -> Lookup:
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    from src.platform.tracking.mlflow_helpers import resolve_tracking_uri

    client = MlflowClient(tracking_uri=resolve_tracking_uri())
    client.search_experiments(max_results=1)  # an unreachable server is no missing run

    def lookup(run_id: str) -> dict[str, Any] | None:
        try:
            run = client.get_run(run_id)
        except MlflowException as e:
            if e.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        return {"status": run.info.status, "deleted": run.info.lifecycle_stage != "active", "params": run.data.params}

    return lookup


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experiments", type=Path, default=REPO_ROOT / "experiments")
    ap.add_argument("--offline", action="store_true", help="do not look the runs up")
    args = ap.parse_args(argv)
    table = collect(args.experiments, None if args.offline else mlflow_lookup())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("json", json.dumps(table, indent=1, ensure_ascii=False, default=str) + "\n"), ("md", markdown(table)), ("tex", latex(table))):
        (args.out / f"experiments.{name}").write_text(text)
    print(summary(table))
    for problem in table["problems"]:
        print(f"  {problem}", file=sys.stderr)
    return 1 if table["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
