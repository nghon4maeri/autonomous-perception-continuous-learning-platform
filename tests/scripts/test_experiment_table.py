"""scripts/experiment_table.py on made-up specs, and the specs of the repo themselves."""

import json

import pytest
import yaml

from scripts import experiment_table as et

RUN = "0123456789abcdef0123456789abcdef"
GOOD = {"status": "FINISHED", "deleted": False, "params": {"split_hash": "x", "seed": "42"}}


def spec(folder, name, **changes):
    content = {"hypothesis": "h", "dataset": "kitti", "status": "negative", "rule_met": False, "conclusion": "Loses 5% & more | than_before",
               "results": {"run": RUN, "gain": "-5.0 [-7.1, -2.2]"}, "seed": 42} | changes
    (folder / name).mkdir()
    (folder / name / "spec.yaml").write_text(yaml.safe_dump({"experiment": {k: v for k, v in content.items() if v is not None}}))


def test_all_three_files_hold_the_words_of_the_spec(tmp_path, monkeypatch, capsys):
    (tmp_path / "e").mkdir()
    spec(tmp_path / "e", "a-try")
    spec(tmp_path / "e", "later", status="planned", rule_met=None, conclusion=None, results=None)
    monkeypatch.setattr(et, "mlflow_lookup", lambda: lambda run_id: GOOD)
    assert et.main(["--out", str(tmp_path / "o"), "--experiments", str(tmp_path / "e")]) == 0
    assert capsys.readouterr().out == "2 experiments: 1 rule not met, 1 not started. The runs were looked up in MLflow; 0 problems.\n"
    table = json.loads((tmp_path / "o/experiments.json").read_text())
    assert table["experiments"][0]["runs"] == [RUN] and table["experiments"][0]["results"]["results"]["gain"] == "-5.0 [-7.1, -2.2]"
    assert f"| a-try | kitti | rule not met | Loses 5% & more \\| than_before | {RUN[:8]} |" in (tmp_path / "o/experiments.md").read_text()
    assert r"a-try & kitti & rule not met & Loses 5\% \& more \textbar{} than\_before & " + RUN[:8] + r" \\" in (tmp_path / "o/experiments.tex").read_text()


@pytest.mark.parametrize(("run", "problem"), [
    (None, "is not on the server"), (GOOD | {"status": "FAILED"}, "has the status FAILED"), (GOOD | {"deleted": True}, "was deleted"),
    (GOOD | {"params": {"seed": "42"}}, "has no parameter split_hash"),
])
def test_a_bad_run_is_named(tmp_path, monkeypatch, run, problem):
    (tmp_path / "e").mkdir()
    spec(tmp_path / "e", "a")
    monkeypatch.setattr(et, "mlflow_lookup", lambda: lambda run_id: run)
    assert et.main(["--out", str(tmp_path / "o"), "--experiments", str(tmp_path / "e")]) == 1
    assert f"a: run {RUN} {problem}" in (tmp_path / "o/experiments.md").read_text()


@pytest.mark.parametrize(("change", "problem"), [
    ({"rule_met": None}, "does not say rule_met"), ({"rule_met": True}, "negative although"), ({"conclusion": None}, "without a conclusion"),
    ({"results": {"gain": 1}}, "without a run"), ({"status": "done"}, "unknown status"), ({"status": "running"}, "says rule_met already"),
    ({"status": "planned", "rule_met": None}, "has a conclusion already"), ({"seed": RUN[:-1]}, "not a run id"), ({"seed": RUN.upper()}, "not a run id"),
])
def test_an_incomplete_spec_is_named(tmp_path, change, problem):
    spec(tmp_path, "a", **change)
    (found, *_) = et.collect(tmp_path, None)["problems"]
    assert problem in found


def test_without_mlflow_the_table_says_so(tmp_path):
    spec(tmp_path, "a")
    assert "NOT looked up" in et.markdown(et.collect(tmp_path, None))


def test_no_experiments_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        et.collect(tmp_path, None)


def test_the_specs_of_this_repo_are_complete():
    table = et.collect(et.REPO_ROOT / "experiments", None)
    assert table["problems"] == [] and len(table["experiments"]) >= 17
