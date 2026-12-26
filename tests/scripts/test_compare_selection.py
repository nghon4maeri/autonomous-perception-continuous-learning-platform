"""scripts/compare_selection.py on a local MLflow store with made-up results per picture."""

import hashlib
from pathlib import Path

import mlflow
import numpy as np
import pytest
import yaml

from datasets.adapters.bdd100k import keyframes as kf
from scripts import compare_selection as cs
from src.common.val_stats import ValStats

SETTINGS = yaml.safe_load(cs.SETTINGS.read_text())
NAMES = [f"r{i // 2:03d}-{i % 2}" for i in range(80)]  # two pictures for each recording


def _stats(hit_rate, seed):
    """One object of every class in each picture; ``hit_rate`` of them are found."""
    n, rng = len(NAMES), np.random.default_rng(seed)
    return ValStats(images=np.array(NAMES), det_image=np.tile(np.arange(n), 3), det_conf=rng.random(3 * n),
                    det_class=np.repeat([0, 1, 2], n).astype(np.int16), det_tp50=np.arange(3 * n) % 20 < 20 * hit_rate,
                    gt_image=np.tile(np.arange(n), 3), gt_class=np.repeat([0, 1, 2], n).astype(np.int16))


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment(cs.EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())
    frames = {n: kf.Keyframe("rainy" if i % 5 == 0 else "clear", "night" if i % 4 == 0 else "daytime", ()) for i, n in enumerate(NAMES)}
    kf.save({"train": {}, "val": frames}, tmp_path / "labels")

    def run(strategy, seed, hit_rate=0.5, logged=None, tags=None, **params):
        stats = _stats(hit_rate, 7)
        same = dict.fromkeys(cs.SAME, "x") | {"train_epochs": str(SETTINGS["training"]["epochs"]), "profile": "local-gpu",
                                              "bdd100k_labels_sha256": hashlib.sha256((tmp_path / "labels").read_bytes()).hexdigest()}
        with mlflow.start_run(experiment_id=exp, tags={"step": "train", "source": "real", **(tags or {})}) as r:
            mlflow.log_params(same | {"strategy": strategy, "seed": seed, "selection_config_hash": cs.hash_config_file(cs.SETTINGS)} | params)
            for name in ("bdd100k", "kitti"):
                stats.save(tmp_path / f"val_stats_{name}.npz")
                mlflow.log_artifact(str(tmp_path / f"val_stats_{name}.npz"))
                mlflow.log_metric(f"last_{name}_mAP50", stats.map50() if logged is None else logged)
        return r.info.run_id

    def all_runs(rates, skip=()):
        return {(s, seed): run(s, seed, r) for s, r in rates.items() for seed in SETTINGS["seeds"] if (s, seed) not in skip}

    return type("Store", (), {"run": staticmethod(run), "all": staticmethod(all_runs), "labels": tmp_path / "labels"})


RATES = {"random": 0.5, "instability": 0.8, "novelty_diversity": 0.5}


def test_decision_follows_the_rule_and_is_logged(store, capsys):
    runs = store.all(RATES)
    store.run("random", 42, tags={"archived": "true"})
    store.run("random", 42, tags={"source": "fixture"})
    assert cs.main(["--labels", str(store.labels)]) == 0
    out = capsys.readouterr().out
    assert "instability: BETTER than random" in out and "novelty_diversity: not shown to be better" in out
    (logged,) = mlflow.search_runs(experiment_names=[cs.EXPERIMENT], filter_string="tags.step = 'compare'", output_format="list")
    m = logged.data.metrics
    assert m["instability_better"] == 1 and m["novelty_diversity_better"] == 0 and m["novelty_diversity_gain_pp"] == 0
    assert m["instability_low_pp"] > 0 and {f"instability_gain_pp_seed{s}" for s in SETTINGS["seeds"]} <= m.keys()
    result = mlflow.artifacts.load_dict(f"{logged.info.artifact_uri}/comparison.json")
    assert (result["pictures"], result["recordings"]) == (80, 40)
    assert result["models"]["random-42"]["run"] == runs["random", 42]
    assert {"mAP50", "Car", "Pedestrian", "Cyclist", "night", "day", "rain_or_snow", "KITTI"} == result["mean_percent"]["random"].keys()


def _fails(store, capsys, word):
    assert cs.main(["--labels", str(store.labels)]) == 1
    assert word in capsys.readouterr().err
    assert not mlflow.search_runs(experiment_names=[cs.EXPERIMENT], filter_string="tags.step = 'compare'", output_format="list")


def test_compared_params_are_ones_that_a_training_logs():
    """The made-up runs here have every param by construction; a name that no training logs would refuse all real ones."""
    root = Path(cs.__file__).parents[1]
    code = "".join((root / f).read_text() for f in ("scripts/frame_selection.py", "src/perception/detection/trainer.py",
                                                     "src/platform/tracking/mlflow_helpers.py"))
    config = yaml.safe_load((root / "configs/detection/yolo11n_kitti.yaml").read_text()) | SETTINGS["training"] | {"batch": 16}
    for name in cs.SAME:
        assert f'"{name}"' in code or name.removeprefix("train_") in config and name.startswith("train_"), name


def test_missing_or_double_training_is_no_result(store, capsys):
    store.all(RATES, skip={("instability", 44)})
    _fails(store, capsys, "missing trainings: [('instability', 44)]")
    store.run("instability", 44)
    store.run("instability", 44)
    _fails(store, capsys, "two trainings of ('instability', 44)")


@pytest.mark.parametrize("change, word", [
    ({"picks_sha256": "other"}, "differ in picks_sha256"), ({"selection_config_hash": "other"}, "other rules"),
    ({"train_epochs": "1"}, "differ in train_epochs"), ({"logged": 0.9}, "was logged"),
])
def test_trainings_under_other_conditions_are_refused(store, capsys, change, word):
    store.all(RATES, skip={("random", 43)})
    store.run("random", 43, **change)
    _fails(store, capsys, word)


def test_other_label_file_is_refused(store, capsys):
    store.all(RATES)
    frames = kf.load(store.labels)
    frames["val"]["r999-0"] = kf.Keyframe("clear", "night", ())
    kf.save(frames, store.labels)
    _fails(store, capsys, "not the label file of the trainings")


def test_models_scored_on_other_pictures_are_refused(store, capsys):
    frames = kf.load(store.labels)
    frames["val"]["r999-0"] = kf.Keyframe("clear", "night", ())
    kf.save(frames, store.labels)  # before the trainings: the same labels, but one picture was never scored
    store.all(RATES)
    _fails(store, capsys, "whole val split")
