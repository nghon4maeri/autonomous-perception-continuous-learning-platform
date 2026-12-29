"""scripts/frame_selection.py: inputs, pool, choice and labels (no GPU, no network, made-up pictures)."""

import gzip
import json
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from datasets.adapters.bdd100k.keyframes import Keyframe
from scripts import frame_selection as sel

CAR = ("Car", (64.0, 72.0, 192.0, 216.0))


def _frame(*boxes, timeofday="night"):
    return Keyframe("rainy", timeofday, boxes)


def test_pool_leaves_out_recordings_of_the_val_split():
    keyframes = {"train": {"b-1": _frame(), "a-1": _frame(), "shared-1": _frame()}, "val": {"shared-2": _frame()}}
    assert sel.pool_of(keyframes) == ["a-1", "b-1"]


def test_pack_hashes_the_labelled_pictures_only(tmp_path):
    raw = {"name": "a-1", "attributes": {"weather": "clear", "timeofday": "daytime"}, "frames": [{"objects": []}]}
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        z.writestr("100k/train/a-1.json", json.dumps(raw))
    with zipfile.ZipFile(tmp_path / "i.zip", "w") as z:
        for name in ("train/a-1", "test/c-3"):
            z.writestr(f"bdd100k/images/100k/{name}.jpg", name)
    assert sel.pack(tmp_path / "l.zip", tmp_path / "i.zip", tmp_path / "out") == {"train": 1, "val": 0}
    assert json.loads(gzip.decompress((tmp_path / "out" / sel.HASHES).read_bytes())) == {"train/a-1.jpg": sel.sha256(b"train/a-1")}
    with zipfile.ZipFile(tmp_path / "i.zip", "w") as z:
        z.writestr("bdd100k/images/100k/train/other.jpg", "x")
    with pytest.raises(ValueError, match="1 labelled pictures are not in the archive"):
        sel.pack(tmp_path / "l.zip", tmp_path / "i.zip", tmp_path / "out")


def test_every_strategy_picks_the_same_number_from_the_same_pool():
    rng, n = np.random.default_rng(0), 200
    settings = yaml.safe_load(sel.SETTINGS.read_text()) | {"budget": 20}
    names = [f"r{i:03d}-1" for i in range(n)]
    signals = {"instability": rng.random(n), "brightness": np.full(n, 90.0), "sharpness": np.full(n, 300.0)}
    signals["brightness"][:5], signals["sharpness"][5:10], signals["instability"][:15] = 1, 1, 0.99
    signals["instability"][10:15] = np.nan
    vectors, known = rng.normal(size=(n, 384)), rng.normal(size=(10, 384))
    vectors[:10] = -known.sum(axis=0)  # the unusable pictures would be the most novel ones
    picks, good = sel.choose(names, signals, vectors, known, settings)
    assert set(picks) == {"random-42", "random-43", "random-44", "instability", "novelty_diversity"}
    assert all(len(set(p)) == 20 and not set(p) & set(names[:10]) for p in picks.values()) and good.sum() == n - 10
    assert not set(picks["instability"]) & set(names[10:15])  # without a box in either view


def test_content_of_a_choice_is_counted():
    content = sel.describe(["a-1", "a-2"], {"a-1": _frame(CAR, CAR), "a-2": _frame(timeofday="daytime")})
    assert content == {"pictures": 2, "without_objects": 1, "night": 1, "rain_or_snow": 2, "recordings": 1,
                       "boxes_Car": 2, "boxes_Pedestrian": 0, "boxes_Cyclist": 0}


def test_labels_are_written_next_to_links_of_the_pictures(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in/a-1.jpg").write_text("picture")
    frames = {"a-1": _frame(CAR), "b-1": _frame()}
    sel.write_labels(frames, ["a-1"], tmp_path / "in", tmp_path / "images", tmp_path / "labels", "bdd100k_")
    assert (tmp_path / "images/bdd100k_a-1.jpg").read_text() == "picture" and (tmp_path / "images/bdd100k_a-1.jpg").is_symlink()
    assert (tmp_path / "labels/bdd100k_a-1.txt").read_text() == "0 0.100000 0.200000 0.100000 0.200000"
    with pytest.raises(FileNotFoundError):
        sel.write_labels(frames, ["b-1"], tmp_path / "in", tmp_path / "images", tmp_path / "labels", "")


def test_picks_outside_the_pool_are_refused(tmp_path, monkeypatch):
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(yaml.safe_load(sel.SETTINGS.read_text()) | {"budget": 1}))
    sel.kf.save({"train": {"a-1": _frame(CAR), "v-1": _frame()}, "val": {"v-2": _frame()}}, tmp_path / sel.LABELS)
    monkeypatch.setattr(sel, "resolve_dataset_root", lambda name: tmp_path)
    for picked in (["v-1"], ["a-1", "v-1"], ["unknown"]):
        (tmp_path / sel.PICKS).write_text(json.dumps({"instability": picked}))
        with pytest.raises(ValueError, match="not 1 pictures of the pool"):
            sel.train(tmp_path, "instability", 42, "", tmp_path / "w", settings, None)


def test_training_that_is_not_in_the_settings_is_refused(tmp_path):
    for strategy, seed, model in (("people", 44, None), ("random", 42, None), ("people", 42, "yolo11x")):
        with pytest.raises(ValueError, match="more_people.yaml has no training"):
            sel.train(tmp_path, strategy, seed, "", tmp_path / "w", sel.PEOPLE, None, model)


def test_a_second_training_seed_learns_from_the_same_people():
    settings = yaml.safe_load(sel.PEOPLE.read_text()) | {"budget": 5}
    keyframes = {"train": {f"{i}-1": _frame(("Pedestrian", (0.0, 10.0, 20.0, 90.0))) for i in range(40)}, "val": {}}
    chosen = [sel.choose_people(keyframes, settings | {"seeds": seeds})["people"] for seeds in ([42], [42, 43], [43])]
    assert chosen[0] == chosen[1] != chosen[2] and len(chosen[0]) == 5


def test_people_are_chosen_by_their_height_and_not_from_val_recordings(tmp_path, monkeypatch, capsys):
    def person(height):
        return _frame(("Pedestrian", (0.0, 10.0, 20.0, 10.0 + height)))

    settings = tmp_path / "people.yaml"
    settings.write_text(yaml.safe_dump(yaml.safe_load(sel.PEOPLE.read_text()) | {"budget": 2}))
    monkeypatch.setattr(sel, "PEOPLE", settings)
    train = {"a-1": person(60), "b-1": person(59), "c-1": _frame(CAR), "d-1": person(200), "v-1": person(200)}
    sel.kf.save({"train": train, "val": {"v-2": _frame()}}, tmp_path / sel.LABELS)
    assert sel.main(["people", "--inputs", str(tmp_path)]) == 0
    assert sorted(json.loads((tmp_path / sel.PICKS).read_text())["people"]) == ["a-1", "d-1"]
    assert json.loads(capsys.readouterr().out)["people"]["boxes_Pedestrian"] == 2


def test_models_of_an_experiment_differ_only_in_size():
    configs = [yaml.safe_load((sel.REPO_ROOT / f"configs/detection/{m}_kitti.yaml").read_text())
               for m in yaml.safe_load(sel.PEOPLE.read_text())["training"]["models"]]
    assert [c.pop("model") for c in configs] == ["yolo11n", "yolo11s"] and configs[0] == configs[1]


def test_the_wide_training_differs_from_the_other_only_in_size_and_batch():
    narrow = yaml.safe_load(sel.PEOPLE.read_text())
    wide = yaml.safe_load(sel.PEOPLE.with_name("more_people_wide.yaml").read_text())
    assert (wide["training"].pop("imgsz"), wide["training"].pop("batch")) == (1280, 8) and narrow["training"].pop("imgsz") == 640
    assert wide["training"].pop("models") == ["yolo11s"] and narrow["training"].pop("models")
    assert wide.pop("experiment") != narrow.pop("experiment") and wide == narrow


@pytest.mark.parametrize(("imgsz", "batch"), [(640, 32), (1280, 8)])
def test_larger_pictures_are_scored_in_smaller_batches(tmp_path, monkeypatch, imgsz, batch):
    seen = {}

    class Model:
        def __init__(self, weights): ...
        def add_callback(self, *a): ...
        def val(self, **k):
            seen.update(k)
            return SimpleNamespace(names={0: "Car"}, box=SimpleNamespace(ap_class_index=[0], ap50=[0.5]))

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    monkeypatch.setattr(sel.YOLOTrainer, "_extract_metrics", staticmethod(lambda r: {"mAP50": 0.5}))
    sel.score(tmp_path / "w.pt", tmp_path / "d.yaml", imgsz, tmp_path)
    assert (seen["imgsz"], seen["batch"]) == (imgsz, batch)


def test_training_that_skipped_pictures_is_not_a_result(tmp_path):
    cache = tmp_path / "train.cache"
    with cache.open("wb") as f:  # the format of Ultralytics
        np.save(f, {"labels": [{}, {}], "version": "x"})
    sel.check_used(cache, 2)
    with pytest.raises(RuntimeError, match="2 of 3"):
        sel.check_used(cache, 3)


def test_another_base_model_is_refused_before_any_work(tmp_path, monkeypatch):
    sel.kf.save({"train": {"a-1": _frame(CAR)}, "val": {"v-2": _frame()}}, tmp_path / sel.LABELS)
    (tmp_path / sel.BASE).write_bytes(b"other")
    root = tmp_path / "data/kitti/object"
    (root / "ImageSets").mkdir(parents=True)
    (root / "ImageSets/train.txt").write_text("000001")
    monkeypatch.setattr(sel, "resolve_dataset_root", lambda name: root)
    with pytest.raises(ValueError, match="not the model of run"):
        sel.pick(tmp_path, tmp_path / "w", yaml.safe_load(sel.SETTINGS.read_text()))
    assert not (tmp_path / "w").exists()


@pytest.mark.parametrize("fails", [False, True])
def test_the_disk_is_free_for_the_next_training(tmp_path, monkeypatch, fails):
    def train(inputs, strategy, seed, weights_dir, work, settings_file, epochs, model):
        for folder in ("runs", "yolo", "bdd100k"):
            (work / folder).mkdir(parents=True)
        if fails:
            raise RuntimeError("stopped")
        return "id"

    monkeypatch.setattr(sel, "train", train)
    monkeypatch.setattr(sel.torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    argv = ["train", "--inputs", "i", "--strategy", "random", "--seed", "42", "--weights-dir", "w", "--work-dir", str(tmp_path / "w")]
    if fails:
        with pytest.raises(RuntimeError):
            sel.main(argv)
    else:
        assert sel.main(argv) == 0
    assert list((tmp_path / "w").iterdir()) == []


def test_without_a_gpu_nothing_starts(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sel.torch.cuda, "is_available", lambda: False)
    assert sel.main(["pick", "--inputs", str(tmp_path), "--work-dir", str(tmp_path)]) == 2
    assert "needs a GPU" in capsys.readouterr().err
