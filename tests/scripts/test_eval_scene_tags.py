"""scripts/eval_scene_tags.py with a stand-in instead of a model, and with a fake vLLM."""

import io
import json
import sys
import threading
import types
import zipfile

import numpy as np
import pytest
from PIL import Image

from datasets.adapters.bdd100k.keyframes import read_attributes
from scripts import eval_scene_tags as ev
from src.platform.labeling import scene_tags as st


@pytest.fixture
def root(tmp_path):
    archives = tmp_path / "bdd100k" / "archives"
    archives.mkdir(parents=True)
    with zipfile.ZipFile(archives / "bdd100k_labels.zip", "w") as labels, zipfile.ZipFile(archives / "bdd100k_images_100k.zip", "w") as images:
        for i in range(30):
            tags = {f: names[i % len(names)] for f, names in st.SCORED.items()}
            labels.writestr(f"100k/val/r{i}-a.json", json.dumps({"name": f"r{i}-a", "attributes": tags, "frames": []}))
            data = io.BytesIO()
            Image.fromarray(np.full((720, 1280, 3), 10 if tags["timeofday"] == "night" else 200, np.uint8)).save(data, "JPEG")
            images.writestr(f"100k/val/r{i}-a.jpg", data.getvalue())
        labels.writestr("100k/train/t-1.json", "{}")
    return tmp_path / "bdd100k"


def test_the_chain_runs_without_a_model(root, tmp_path, capsys):
    out = tmp_path / "out"
    assert ev.main(["--model", "stand-in", "--pictures", "30", "--bdd100k-root", str(root), "--out", str(out)]) == 0
    r = json.loads((out / "report.json").read_text())
    assert r["attributes"]["timeofday"]["balanced_accuracy"] == pytest.approx(2 / 3) and r["attributes"]["weather"]["gain_points"] == 0
    assert any("the rule is for" in f for f in r["failed"])
    with pytest.raises(SystemExit):  # the answers of another run stay
        ev.main(["--model", "stand-in", "--bdd100k-root", str(root), "--out", str(out)])
    assert not r["passed"] and "the stand-in is not a model" in r["failed"] and r["valid_json"] == r["valid_json_free"] == 1
    assert r["pictures_hash"] == st.pictures_hash(list(read_attributes(root / "archives" / "bdd100k_labels.zip", "val")))
    (out / "report.json").unlink()
    ev.main(["--score", "--bdd100k-root", str(root), "--out", str(out)])
    assert json.loads((out / "report.json").read_text()) == r
    with pytest.raises(SystemExit):  # nothing about the stand-in goes to MLflow
        ev.main(["--score", "--log", "--bdd100k-root", str(root), "--out", str(out)])
    for wrong in ([], ["--score", "--model", "stand-in"]):
        with pytest.raises(SystemExit):
            ev.main([*wrong, "--out", str(out)])


def test_a_model_is_asked_greedily_with_and_without_the_schema(monkeypatch, tmp_path):
    calls = []

    class LLM:
        def __init__(self, **settings):
            self.settings = settings
            calls.append(settings)

        def chat(self, messages, params, **more):
            calls.append((messages, params, more))
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="{}")])]

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = LLM, lambda **k: k
    vllm.sampling_params = types.ModuleType("vllm.sampling_params")
    vllm.sampling_params.StructuredOutputsParams = lambda **k: k
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", vllm.sampling_params)
    monkeypatch.delenv("HF_HOME", raising=False)
    with pytest.raises(SystemExit, match="HF_HOME"):
        ev.vllm_model({"id": "m", "revision": "r"})
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    answer = ev.vllm_model({"id": "m", "revision": "r"})
    assert calls[0]["model"] == "m" and calls[0]["revision"] == "r" and calls[0]["dtype"] == "bfloat16"
    assert calls[0]["mm_processor_kwargs"]["size"]["longest_edge"] >= 1280 * 720  # the limit makes no picture smaller
    picture = Image.new("RGB", (4, 4))
    assert answer(picture, True) == answer(picture, False) == "{}"
    (messages, held, more), (_, free, _) = calls[1:]
    assert held["temperature"] == free["temperature"] == 0 and held["structured_outputs"] == {"json": st.SCHEMA} and "structured_outputs" not in free
    assert messages[0]["content"][0]["image_pil"] is picture and more["chat_template_kwargs"] == {"enable_thinking": False}


def test_both_ways_of_answering_are_kept_apart(root):
    asked, saves = [], []

    def answer(picture, held):
        asked.append((picture.getextrema()[0][1], held))
        return "held" if held else "free"

    r = ev.ask(answer, ["r0-a", "r1-a"], root / "archives" / "bdd100k_images_100k.zip", lambda o: saves.append(len(o["held"])))
    assert set(r["held"].values()) == {"held"} and set(r["free"].values()) == {"free"} and r["blind"] == "held" and saves == [1]
    assert asked[0] == (0, True) and len(asked) == 5 and all(bright for bright, _ in asked[1:])


def test_the_highest_memory_is_kept_and_a_failure_shows():
    values = iter([3.0, 5.0, 4.0])
    done = threading.Event()

    def read():
        if (v := next(values, None)) is None:
            done.set()
            raise OSError("no GPU")
        return v

    with ev.Peak(read, every_s=0.001) as peak:
        assert done.wait(5)
    assert peak.value == 5 and isinstance(peak.failed, OSError)


def _real(root, tmp_path, monkeypatch, **more):
    """A run of a real model of the spec that answers everything right, saved as main() does."""
    labels = read_attributes(root / "archives" / "bdd100k_labels.zip", "val")
    spec = ev.yaml.safe_load(ev.SPEC.read_text())
    spec["experiment"]["split_hash"] = st.pictures_hash(list(labels))
    monkeypatch.setattr(ev, "SPEC", tmp_path / "spec.yaml")
    ev.SPEC.write_text(ev.yaml.safe_dump(spec))
    right = {n: json.dumps(t) for n, t in labels.items()}
    unknown = json.dumps(dict.fromkeys(st.ANSWERS, st.UNKNOWN))
    saved = {"model": "qwen3-vl-2b", "revision": spec["experiment"]["models"]["qwen3-vl-2b"]["revision"], "prompt_hash": ev.prompt_hash(),
             "held": right, "free": dict.fromkeys(right, "no"), "blind": unknown, "memory_gb": 7.0} | more  # fmt: skip
    (tmp_path / ev.SAVED).write_text(json.dumps(saved))
    monkeypatch.setattr(st, "MIN_PICTURES", 30)
    return ["--score", "--log", "--bdd100k-root", str(root), "--out", str(tmp_path)]


def test_a_good_model_passes_and_is_logged(root, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    monkeypatch.setenv("APCL_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    assert ev.main(_real(root, tmp_path, monkeypatch)) == 0
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["passed"] and r["usable_tags"] == list(st.SCORED) and r["valid_json_free"] == 0
    run, = mlflow.search_runs(search_all_experiments=True, output_format="list")
    assert run.data.metrics["passed"] == 1 and run.data.params["prompt_hash"] == ev.prompt_hash()
    assert run.data.params["split_hash"] == r["pictures_hash"]


@pytest.mark.parametrize("changed", [{"revision": "0" * 40}, {"prompt_hash": "other"}])
def test_answers_of_another_prompt_or_revision_are_not_logged(root, tmp_path, monkeypatch, changed):
    with pytest.raises(SystemExit):
        ev.main(_real(root, tmp_path, monkeypatch, **changed))


def test_models_of_the_spec_are_pinned():
    import yaml

    models = yaml.safe_load(ev.SPEC.read_text())["experiment"]["models"]
    assert all(len(m["revision"]) == 40 and m["precision"] in ("BF16", "FP8") and m["licence"] == "Apache-2.0" for m in models.values())
