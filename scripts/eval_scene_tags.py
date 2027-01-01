#!/usr/bin/env python
"""Does a vision language model look at the picture when it names weather, time and place? Rule: experiments/vlm-scene-tagging/spec.yaml.

    python scripts/eval_scene_tags.py --model stand-in --out <folder>          # no GPU, no download: checks the chain only
    HF_HOME=<folder with room> python scripts/eval_scene_tags.py --model qwen3-vl-2b --out <folder>   # GPU, nothing else on it
    python scripts/eval_scene_tags.py --out <folder> --score                   # scores the saved answers again
    python scripts/eval_scene_tags.py --out <folder> --score --log             # and logs them to MLflow (not for the stand-in)

A real model needs vLLM, which brings its own PyTorch: use a separate environment, and this project's for --score --log. The first use
downloads the weights (3.5 to 4.6 GB) to $HF_HOME, which must be set. A drive must not be running: the model needs the whole GPU.
The pictures are read from the archives of BDD100K; nothing is unpacked.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from datasets.adapters.bdd100k.keyframes import SIZE, read_attributes  # noqa: E402
from datasets.adapters.paths import resolve_dataset_root  # noqa: E402
from src.platform.labeling import scene_tags as st  # noqa: E402

SPEC = REPO_ROOT / "experiments" / "vlm-scene-tagging" / "spec.yaml"
STAND_IN, PICTURES, SAVED = "stand-in", 600, "answers.json"
MAX_TOKENS = 64
MAX_PIXELS = 1_000_000  # the model makes 1280 x 704 of our pictures, also without this limit; by default vLLM keeps memory for 16 million

Answer = Callable[[Image.Image, bool], str]  # (picture, held to the schema) -> what the model wrote


def stand_in(picture: Image.Image, held: bool) -> str:
    """Not a model: tells day from night by the mean brightness and guesses the rest. It shows that the chain sees the difference."""
    brightness = np.asarray(picture.convert("L")).mean()
    tags = {"weather": "clear", "timeofday": "night" if brightness < 60 else "daytime", "scene": "city street"}
    return json.dumps(tags)


def vllm_model(settings: Mapping[str, str], gpu_share: float = 0.85) -> Answer:
    """``gpu_share``: of the memory of the GPU, all of which vLLM takes at once."""
    if not os.getenv("HF_HOME"):
        raise SystemExit("set HF_HOME to a folder with room for the weights")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(
        model=settings["id"], revision=settings["revision"], dtype="bfloat16", seed=0, max_model_len=2048, max_num_seqs=1,
        gpu_memory_utilization=gpu_share, enforce_eager=True, limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_cache_gb=0,
        mm_processor_kwargs={"size": {"shortest_edge": 65536, "longest_edge": MAX_PIXELS}},
    )  # an FP8 model says so in its own config; bfloat16 is then the type of the rest  # fmt: skip
    greedy = {"temperature": 0.0, "max_tokens": MAX_TOKENS}
    params = {
        True: SamplingParams(**greedy, structured_outputs=StructuredOutputsParams(json=st.SCHEMA)),
        False: SamplingParams(**greedy),
    }

    def answer(picture: Image.Image, held: bool) -> str:
        content = [{"type": "image_pil", "image_pil": picture}, {"type": "text", "text": st.PROMPT}]
        out = llm.chat([{"role": "user", "content": content}], params[held], use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        return out[0].outputs[0].text

    return answer


def gpu_memory_gb() -> float:
    """In use on the whole GPU, by all programs."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return max(map(float, out.stdout.split())) / 1024


class Peak:
    """The highest value of ``read``, looked at twice a second in the background."""

    def __init__(self, read: Callable[[], float], every_s: float = 0.5) -> None:
        self.every_s, self.read, self.value, self.end = every_s, read, read(), threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.failed: Exception | None = None

    def _watch(self) -> None:
        while not self.end.wait(self.every_s):
            try:
                self.value = max(self.value, self.read())
            except Exception as e:  # shown at the end: a run without the memory does not count
                self.failed = e
                return

    def __enter__(self) -> Peak:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.end.set()
        self.thread.join()


def ask(answer: Answer, names: list[str], archive: Path, save: Callable[[dict], None]) -> dict:
    """The answers with each picture, held to the schema and free, and the one with a black picture, which is the same for all."""
    out: dict = {"held": {}, "free": {}, "blind": answer(Image.new("RGB", SIZE), True)}
    with zipfile.ZipFile(archive) as z:
        for i, name in enumerate(names):
            picture = Image.open(io.BytesIO(z.read(f"100k/val/{name}.jpg"))).convert("RGB")
            if picture.size != SIZE:
                raise ValueError(f"{name}: {picture.size}, expected {SIZE}")
            out["held"][name], out["free"][name] = answer(picture, True), answer(picture, False)
            if i % 50 == 0:
                print(f"{i + 1}/{len(names)} {out['held'][name]}", flush=True)
                save(out)
    return out


def report(saved: Mapping, labels: Mapping[str, st.Tags]) -> dict:
    names = list(saved["held"])
    hashed, spec = st.pictures_hash(names), yaml.safe_load(SPEC.read_text())["experiment"]
    out = st.evaluate({n: labels[n] for n in names}, saved["held"], dict.fromkeys(names, saved["blind"]))
    failed = st.failures(out, saved["memory_gb"])
    if hashed != spec["split_hash"]:
        failed.append(f"pictures {hashed}, the rule is for {spec['split_hash']}")
    if saved["model"] == STAND_IN:
        failed.append("the stand-in is not a model")
    return out | {
        "model": saved["model"], "revision": saved["revision"], "prompt_hash": saved["prompt_hash"], "pictures_hash": hashed, "memory_gb": saved["memory_gb"], "blind_answer": saved["blind"],
        "valid_json_free": sum(st.parse(a) is not None for a in saved["free"].values()) / len(names),
        "usable_tags": st.usable_tags(out), "passed": not failed, "failed": failed,
    }  # fmt: skip


def prompt_hash() -> str:
    return hashlib.sha256(json.dumps([st.PROMPT, st.SCHEMA, MAX_TOKENS]).encode()).hexdigest()[:16]


def log(result: Mapping, folder: Path) -> str:
    import mlflow

    from src.platform.tracking.mlflow_helpers import (
        hash_config_file,
        log_required_params,
        resolve_tracking_uri,
        start_apcl_run,
    )

    spec = yaml.safe_load(SPEC.read_text())["experiment"]
    mlflow.set_tracking_uri(resolve_tracking_uri())
    with start_apcl_run(spec["mlflow_experiment"], result["model"], track="A", dataset="bdd100k", split="val", source="real",
                        tags={"step": "evaluate"}) as run:  # fmt: skip
        log_required_params(split_hash=result["pictures_hash"], seed=0, dataset_id="bdd100k", profile="full", model_config_hash=hash_config_file(SPEC))
        mlflow.log_params({"model": spec["models"][result["model"]]["id"], "revision": result["revision"], "prompt_hash": result["prompt_hash"],
                           "protocol": f"{result['pictures']} pictures, greedy, blind = black picture, not below chance"})  # fmt: skip
        mlflow.log_metrics({k: float(result[k]) for k in ("balanced_accuracy", "gain_points", "valid_json", "valid_json_free", "memory_gb", "passed")}
                           | {f"{f}_{k}": r[k] for f, r in result["attributes"].items() for k in ("balanced_accuracy", "blind", "gain_points", "unknown")})  # fmt: skip
        for name in (SAVED, "report.json"):
            mlflow.log_artifact(str(folder / name))
        mlflow.log_artifact(str(SPEC))
    return run.info.run_id


def main(argv: list[str] | None = None) -> int:
    models = yaml.safe_load(SPEC.read_text())["experiment"]["models"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=[STAND_IN, *models])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pictures", type=int, default=PICTURES)
    ap.add_argument("--score", action="store_true", help="only score the answers saved in --out")
    ap.add_argument("--log", action="store_true", help="log the result to MLflow")
    ap.add_argument("--bdd100k-root", default=None, help="default: $APCL_DATA_ROOT/bdd100k")
    args = ap.parse_args(argv)
    if args.score == bool(args.model):
        ap.error("give either --model or --score")
    archives = resolve_dataset_root("bdd100k", args.bdd100k_root) / "archives"
    labels = read_attributes(archives / "bdd100k_labels.zip", "val")
    saved_as = args.out / SAVED
    if args.model:
        if saved_as.exists():
            ap.error(f"{saved_as} exists: take another folder")
        args.out.mkdir(parents=True, exist_ok=True)
        real = args.model != STAND_IN
        about = {"model": args.model, "revision": models[args.model]["revision"] if real else None, "prompt_hash": prompt_hash()}

        def save(answers: dict, memory: float = float("nan")) -> None:  # unfinished answers have no memory and never pass
            saved_as.write_text(json.dumps(about | answers | {"memory_gb": memory}))

        with Peak(gpu_memory_gb if real else lambda: 0.0) as peak:
            answers = ask(vllm_model(models[args.model]) if real else stand_in, st.choose(labels, args.pictures),
                          archives / "bdd100k_images_100k.zip", save)  # fmt: skip
        save(answers, float("nan") if peak.failed else peak.value)
    saved = json.loads(saved_as.read_text())
    result = report(saved, labels)
    (args.out / "report.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    if args.log:
        if saved["model"] == STAND_IN:
            ap.error("the stand-in is not logged: it is not a model")
        spec = models[saved["model"]]
        if (saved["revision"], saved["prompt_hash"]) != (spec["revision"], prompt_hash()):
            ap.error("the spec or the prompt changed after the answers were written")
        print("run", log(result, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
