#!/usr/bin/env python
"""Ask a vision language model about weather, time of day and place in the stored pictures of a finished drive, and give the GPU back.

    set -a; . ./.env; set +a
    export HF_HOME=<folder with the weights> APCL_VLM_PYTHON=<python of the environment with vLLM>
    python scripts/tag_drive.py --dt 2026-12-30                       # all drives of the day (UTC)
    python scripts/tag_drive.py --dt today --sequence 0018 --every 5
    python scripts/select_hard_cases.py --dt 2026-12-30 --scene-tags ...   # rare scenes for the label queue

Run it by hand after a drive, never during one: it takes the GPU for some minutes and refuses to start while another program uses
it. The model runs in a process of its own that ends with the job, so nothing stays on the GPU, also after an error or Ctrl-C.
Which pictures: one of every --every of a drive that are in the store and have no tags yet of this model.

The tags go to Silver (``scene-tags/dt=<day>/tags.parquet``). They are hints, never labels. ``unknown`` is stored as the answer that it is; an
answer that is not one of the known ones is thrown away and counted. The bridge to Slack shows the tags (src/platform/observability/scene_context.py).

The weights are not downloaded here: scripts/eval_scene_tags.py does that, and it is the test that a model has to pass first.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from scripts import eval_scene_tags as ev  # noqa: E402
from src.platform.labeling import scene_tags as st  # noqa: E402

# The environment with vLLM runs this file too (--worker) and has neither pandas nor boto3: they are imported where they are needed.

MODEL = "qwen3-vl-2b-fp8"  # as good as the 16-bit one in the test, with weights of 2.8 instead of 4.1 GiB
GPU_SHARE = 0.55  # of 8 GB
BUSY_GB = 0.5  # the desktop takes less
GIVEN_BACK_S = 30.0
ANSWERS = "answers.json"
STOPPED_BY = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # SIGHUP: the terminal was closed
PASSED_ON = ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "HF_HOME")  # no secrets: the model needs none


def worker(folder: Path, model: str, gpu_share: float, parent: int) -> None:
    """In the environment of the model: the pictures of ``folder`` -> ANSWERS in it, name of the file -> what the model wrote."""
    from PIL import Image

    settings = yaml.safe_load(ev.SPEC.read_text())["experiment"]["models"]
    answer = ev.stand_in if model == ev.STAND_IN else ev.vllm_model(settings[model], gpu_share)
    out = {}
    for path in sorted(folder.glob("*.img")):
        if os.getppid() != parent:
            sys.exit("the job is gone")  # killed: nobody waits for the answers, and the GPU must not stay taken
        with Image.open(path) as picture:
            out[path.name] = answer(picture.convert("RGB"), True)
    (folder / ANSWERS).write_text(json.dumps(out))


def environment(hf_home: str) -> dict[str, str]:
    """Everything that vLLM writes goes next to the weights, and nothing is downloaded or reported."""
    return {k: os.environ[k] for k in PASSED_ON if k in os.environ} | {
        "HF_HOME": hf_home, "HF_HUB_OFFLINE": "1", "VLLM_CACHE_ROOT": f"{hf_home}/vllm", "XDG_CACHE_HOME": f"{hf_home}/cache",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    }  # fmt: skip


def run_worker(python: str, folder: Path, model: str, gpu_share: float, timeout_s: float, env: Mapping[str, str]) -> dict[str, str]:
    """The worker and all its children are gone when this returns or raises."""
    cmd = [python, str(Path(__file__).resolve()), "--worker", str(folder), "--model", model, "--gpu-share", str(gpu_share), "--parent", str(os.getpid())]
    with (folder / "worker.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=dict(env) | {"TMPDIR": str(folder)}, cwd=REPO_ROOT, stdout=log, stderr=log, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"the model was not ready after {timeout_s:.0f} s") from None
        finally:
            _end(proc)
    if code:
        last = (folder / "worker.log").read_text(errors="replace").strip().splitlines()[-5:]
        raise RuntimeError(f"the model ended with code {code}:\n" + "\n".join(last))
    return json.loads((folder / ANSWERS).read_text())


def _end(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """vLLM starts processes of its own; they are in the group of the worker. A second Ctrl-C must not stop this halfway."""
    handlers = {s: signal.signal(s, signal.SIG_IGN) for s in STOPPED_BY}
    try:
        _end_group(proc, grace_s)
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


def _end_group(proc: subprocess.Popen, grace_s: float) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        end = time.monotonic() + grace_s
        while time.monotonic() < end:
            proc.poll()  # otherwise the worker itself stays in the group as a zombie
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
    proc.wait()


def wait_for_gpu(read: Callable[[], float], before: float, wait_s: float = GIVEN_BACK_S) -> float:
    """What is in use once the memory is back. ``RuntimeError`` if it does not come back."""
    end = time.monotonic() + wait_s
    while (used := read()) > before + 0.1:
        if time.monotonic() > end:
            raise RuntimeError(f"{used:.2f} GB of the GPU are in use, {before:.2f} before the job. Its own processes are gone: look at nvidia-smi")
        time.sleep(0.5)
    return used


def tags_of(asked: Any, answers: Mapping[str, str], about: Mapping[str, str | None]) -> tuple[Any, int]:
    """-> (rows of drive_tags.COLUMNS, answers that were no tags). ``asked``: the rows, with the name of their file in ``file``."""
    import pandas as pd

    from src.platform.labeling.drive_tags import COLUMNS

    rows, invalid = [], 0
    for r in asked.to_dict("records"):
        tags = st.parse(answers[r["file"]])
        if tags is None:
            invalid += 1
        else:
            rows.append(r | tags | about)
    return pd.DataFrame(rows, columns=list(COLUMNS)), invalid


def fetch(asked: Any, raw: Any, folder: Path) -> Any:
    """The pictures into ``folder``. -> the rows that have one, with ``file``"""
    from src.platform.observability.alert_images import MAX_IMAGE_BYTES, RAW_BUCKET, decode, key_of

    names: list[str | None] = []
    for i, uri in enumerate(asked["object_uri"]):
        try:
            data = raw.get_object(Bucket=RAW_BUCKET, Key=key_of(uri))["Body"].read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError("the picture is too large")
            decode(data)  # a broken picture must not end the job
        except Exception as e:  # noqa: BLE001 - one picture less
            print(f"{uri!r} is left out: {type(e).__name__}", file=sys.stderr)
            names.append(None)
            continue
        names.append(f"{i:06d}.img")
        (folder / f"{i:06d}.img").write_bytes(data)
    return asked.assign(file=names).dropna(subset="file")


def tag(args: argparse.Namespace, store: Any, raw: Any, gpu: Callable[[], float]) -> dict[str, Any]:
    from src.platform.labeling import drive_tags
    from src.platform.monitoring.log_monitor_service import PREFIX, read_logs

    logs = read_logs(store, f"{PREFIX}/dt={args.dt}")
    if args.sequence:
        logs = logs[logs["sequence_id"].isin(args.sequence)]
    asked = drive_tags.to_ask(logs, args.every)
    real = args.model != ev.STAND_IN
    revision = yaml.safe_load(ev.SPEC.read_text())["experiment"]["models"][args.model]["revision"] if real else None
    about = {"model": args.model, "revision": revision, "prompt_hash": ev.prompt_hash()}
    known = drive_tags.load(store, args.dt)
    if known is not None:
        same = (known["model"] == args.model) & (known["prompt_hash"] == about["prompt_hash"]) & (not real or known["revision"] == revision)
        asked = asked[~asked["object_uri"].isin(known.loc[same, "object_uri"])]
    result: dict[str, Any] = {"day": args.dt, "model": args.model, "pictures": len(asked)}
    if asked.empty:
        return result | {"note": "no stored picture without tags"}
    before = gpu() if real else 0.0
    if before > BUSY_GB:
        raise RuntimeError(f"{before:.2f} GB of the GPU are in use: the model needs it alone")
    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        asked = fetch(asked, raw, Path(tmp))
        if asked.empty:
            raise RuntimeError("none of the pictures could be read")
        started = time.monotonic()
        with ev.Peak(gpu if real else lambda: 0.0) as peak:
            answers = run_worker(args.python, Path(tmp), args.model, args.gpu_share, args.timeout * 60, environment(args.hf_home or tmp))
    tags, invalid = tags_of(asked, answers, about)
    result |= {"tagged": len(tags), "left_out": result["pictures"] - len(asked), "no_tags": invalid, "seconds": round(time.monotonic() - started),
               "gpu_gb": {"before": round(before, 2), "highest": round(peak.value, 2)}}  # fmt: skip
    if tags.empty:
        raise RuntimeError(f"none of the {len(asked)} answers were tags")
    result |= {"key": drive_tags.save(store, args.dt, tags), "tags": drive_tags.summary(tags)}
    if real:  # after the tags are safe: another program may have taken some memory meanwhile
        try:
            result["gpu_gb"]["after"] = round(wait_for_gpu(gpu, before), 2)
        except RuntimeError as e:
            raise RuntimeError(f"the tags are stored ({result['key']}), but {e}") from None
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    models = yaml.safe_load(ev.SPEC.read_text())["experiment"]["models"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dt", help="day of the logs (UTC): YYYY-MM-DD, today or yesterday")
    ap.add_argument("--sequence", action="append", help="only this drive; can be given several times")
    ap.add_argument("--every", type=int, default=10, help="ask about one of so many stored pictures of a drive")
    ap.add_argument("--model", choices=[ev.STAND_IN, *models], default=MODEL, help="the stand-in is not a model: it checks the chain without a GPU")
    ap.add_argument("--gpu-share", type=float, default=GPU_SHARE, help="of the memory of the GPU")
    ap.add_argument("--timeout", type=float, default=30, metavar="MINUTES")
    ap.add_argument("--store", default="s3", help="s3 (Silver) or local:<folder>")
    ap.add_argument("--tmp", type=Path, help="folder for the pictures while the job runs")
    ap.add_argument("--python", default=os.getenv("APCL_VLM_PYTHON"), help="of the environment with vLLM (default: $APCL_VLM_PYTHON)")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--parent", type=int, default=os.getppid(), help=argparse.SUPPRESS)  # given: the job may be killed while the model loads
    args = ap.parse_args(argv)
    args.hf_home = os.getenv("HF_HOME")
    if not 0 < args.gpu_share <= 0.9 or args.every < 1 or args.timeout <= 0:
        ap.error("--gpu-share must be between 0 and 0.9, --every at least 1 and --timeout more than 0")
    if args.worker:
        return args
    if not args.dt:
        ap.error("--dt is missing")
    if args.store != "s3" and not re.fullmatch("local:.+", args.store):
        ap.error("--store must be s3 or local:<folder>")
    if args.model == ev.STAND_IN:
        if args.store == "s3":  # they would replace the real tags of these pictures
            ap.error("the answers of the stand-in do not belong into Silver: give --store local:<folder>")
        args.python = sys.executable
    elif not (args.python and args.hf_home):
        ap.error("set APCL_VLM_PYTHON and HF_HOME")
    from scripts.select_hard_cases import day_of

    try:
        args.dt = day_of(args.dt)
    except ValueError:
        ap.error("--dt must be YYYY-MM-DD, today or yesterday")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        worker(args.worker, args.model, args.gpu_share, args.parent)
        return 0
    from src.platform.monitoring.log_monitor_service import LocalObjectStore, S3ObjectStore
    from src.platform.storage.minio_client import get_client

    for sig in STOPPED_BY[1:]:
        if signal.getsignal(sig) != signal.SIG_IGN:  # nohup
            signal.signal(sig, lambda number, _: sys.exit(128 + number))  # so that the model ends as well
    try:
        store = LocalObjectStore(args.store.removeprefix("local:")) if args.store.startswith("local:") else S3ObjectStore()
        print(json.dumps(tag(args, store, get_client("reader"), ev.gpu_memory_gb)))
    except Exception as e:  # noqa: BLE001 - one line is enough for the person who runs it
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
