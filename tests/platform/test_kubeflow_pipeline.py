"""The retraining pipeline, compiled by the real KFP SDK in its own environment (it does not fit into this one)."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import scripts.retraining_step as rs

REPO = Path(__file__).resolve().parents[2]
OVERLAY = REPO / "configs/kubernetes/overlays/laptop-s3-pipeline"
SDK = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", "kfp==2.18.3",
       "--with", "kfp-kubernetes==2.18.3"]
COMPILE = """
import sys
from kfp import compiler
from src.platform.training.kubeflow_pipeline import build
compiler.Compiler().compile(build("apcl/train:abc", [42, 43]), sys.argv[1])
"""


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    if not shutil.which("uv"):
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("kfp") / "pipeline.yaml"
    script = out.with_name("compile.py")
    script.write_text(f"import sys; sys.path.insert(0, {str(REPO)!r})\n{COMPILE}")
    offline = subprocess.run([*SDK, "--offline", "python", str(script), str(out)], capture_output=True, text=True)
    if offline.returncode:  # the SDK is not in the cache of uv yet
        subprocess.run([*SDK, "python", str(script), str(out)], check=True, timeout=300)
    spec, platform = yaml.safe_load_all(out.read_text())
    return spec, platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]


def _containers(spec):
    return {name: e["container"] for name, e in spec["deploymentSpec"]["executors"].items()}


def test_steps_run_one_after_the_other(compiled):
    tasks = compiled[0]["root"]["dag"]["tasks"]
    assert {n: sorted(t.get("dependentTasks", [])) for n, t in tasks.items()} == {
        "select": [], "train": ["select"], "train-2": ["select", "train"], "gate": ["train", "train-2"],
    }
    seeds = [tasks[t]["inputs"]["parameters"]["seed"]["runtimeValue"]["constant"] for t in ("train", "train-2")]
    assert seeds == [42, 43]


def test_the_trainings_get_the_checked_manifest(compiled):
    for name in ("train", "train-2"):
        given = compiled[0]["root"]["dag"]["tasks"][name]["inputs"]["parameters"]
        for param, output in (("flywheel_run", "run_id"), ("flywheel_sha256", "sha256")):
            assert given[param]["taskOutputParameter"] == {"outputParameterKey": output, "producerTask": "select"}


def test_the_gate_gets_both_candidates_separated_by_a_comma(compiled):
    given = compiled[0]["root"]["dag"]["tasks"]["gate"]["inputs"]["parameters"]
    text = given["candidate_runs"]["runtimeValue"]["constant"]
    sources = []
    for part in text.split(","):
        key = part.removeprefix("{{$.inputs.parameters['").removesuffix("']}}")
        sources.append(given[key]["taskOutputParameter"])
    assert sources == [{"outputParameterKey": "run_id", "producerTask": t} for t in ("train", "train-2")]


def test_no_step_is_taken_from_the_cache(compiled):
    assert all(not t["cachingOptions"].get("enableCache") for t in compiled[0]["root"]["dag"]["tasks"].values())


def test_the_step_script_accepts_the_arguments(compiled):
    for name, c in _containers(compiled[0]).items():
        assert c["image"] == "apcl/train:abc" and c["command"] == ["python", "scripts/retraining_step.py"]
        # Placeholders become numbers or, for the choice, a valid word.
        args = ["true" if "allow_dataset_gt" in a else "7" if a.startswith("{{") else a for a in c["args"]]
        assert rs.parse_args(args).step == name.removeprefix("exec-").removesuffix("-2")


def test_every_step_is_limited_and_not_root(compiled):
    spec, platform = compiled
    for name, c in _containers(spec).items():
        r = c["resources"]
        assert r["resourceMemoryLimit"] == r["resourceMemoryRequest"] and r["memoryLimit"] <= 2.2, name
        assert platform[name]["securityContext"] == {"runAsUser": "10001", "runAsGroup": "10001", "runAsNonRoot": True}
        assert platform[name]["imagePullPolicy"] == "Never"


def test_only_the_selection_gets_the_object_store_key(compiled):
    secrets = {n: {s["secretName"] for s in p["secretAsEnv"]} for n, p in compiled[1].items()}
    assert secrets.pop("exec-select") == {"mlflow-trainer", "s3-trainer"}
    assert set(map(frozenset, secrets.values())) == {frozenset({"mlflow-trainer"})}


def _objects(name):
    return {d["kind"]: d for d in yaml.safe_load_all((OVERLAY / name).read_text())}


def test_volume_and_claim_of_the_pipeline_belong_together(compiled):
    objects = _objects("training-data.yaml")
    volume, claim = objects["PersistentVolume"], objects["PersistentVolumeClaim"]
    assert volume["spec"]["claimRef"] == {k: claim["metadata"][k] for k in ("namespace", "name")}
    assert claim["spec"]["volumeName"] == volume["metadata"]["name"]
    training = yaml.safe_load_all((OVERLAY.parent / "laptop-s3/training-data.yaml").read_text())
    assert volume["spec"]["hostPath"] == next(training)["spec"]["hostPath"]
    mounted = {m["constant"] for p in compiled[1].values() for m in p.get("pvcMount", [])}
    assert mounted == {claim["metadata"]["name"]}


def test_pipeline_may_only_start_and_read_trainjobs():
    objects = _objects("trainjob-access.yaml")
    assert objects["Role"]["rules"] == [
        {"apiGroups": ["trainer.kubeflow.org"], "resources": ["trainjobs"], "verbs": ["create", "get"]}
    ]
    assert objects["RoleBinding"]["subjects"] == [
        {"kind": "ServiceAccount", "name": "pipeline-runner", "namespace": "kubeflow"}
    ]
