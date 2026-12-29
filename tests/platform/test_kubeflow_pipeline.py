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
for teacher, path in ((None, sys.argv[1]), ("t1", sys.argv[1] + ".teacher")):
    compiler.Compiler().compile(build("apcl/train:abc", [42, 43], teacher), path + ".yaml")
"""


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    """-> (pipeline with the labels of the dataset, pipeline with a teacher)"""
    if not shutil.which("uv"):
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("kfp") / "pipeline"
    script = out.with_name("compile.py")
    script.write_text(f"import sys; sys.path.insert(0, {str(REPO)!r})\n{COMPILE}")
    offline = subprocess.run([*SDK, "--offline", "python", str(script), str(out)], capture_output=True, text=True)
    if offline.returncode:  # the SDK is not in the cache of uv yet
        subprocess.run([*SDK, "python", str(script), str(out)], check=True, timeout=300)

    def load(path):
        spec, platform = yaml.safe_load_all(Path(path).read_text())
        return spec, platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]

    return load(f"{out}.yaml"), load(f"{out}.teacher.yaml")


@pytest.fixture(params=[0, 1], ids=["dataset", "teacher"])
def compiled(both, request):
    return both[request.param]


def _words(container):
    """The arguments of a step; what KFP fills in later becomes a number."""
    return ["7" if a.startswith("{{") else a for a in container["args"]]


def _containers(spec):
    return {name: e["container"] for name, e in spec["deploymentSpec"]["executors"].items()}


def _tasks(spec, group="comp-condition-2"):
    """The steps behind a selection with new pictures; ``comp-exit-handler-1``: what the message at the end waits for."""
    return spec["components"][group]["dag"]["tasks"]


def test_a_message_follows_in_every_case_and_trainings_only_with_new_pictures(compiled):
    spec, platform = compiled
    top, inner = spec["root"]["dag"]["tasks"], _tasks(spec, "comp-exit-handler-1")
    assert set(top) == {"exit-handler-1", "notify"} and set(inner) == {"select", "condition-2"}
    assert top["notify"]["dependentTasks"] == ["exit-handler-1"]
    assert top["notify"]["triggerPolicy"]["strategy"] == "ALL_UPSTREAM_TASKS_COMPLETED"  # also after a failure
    assert inner["condition-2"]["dependentTasks"] == ["select"]
    condition = inner["condition-2"]["triggerPolicy"]["condition"]
    assert "select-run_id" in condition and f"!= '{rs.NOTHING}'" in condition
    args = rs.parse_args(_words(_containers(spec)["exec-notify"]))
    assert (args.experiment, args.kfp_url) == ("apcl/track-c/kitti-retraining", "http://ml-pipeline.kubeflow.svc.cluster.local:8888")


def test_steps_run_one_after_the_other(compiled):
    tasks = _tasks(compiled[0])
    source = ["label"] if "label" in tasks else []  # the group itself waits for the selection
    expected = {"train": source, "train-2": sorted([*source, "train"]), "gate": ["train", "train-2"]}
    if source:
        expected["label"] = []
    assert {n: sorted(t.get("dependentTasks", [])) for n, t in tasks.items()} == expected
    seeds = [tasks[t]["inputs"]["parameters"]["seed"]["runtimeValue"]["constant"] for t in ("train", "train-2")]
    assert seeds == [42, 43]


@pytest.mark.parametrize("which, chain", [
    (0, [("train", "flywheel", "select"), ("train-2", "flywheel", "select")]),
    (1, [("label", "queue", "select"), ("train", "flywheel", "label"), ("train-2", "flywheel", "label")]),
])
def test_the_trainings_get_the_labelled_manifest(both, which, chain):
    spec = both[which][0]
    for task, prefix, producer in chain:
        given = _tasks(spec)[task]["inputs"]["parameters"]
        for param, output in ((f"{prefix}_run", "run_id"), (f"{prefix}_sha256", "sha256")):
            if producer == "select":  # it comes from outside the group
                name = given[param]["componentInputParameter"]
                source = _tasks(spec, "comp-exit-handler-1")["condition-2"]["inputs"]["parameters"][name]
            else:
                source = given[param]
            assert source["taskOutputParameter"] == {"outputParameterKey": output, "producerTask": producer}
    select = rs.parse_args(_words(_containers(spec)["exec-select"]))
    assert select.label_source == ("auto" if which else "dataset_gt")
    if which:
        given = _tasks(spec)["label"]["inputs"]["parameters"]
        assert given["teacher"]["runtimeValue"]["constant"] == "t1"


def test_the_gate_gets_both_candidates_separated_by_a_comma(compiled):
    given = _tasks(compiled[0])["gate"]["inputs"]["parameters"]
    text = given["candidate_runs"]["runtimeValue"]["constant"]
    sources = []
    for part in text.split(","):
        key = part.removeprefix("{{$.inputs.parameters['").removesuffix("']}}")
        sources.append(given[key]["taskOutputParameter"])
    assert sources == [{"outputParameterKey": "run_id", "producerTask": t} for t in ("train", "train-2")]


def test_no_step_is_taken_from_the_cache(compiled):
    spec = compiled[0]
    steps = {**spec["root"]["dag"]["tasks"], **_tasks(spec, "comp-exit-handler-1"), **_tasks(spec)}
    assert all(not t.get("cachingOptions", {}).get("enableCache") for t in steps.values())


def test_the_step_script_accepts_the_arguments(compiled):
    for name, c in _containers(compiled[0]).items():
        assert c["image"] == "apcl/train:abc" and c["command"] == ["python", "scripts/retraining_step.py"]
        assert rs.parse_args(_words(c)).step == name.removeprefix("exec-").removesuffix("-2")


def test_every_step_knows_the_run_it_belongs_to(compiled):
    """KFP fills in the id of the run where it is the value of a parameter. In the arguments of a container it stays as it is."""
    spec = compiled[0]
    steps = {**spec["root"]["dag"]["tasks"], **_tasks(spec, "comp-exit-handler-1"), **_tasks(spec)}
    for name, c in _containers(spec).items():
        assert not any("{{$.pipeline" in a for a in c["args"]), name
        given = steps[name.removeprefix("exec-")]["inputs"]["parameters"]["run_uid"]
        assert given["runtimeValue"]["constant"] == "{{$.pipeline_job_uuid}}", name


def test_every_step_is_limited_and_not_root(compiled):
    spec, platform = compiled
    for name, c in _containers(spec).items():
        r = c["resources"]
        assert r["resourceMemoryLimit"] == r["resourceMemoryRequest"] and r["memoryLimit"] <= 3.3, name
        assert platform[name]["securityContext"] == {"runAsUser": "10001", "runAsGroup": "10001", "runAsNonRoot": True}
        assert platform[name]["imagePullPolicy"] == "Never"


def test_only_the_step_that_needs_a_secret_gets_it(compiled):
    secrets = {n: {s["secretName"] for s in p["secretAsEnv"]} for n, p in compiled[1].items()}
    assert secrets.pop("exec-select") == {"mlflow-trainer", "s3-trainer"}
    assert secrets.pop("exec-notify") == {"mlflow-trainer", "slack-webhook"}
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


def test_pipeline_may_only_start_read_and_end_trainjobs():
    objects = _objects("trainjob-access.yaml")
    assert objects["Role"]["rules"] == [
        {"apiGroups": ["trainer.kubeflow.org"], "resources": ["trainjobs"], "verbs": ["create", "get", "delete"]}
    ]
    assert objects["RoleBinding"]["subjects"] == [
        {"kind": "ServiceAccount", "name": "pipeline-runner", "namespace": "kubeflow"}
    ]
