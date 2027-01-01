"""TrainJob builder, its runner's verdict helpers, and the pod template and image they rely on."""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import ddp_smoke, run_trainjob, train_detection
from src.platform.training import trainjob

REPO = Path(__file__).resolve().parents[2]
S3 = REPO / "configs/kubernetes/overlays/laptop-s3"


def _doc(file: str, kind: str) -> dict:
    (doc,) = [d for d in yaml.safe_load_all((S3 / file).read_text()) if d["kind"] == kind]
    return doc


def _pod() -> dict:
    (job,) = _doc("runtime-yolo.yaml", "TrainingRuntime")["spec"]["template"]["spec"]["replicatedJobs"]
    assert job["template"]["spec"]["backoffLimit"] == 0
    return job["template"]["spec"]["template"]["spec"]


def test_trainjob_waits_in_the_gpu_queue_and_cannot_hang():
    job = trainjob.build_trainjob("yolo11n-1", "apcl/train:abc", ["--epochs", "3"])
    assert job["metadata"]["labels"] == {"kueue.x-k8s.io/queue-name": "apcl-training-queue"}
    assert job["spec"]["activeDeadlineSeconds"] > 0
    assert job["spec"]["trainer"] == {"image": "apcl/train:abc", "args": ["--epochs", "3"]}
    runtime = _doc("runtime-yolo.yaml", "TrainingRuntime")["metadata"]
    assert job["spec"]["runtimeRef"]["name"] == runtime["name"]
    assert job["metadata"]["namespace"] == runtime["namespace"]


@pytest.mark.parametrize("name", ["", "Upper", "a_b", "-a", "a-", "x" * 41, "a\nb"])
def test_bad_name_is_refused(name):
    with pytest.raises(ValueError, match="name"):
        trainjob.build_trainjob(name, "apcl/train:abc", [])


@pytest.mark.parametrize("image", ["apcl/train", "localhost:5001/apcl/train"])
def test_image_without_a_tag_is_refused(image):
    with pytest.raises(ValueError, match="tag"):
        trainjob.build_trainjob("a", image, [])


def test_arguments_are_accepted_by_the_training_script_and_fit_the_laptop():
    args = trainjob.detection_args("yolo11n", 3, 42, "apcl/track-a/kitti-trainjob", {"runtime": "trainjob"})
    ns = train_detection.parse_args(args)
    assert train_detection.train_overrides(ns) == {"epochs": 3, "workers": 2, "cache": False}
    assert train_detection.parse_tags(ns.tag) == {"runtime": "trainjob"}
    assert (ns.models, ns.seed, ns.experiment) == (["yolo11n"], 42, "apcl/track-a/kitti-trainjob")


def test_pod_paths_match_the_arguments():
    ns = train_detection.parse_args(trainjob.detection_args("yolo11n", 1, 1, "apcl/x"))
    (container,) = _pod()["containers"]
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    env = {e["name"]: e for e in container["env"]}
    assert mounts[env["APCL_DATA_ROOT"]["value"]]["readOnly"] is True
    assert ns.weights_dir.startswith(env["APCL_DATA_ROOT"]["value"] + "/")
    assert ns.yolo_out.startswith("/work/") and "/work" in mounts
    assert env["APCL_DATA_ROOT"]["value"] == run_trainjob.MOUNT_POINT


def test_dataset_volume_is_read_only_and_never_deleted():
    pv = _doc("training-data.yaml", "PersistentVolume")["spec"]
    pvc = _doc("training-data.yaml", "PersistentVolumeClaim")
    assert pv["accessModes"] == pvc["spec"]["accessModes"] == ["ReadOnlyMany"]
    assert pv["persistentVolumeReclaimPolicy"] == "Retain"
    assert pv["hostPath"]["path"] == run_trainjob.MOUNT_POINT
    assert pv["claimRef"] == {k: pvc["metadata"][k] for k in ("namespace", "name")}
    (volume,) = [v for v in _pod()["volumes"] if v["name"] == "data"]
    assert volume["persistentVolumeClaim"] == {"claimName": pvc["metadata"]["name"], "readOnly": True}


def test_pod_is_admissible_and_meets_the_restricted_profile():
    pod = _pod()
    (container,) = pod["containers"]
    resources = container["resources"]
    assert resources["requests"] == resources["limits"]
    hard = _doc("quota.yaml", "ResourceQuota")["spec"]["hard"]
    assert float(resources["limits"]["cpu"]) <= float(hard["limits.cpu"])
    assert int(resources["limits"]["memory"][:-2]) <= int(hard["limits.memory"][:-2])
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod["automountServiceAccountToken"] is False
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert not any("hostPath" in v for v in pod["volumes"])


def test_mlflow_password_comes_from_the_secret_the_runner_creates():
    (container,) = _pod()["containers"]
    env = {e["name"]: e for e in container["env"]}
    ref = env["MLFLOW_TRACKING_PASSWORD"]["valueFrom"]["secretKeyRef"]
    assert ref == {"name": run_trainjob.SECRET, "key": "password"}
    assert "value" not in env["MLFLOW_TRACKING_PASSWORD"]


def test_outcome_reads_only_true_conditions():
    def job(*conditions):
        return {"status": {"conditions": [{"type": t, "status": s} for t, s in conditions]}}

    assert trainjob.outcome({}) is None
    assert trainjob.outcome(job(("Suspended", "True"), ("Complete", "False"))) is None
    assert trainjob.outcome(job(("Complete", "True"))) == "Complete"
    assert trainjob.outcome(job(("Failed", "True"))) == "Failed"


def test_gpu_pods_ignores_finished_and_waiting_pods():
    def pod(name, phase, node="minikube", limits=None):
        return {
            "metadata": {"namespace": "n", "name": name},
            "spec": {"nodeName": node, "containers": [{"resources": {"limits": limits or {}}}]},
            "status": {"phase": phase},
        }

    gpu = {"nvidia.com/gpu": "1"}
    pods = [
        pod("run", "Running", limits=gpu),
        pod("done", "Succeeded", limits=gpu),
        pod("waiting", "Pending", node=None, limits=gpu),
        pod("cpu", "Running"),
    ]
    assert run_trainjob.gpu_pods({"items": pods}) == ["n/run"]


def test_summary_takes_the_worst_sample():
    samples = [
        {"t": 0.0, "available_mib": 5000, "vram_mib": 10, "pod_mib": None},
        {"t": 60.4, "available_mib": 3000, "vram_mib": 4000, "pod_mib": 2500},
        {"t": 90.0, "available_mib": 4000, "vram_mib": 100, "pod_mib": 900},
    ]
    assert run_trainjob.summarise(samples) == {
        "duration_s": 90, "min_available_mib": 3000, "peak_vram_mib": 4000, "peak_pod_mib": 2500,
    }


def test_image_build_context_is_an_allow_list():
    lines = [ln for ln in (REPO / "configs/docker/train.Dockerfile.dockerignore").read_text().splitlines()
             if ln and not ln.startswith("#")]
    assert lines[0] == "*" and all(ln.startswith("!") for ln in lines[1:])
    for private in (".env", "mlruns/mlflow.db", "runs/x/pod.log", "credentials.json"):
        assert not any(fnmatch.fnmatch(private, ln[1:]) for ln in lines[1:])


def test_image_tag_covers_every_file_that_is_copied():
    """A file missing in the build script would change the image without changing its "-dirty" mark."""
    allowed = [ln[1:] for ln in (REPO / "configs/docker/train.Dockerfile.dockerignore").read_text().splitlines()
               if ln.startswith("!")]
    script = (REPO / "scripts/build_train_image.sh").read_text()
    inputs = script.split("inputs=(", 1)[1].split(")", 1)[0].split()
    for pattern in allowed:
        path = pattern.split("/**", 1)[0].split("/*", 1)[0]
        assert (REPO / path).exists() and any(path == i or path.startswith(f"{i}/") for i in inputs), pattern


def test_image_uses_the_project_lock():
    def versions(name: str) -> dict[str, str]:
        text = (REPO / "requirements" / name).read_text()
        return dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", text, re.M))

    project = versions("dev-cu121.txt")
    patched = versions("security.txt")
    for layer, expected in {"train-cu121.txt": project, "pipeline.txt": project | patched}.items():
        image = versions(layer)
        assert image and {k: expected.get(k) for k in image} == image, layer
    assert not patched.keys() & versions("train-cu121.txt").keys()  # the second layer must not replace packages of the first


def test_training_script_starts_without_packages_the_image_lacks():
    block = "import sys; sys.modules.update(dict.fromkeys(['jsonschema', 'confluent_kafka', 'boto3', 'pandas']));"
    code = block + "import scripts.train_detection"  # None in sys.modules makes the import fail
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True, timeout=60)


def test_select_and_gate_steps_do_not_load_pytorch():
    """They run in small pods; PyTorch alone takes about 330 MiB."""
    code = "import sys, scripts.gate_candidate, scripts.select_hard_cases; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True, timeout=60)


def test_label_step_finds_its_packages_in_the_image():
    block = "import sys; sys.modules.update(dict.fromkeys(['confluent_kafka', 'onnxruntime', 'label_studio_sdk']));"
    subprocess.run([sys.executable, "-c", block + "import scripts.auto_label"], cwd=REPO, check=True, timeout=60)
    allowed = (REPO / "configs/docker/train.Dockerfile.dockerignore").read_text().splitlines()
    for name in ("auto_label", "label_queue", "train_teacher", "train_detection", "select_hard_cases"):
        assert f"!scripts/{name}.py" in allowed


def test_latency_measurement_finds_its_packages_in_the_image():
    code = "import sys; sys.modules.update(dict.fromkeys(['onnxruntime', 'confluent_kafka']));"
    code += "import src.perception.detection.inference_publisher"
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True, timeout=60)
    assert "jsonschema" in (REPO / "requirements" / "pipeline.in").read_text().splitlines()


def test_ddp_workers_may_only_talk_to_each_other():
    runtime = _doc("runtime-ddp.yaml", "TrainingRuntime")
    policy = _doc("runtime-ddp.yaml", "AuthorizationPolicy")["spec"]
    account = _doc("runtime-ddp.yaml", "ServiceAccount")["metadata"]
    (job,) = runtime["spec"]["template"]["spec"]["replicatedJobs"]
    template = job["template"]["spec"]["template"]
    assert policy["selector"]["matchLabels"].items() <= template["metadata"]["labels"].items()
    assert template["spec"]["serviceAccountName"] == account["name"] != _pod()["serviceAccountName"]
    ((rule,),) = [policy["rules"]]
    assert rule["from"][0]["source"]["principals"] == [
        f"cluster.local/ns/{account['namespace']}/sa/{account['name']}"
    ]


def test_ddp_job_fits_the_queue():
    runtime = _doc("runtime-ddp.yaml", "TrainingRuntime")["spec"]
    (container,) = runtime["template"]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
    resources = container["resources"]
    assert resources["requests"] == resources["limits"] and "nvidia.com/gpu" not in resources["limits"]
    hard = _doc("quota.yaml", "ResourceQuota")["spec"]["hard"]
    nodes = runtime["mlPolicy"]["numNodes"]
    assert nodes == ddp_smoke.WORKERS
    assert nodes * int(resources["limits"]["memory"][:-2]) <= int(hard["limits.memory"][:-2])


def test_ddp_verdict_needs_every_worker_from_its_own_pod():
    ok = "OK: worker {} of 2 on {}, 5 steps, same gradients as one process\n"
    assert ddp_smoke.workers_ok(ok.format(0, "pod-a") + ok.format(1, "pod-b"))
    assert not ddp_smoke.workers_ok(ok.format(0, "pod-a"))
    assert not ddp_smoke.workers_ok(ok.format(0, "pod-a") + ok.format(1, "pod-a"))
    assert not ddp_smoke.workers_ok(ok.format(0, "pod-a") * 2)


def _watch(monkeypatch, tmp_path, available: int, get):
    monkeypatch.setattr(run_trainjob, "SAMPLE_S", 0)
    monkeypatch.setattr(run_trainjob, "available_mib", lambda: available)
    monkeypatch.setattr(run_trainjob, "vram_mib", lambda: 10)
    monkeypatch.setattr(run_trainjob, "kubectl", get)
    return run_trainjob.watch("job", 1024, tmp_path)


def _hang(*args, **_):
    raise subprocess.TimeoutExpired(args, 5)


def test_memory_guard_does_not_wait_for_the_cluster(monkeypatch, tmp_path):
    def never(*_, **__):
        raise AssertionError("the guard must not ask the API server first")

    verdict, samples = _watch(monkeypatch, tmp_path, 1000, never)
    assert verdict == "stopped: only 1000 MiB available" and len(samples) == 1


def test_run_ends_when_the_api_server_stays_silent(monkeypatch, tmp_path):
    verdict, samples = _watch(monkeypatch, tmp_path, 4000, _hang)
    assert verdict.startswith(f"stopped: {run_trainjob.MAX_FAILED_CALLS} status calls failed")
    assert run_trainjob.summarise(samples)["peak_vram_mib"] == 10


def test_run_survives_a_short_api_failure(monkeypatch, tmp_path):
    calls = iter([None, None])

    def get(*args, **kwargs):
        if next(calls, "ok") is None:
            _hang(*args)
        if "pods" in args:
            return json.dumps({"items": []})
        return json.dumps({"status": {"conditions": [{"type": "Complete", "status": "True"}]}})

    assert _watch(monkeypatch, tmp_path, 4000, get)[0] == "Complete"


def test_missing_pod_log_does_not_hide_the_verdict(monkeypatch):
    monkeypatch.setattr(run_trainjob, "kubectl", _hang)
    assert run_trainjob.pod_log("job") == ""


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    # dataset_mount saves ``docker logs`` on the way out: these tests need no Docker, and must not
    # touch the one of this machine
    monkeypatch.setattr(run_trainjob.subprocess, "run", lambda *a, **_: None)
    root = tmp_path / "data"
    for sub in ("weights", "kitti/object/ImageSets", "kitti/tracking/training/image_02", "kitti/tracking_eval", "private"):
        (root / sub).mkdir(parents=True)
    return root


def test_data_server_sees_only_the_training_folders_and_cannot_change_them(tmp_path, data_root):
    folders = run_trainjob.served_folders(data_root)
    args = run_trainjob.data_server_args(data_root, folders, tmp_path / "passwd", "image")
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "--mount"]
    assert mounts == [
        f"type=bind,src={data_root}/weights,dst=/data/weights,readonly",
        f"type=bind,src={data_root}/kitti/object,dst=/data/kitti/object,readonly",
        f"type=bind,src={data_root}/kitti/tracking/training/image_02,dst=/data/kitti/tracking/training/image_02,readonly",
        f"type=bind,src={tmp_path}/passwd,dst=/etc/passwd,readonly",
    ]
    assert args[args.index("image") + 1:] == [f"--export=/data/{f}" for f in folders]  # diod shows nested mounts empty
    assert {"--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges"} <= set(args)
    assert not {"-v", "--volume", "-p", "--publish", "--privileged"} & set(args)
    assert args[args.index("--network") + 1] == "minikube"


def test_folder_without_the_dataset_is_refused_before_anything_starts(monkeypatch, tmp_path):
    monkeypatch.setattr(run_trainjob, "docker", lambda *a, **_: 1 / 0)
    monkeypatch.setattr(run_trainjob, "node", lambda _: "")
    with pytest.raises(RuntimeError, match="no weights, kitti/object"), run_trainjob.dataset_mount(tmp_path, tmp_path):
        pass


def test_folder_that_the_pods_cannot_read_is_refused(monkeypatch, tmp_path, data_root):
    calls, asked = [], []
    monkeypatch.setattr(run_trainjob, "docker", lambda *a, **_: calls.append(a[0]) or "x")
    monkeypatch.setattr(run_trainjob, "ignore_signals", lambda: None)
    monkeypatch.setattr(run_trainjob, "node", lambda c: asked.append(c) or (
        "" if "/proc/mounts" in c or ("chroot" in c and "image_02" in c) else "ok"))
    with pytest.raises(RuntimeError, match="10001 .*image_02"), run_trainjob.dataset_mount(data_root, tmp_path):
        pass
    assert calls[-1] == "stop" and any("--userspec=10001:10001" in c for c in asked)


def test_every_path_that_the_training_gets_is_served():
    args = trainjob.detection_args("yolo11n", 1, 1, "apcl/x")
    paths = [a.removeprefix("/apcl-data/") for a in args if a.startswith("/apcl-data/")]
    assert paths and all(any(f"{p}/".startswith(f"{f}/") for f in run_trainjob.SERVED) for p in paths)


def test_mount_that_stays_behind_is_reported(monkeypatch, tmp_path, data_root, capsys):
    left = "x /apcl-data-other 9p ro 0 0\nx /apcl-data/weights 9p ro 0 0"
    answers = iter(["", left, left])
    monkeypatch.setattr(run_trainjob, "docker", lambda *_, **__: "x")
    monkeypatch.setattr(run_trainjob, "ignore_signals", lambda: None)
    monkeypatch.setattr(run_trainjob, "node", lambda c: next(answers) if c == "cat /proc/mounts" else "ok")
    with run_trainjob.dataset_mount(data_root, tmp_path):
        pass
    err = capsys.readouterr().err
    assert "still mounted in the node: /apcl-data/weights\n" in err and "docker exec minikube" in err


def test_pod_user_is_the_one_of_the_image():
    dockerfile = (run_trainjob.REPO_ROOT / "configs/docker/train.Dockerfile").read_text()
    assert re.findall(r"^USER (\d+)", dockerfile, re.M)[-1] == str(run_trainjob.POD_USER)


def test_data_server_is_stopped_when_the_mount_fails(monkeypatch, tmp_path, data_root):
    calls = []
    monkeypatch.setattr(run_trainjob, "docker", lambda *a, **_: calls.append(a[0]) or "x")
    monkeypatch.setattr(run_trainjob, "node", lambda _: "")
    monkeypatch.setattr(run_trainjob, "ignore_signals", lambda: None)
    monkeypatch.setattr(run_trainjob.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="cannot mount"), run_trainjob.dataset_mount(data_root, tmp_path):
        pass
    assert calls == ["ps", "rm", "build", "run", "inspect", "stop"]  # one that a stop of minikube left behind goes first


def test_failed_delete_kills_the_container_and_is_reported(monkeypatch, capsys):
    commands = []
    monkeypatch.setattr(run_trainjob, "kubectl", _hang)
    monkeypatch.setattr(run_trainjob, "node", lambda c: commands.append(c) or "3f2a\n")
    monkeypatch.setattr(run_trainjob, "ignore_signals", lambda: None)
    assert run_trainjob.delete_trainjob("job") is False
    assert "name=k8s_node_job- " in commands[0] and "docker kill" in commands[0]
    err = capsys.readouterr().err
    assert "was killed" in err and "delete trainjob job" in err
    monkeypatch.setattr(run_trainjob, "node", lambda _: "")
    assert run_trainjob.delete_trainjob("job") is False
    assert "may still run" in capsys.readouterr().err


def test_unknown_oom_count_is_not_zero(monkeypatch):
    monkeypatch.setattr(run_trainjob, "node", lambda _: "")
    assert run_trainjob.oom_kills() is None


def test_every_folder_is_mounted_once_and_unmounted_at_the_end(monkeypatch, tmp_path, data_root):
    commands = []
    monkeypatch.setattr(run_trainjob, "docker", lambda *_, **__: "x")
    monkeypatch.setattr(run_trainjob, "node", lambda c: commands.append(c) or ("" if "cat /proc/mounts" in c else "ok"))
    monkeypatch.setattr(run_trainjob, "ignore_signals", lambda: None)
    with run_trainjob.dataset_mount(data_root, tmp_path):
        mounts = [re.search(r"aname=/data/(\S+) x /apcl-data/(\S+) ", c).groups() for c in commands if "mount -t 9p" in c]
        assert mounts == [(f, f) for f in ("weights", "kitti/object", "kitti/tracking/training/image_02")]
        assert run_trainjob.UNMOUNT not in commands
    assert run_trainjob.UNMOUNT in commands


def test_leftover_mount_stops_a_new_run(monkeypatch, tmp_path, data_root):
    monkeypatch.setattr(run_trainjob, "node", lambda _: "host /apcl-data/kitti/object 9p ro 0 0")
    with pytest.raises(RuntimeError, match="already mounted"), run_trainjob.dataset_mount(data_root, tmp_path):
        pass


def test_flywheel_run_and_hash_belong_together():
    base = ["--image", "apcl/train:x", "--epochs", "1", "--seed", "1"]
    args = run_trainjob.parse_args([*base, "--flywheel-run", "r", "--flywheel-sha256", "h"])
    assert (args.flywheel_run, args.flywheel_sha256) == ("r", "h")
    with pytest.raises(SystemExit):
        run_trainjob.parse_args([*base, "--flywheel-run", "r"])
