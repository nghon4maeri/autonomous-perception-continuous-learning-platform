"""Task 3.7: Kustomize base + laptop-s1 overlay — quotas fit the measured RAM.

Pure YAML checks (no cluster). The rendered-output test runs only when kubectl is installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[2] / "configs/kubernetes"
S1 = K8S / "overlays/laptop-s1"
APCL_NAMESPACES = {"apcl-serving", "apcl-monitoring", "apcl-training"}
S1_NAMESPACES = {"apcl-serving", "apcl-monitoring"}

_UNITS = {"Ki": 1 / 1024, "Mi": 1, "Gi": 1024, "": 1 / (1024 * 1024)}


def _mib(q: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(Ki|Mi|Gi)?", str(q))
    assert m, f"unsupported memory quantity {q!r}"
    return float(m[1]) * _UNITS[m[2] or ""]


def _docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def _overlay_docs(root: Path) -> list[dict]:
    """Resolve a kustomization's `resources` recursively (plain files and directories)."""
    kust = yaml.safe_load((root / "kustomization.yaml").read_text())
    out: list[dict] = []
    for res in kust.get("resources", []):
        p = (root / res).resolve()
        out += _overlay_docs(p) if p.is_dir() else _docs(p)
    return out


def _kind(docs, kind):
    return [d for d in docs if d["kind"] == kind]


def test_base_has_namespaces_and_defaults_but_no_quota():
    docs = _overlay_docs(K8S / "base")
    assert {d["metadata"]["name"] for d in _kind(docs, "Namespace")} == APCL_NAMESPACES
    assert not _kind(docs, "ResourceQuota")
    assert {d["metadata"]["namespace"] for d in _kind(docs, "LimitRange")} == APCL_NAMESPACES
    for ns in _kind(docs, "Namespace"):
        labels = ns["metadata"]["labels"]
        assert labels["pod-security.kubernetes.io/enforce"] in ("baseline", "restricted")
    assert "apcl-platform" not in {d["metadata"]["name"] for d in _kind(docs, "Namespace")}


def test_s1_quotas_only_for_s1_namespaces():
    quotas = _kind(_overlay_docs(S1), "ResourceQuota")
    assert {q["metadata"]["namespace"] for q in quotas} == S1_NAMESPACES  # no apcl-training


def test_s1_quotas_fit_measured_ram():
    budget = yaml.safe_load((S1 / "ram-budget.yaml").read_text())
    available = float(os.getenv("APCL_RAM_AVAILABLE_MIB") or budget["available_mib"])
    quotas = _kind(_overlay_docs(S1), "ResourceQuota")
    limits = sum(_mib(q["spec"]["hard"]["limits.memory"]) for q in quotas)
    overhead = budget["minikube_idle_mib"] + budget["addons_reserve_mib"] + budget["margin_mib"]
    assert limits + overhead <= available, (
        f"quota {limits:.0f} MiB + overhead {overhead} MiB > available {available:.0f} MiB"
    )
    for q in quotas:  # requests never exceed limits, every quota caps memory and pods
        hard = q["spec"]["hard"]
        assert _mib(hard["requests.memory"]) <= _mib(hard["limits.memory"])
        assert int(hard["pods"]) > 0


def test_single_gpu_across_the_slice():
    quotas = _kind(_overlay_docs(S1), "ResourceQuota")
    gpus = sum(int(q["spec"]["hard"].get("requests.nvidia.com/gpu", 0)) for q in quotas)
    assert gpus <= 1  # RTX 4060: one GPU workload at a time


def test_no_cluster_admin_anywhere():
    for f in K8S.rglob("*.yaml"):
        assert "cluster-admin" not in f.read_text(), f


def test_limitrange_defaults_fit_inside_the_smallest_quota():
    docs = _overlay_docs(S1)
    smallest = min(_mib(q["spec"]["hard"]["limits.memory"]) for q in _kind(docs, "ResourceQuota"))
    for lr in _kind(docs, "LimitRange"):
        for lim in lr["spec"]["limits"]:
            assert _mib(lim["default"]["memory"]) <= smallest


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")
@pytest.mark.parametrize("root", [K8S / "base", S1], ids=["base", "laptop-s1"])
def test_kustomize_renders(root):
    out = subprocess.run(["kubectl", "kustomize", str(root)], capture_output=True, text=True,
                         timeout=60, check=True).stdout
    kinds = [d["kind"] for d in yaml.safe_load_all(out) if d]
    assert kinds.count("Namespace") == 3
    for d in yaml.safe_load_all(out):
        if d:
            assert d["metadata"]["labels"]["app.kubernetes.io/part-of"] == "apcl"
