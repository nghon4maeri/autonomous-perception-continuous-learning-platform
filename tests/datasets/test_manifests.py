"""Tests for dataset manifest YAML files.

Validates that every manifest in datasets/manifests/ conforms to the schema
and contains no obviously invalid data. These tests do NOT require datasets
to be downloaded — they only check the YAML metadata files.
"""

from pathlib import Path

import pytest
import yaml

from datasets.adapters.validation import validate_manifest_yaml

MANIFESTS_DIR = Path(__file__).parent.parent.parent / "datasets" / "manifests"
MANIFEST_FILES = list(MANIFESTS_DIR.glob("*.yaml"))


@pytest.mark.parametrize("manifest_path", MANIFEST_FILES, ids=[p.stem for p in MANIFEST_FILES])
def test_manifest_is_valid_yaml(manifest_path: Path):
    """Every manifest must be valid YAML."""
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), f"{manifest_path.name} did not parse as a dict"


@pytest.mark.parametrize("manifest_path", MANIFEST_FILES, ids=[p.stem for p in MANIFEST_FILES])
def test_manifest_passes_schema_validation(manifest_path: Path):
    """Every manifest must pass the required-field validation."""
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    issues = validate_manifest_yaml(data)
    assert issues == [], (
        f"{manifest_path.name} has schema issues:\n"
        + "\n".join(f"  - {i}" for i in issues)
    )


@pytest.mark.parametrize("manifest_path", MANIFEST_FILES, ids=[p.stem for p in MANIFEST_FILES])
def test_manifest_has_apcl_tasks(manifest_path: Path):
    """Every manifest must declare at least one APCL task."""
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    tasks = data.get("tasks", [])
    assert len(tasks) > 0, f"{manifest_path.name} has no tasks defined"


def test_oxford_robotcar_marked_unavailable():
    """Oxford RobotCar must be marked as unavailable (withdrawn 2026-10-22)."""
    manifest_path = MANIFESTS_DIR / "oxford_robotcar.yaml"
    if not manifest_path.exists():
        pytest.skip("oxford_robotcar.yaml not found")
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    status = str(data.get("status", "")).lower()
    assert "unavailable" in status or "withdrawn" in status, (
        "oxford_robotcar.yaml must be marked as unavailable/withdrawn"
    )


def test_registry_references_all_manifests():
    """datasets/registry.yaml must reference every manifest file."""
    registry_path = Path(__file__).parent.parent.parent / "datasets" / "registry.yaml"
    if not registry_path.exists():
        pytest.skip("registry.yaml not found")
    with open(registry_path) as f:
        registry = yaml.safe_load(f)
    datasets = registry.get("datasets", [])
    registered_ids = {d["id"] for d in datasets}
    for manifest_path in MANIFEST_FILES:
        with open(manifest_path) as f:
            manifest = yaml.safe_load(f)
        ds_id = manifest.get("id")
        assert ds_id in registered_ids, (
            f"Manifest '{manifest_path.name}' has id='{ds_id}' "
            f"but it is not referenced in registry.yaml"
        )
