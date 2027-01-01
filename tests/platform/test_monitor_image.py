"""The image of the log and drift monitors (configs/docker/monitor.Dockerfile). Nothing is built here."""

import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO / "configs/docker/monitor.Dockerfile"
RULES = [r for r in Path(f"{DOCKERFILE}.dockerignore").read_text().split("\n") if r and not r.startswith("#")]
_LOADED = """
import json, sys
sys.path.insert(0, ".")
import src.platform.monitoring.drift_monitor, src.platform.monitoring.rate_alert, src.platform.monitoring.latency_profile
import src.platform.observability.metrics, src.platform.observability.notifier, src.platform.storage.minio_client
import src.platform.monitoring.log_monitor_service, src.platform.tracking.mlflow_helpers
print(json.dumps([f for m in list(sys.modules.values()) if (f := getattr(m, "__file__", None))]))
"""


def _enters(file: str) -> bool:
    path = PurePosixPath(file)
    return any(PurePosixPath(r[1:]).parent == path.parent and fnmatch(path.name, PurePosixPath(r[1:]).name) for r in RULES[1:])


def test_every_module_of_the_monitors_is_in_the_image():
    out = subprocess.run([sys.executable, "-c", _LOADED], cwd=REPO, capture_output=True, text=True, check=True, timeout=60)
    files = [Path(f).resolve() for f in json.loads(out.stdout.splitlines()[-1])]
    own = {str(f.relative_to(REPO)) for f in files if f.is_relative_to(REPO)}
    assert "src/platform/monitoring/drift.py" in own
    assert [f for f in own if not _enters(f)] == []


def test_only_code_schemas_and_settings_may_enter():
    assert RULES[0] == "*" and all(r.startswith("!") for r in RULES[1:])
    assert _enters("schemas/kafka/apcl.inference.logs.schema.json") or any(r.startswith("!schemas/kafka/") for r in RULES)
    assert _enters("configs/monitoring/latency_spike.yaml") and not _enters(".env")


def test_packages_are_the_versions_that_are_tested():
    def pins(name: str) -> dict[str, str]:
        return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^\s;\\]+)", (REPO / "requirements" / name).read_text(), re.M))

    image, tested = pins("monitor.txt"), pins("ci-cpu.txt") | pins("security.txt")
    assert {"evidently", "mlflow-skinny", "confluent-kafka"} <= image.keys()
    assert {n: v for n, v in image.items() if tested.get(n) != v} == {}


def test_the_part_of_evidently_that_is_called_tests_stays():
    # Every comparison imports evidently.legacy.tests; the image that lacked it started and then failed at the first full window.
    assert "find . -path ./site-packages/evidently -prune -o -type d" in DOCKERFILE.read_text()
    monitor = (REPO / "src/platform/monitoring/drift_monitor.py").read_text()
    assert "\n    import evidently" in monitor
