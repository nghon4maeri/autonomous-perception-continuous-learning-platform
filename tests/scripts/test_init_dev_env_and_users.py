"""scripts/init_dev_env.py and scripts/init_mlflow_users.py (C7). No server needed."""

from __future__ import annotations

import importlib.util
import json
import re
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sec = _load("init_dev_env")
users = _load("init_mlflow_users")


def _env(text: str) -> dict[str, str]:
    return dict(re.findall(r"^([A-Za-z_]\w*)=(.*)$", text, re.M))


# ------------------------------------------------------------------ init_dev_env


def test_fill_sets_missing_and_empty_values_and_keeps_the_rest():
    text = "# note\nMINIO_SECRET_KEY=keep-me\nAPCL_S3_INGEST_SECRET_KEY=\nAPCL_S3_KFP_SECRET_KEY=mine\n"
    out, names = sec.fill(text)
    env = _env(out)
    assert env["MINIO_SECRET_KEY"] == "keep-me" and env["APCL_S3_KFP_SECRET_KEY"] == "mine"
    assert "APCL_S3_KFP_SECRET_KEY" not in names and "APCL_S3_INGEST_SECRET_KEY" in names
    kept = {"APCL_S3_KFP_SECRET_KEY", "MINIO_SECRET_KEY"}
    generated = [env[n] for n in sec.GENERATED if n not in kept]
    assert all(re.fullmatch(r"[\w-]{43}", v) for v in generated)  # safe in sh, compose and JSON
    assert len(set(generated)) == len(generated)
    assert out.startswith("# note\n") and out.count("APCL_S3_INGEST_SECRET_KEY=") == 1
    assert out.index("APCL_MLFLOW_ADMIN_PASSWORD=") < out.index("MLFLOW_TRACKING_PASSWORD=")
    assert sec.fill(out) == (out, [])


def test_fill_treats_a_comment_or_empty_quotes_as_empty():
    text = 'APCL_S3_INGEST_SECRET_KEY=   # fill me\nAPCL_S3_SILVER_SECRET_KEY="" # x\nAPCL_S3_KFP_SECRET_KEY=a#b\nMINIO_SECRET_KEY=change-me-min-8-chars\n'
    out, names = sec.fill(text)
    assert {"APCL_S3_INGEST_SECRET_KEY", "APCL_S3_SILVER_SECRET_KEY", "MINIO_SECRET_KEY"} <= set(names)
    assert "#" not in _env(out)["APCL_S3_INGEST_SECRET_KEY"]
    assert _env(out)["APCL_S3_KFP_SECRET_KEY"] == "a#b"


def test_filled_file_gives_the_shell_a_usable_login(tmp_path):
    """MLFLOW_TRACKING_PASSWORD refers to the admin password: it must come after it."""
    import subprocess

    env = tmp_path / ".env"
    env.write_text(sec.fill("MLFLOW_TRACKING_PASSWORD=\nMLFLOW_TRACKING_USERNAME=\n")[0])
    script = f'. {env}; [ -n "$MLFLOW_TRACKING_PASSWORD" ] && [ "$MLFLOW_TRACKING_PASSWORD" = "$APCL_MLFLOW_ADMIN_PASSWORD" ] && echo "$MLFLOW_TRACKING_USERNAME"'
    assert subprocess.run(["sh", "-c", script], capture_output=True, text=True).stdout == "admin\n"


def test_main_writes_private_files_and_never_prints_a_value(tmp_path, capsys):
    env, cfg = tmp_path / ".env", tmp_path / "a" / "apcl"
    env.write_text("X=1\n")
    env.chmod(0o644)
    args = ["--env-file", str(env), "--config-dir", str(cfg)]
    assert sec.main(args) == 0
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert {stat.S_IMODE((cfg / d).stat().st_mode) for d in ("mlflow-auth", "metrics")} == {0o700}
    printed = capsys.readouterr().out
    assert not [n for n in sec.GENERATED if _env(env.read_text())[n] in printed]
    before = env.read_text(), (cfg / "metrics/web.yml").read_text()
    assert sec.main(args) == 0
    assert (env.read_text(), (cfg / "metrics/web.yml").read_text()) == before
    out = capsys.readouterr().out
    assert "nothing to add" in out and "unchanged" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == [".env", "a"]  # no temp file left


def test_metrics_login_follows_the_password_in_env(tmp_path):
    import yaml

    d = tmp_path / "metrics"
    assert sec.write_metrics_login(d, "first-pw") and not sec.write_metrics_login(d, "first-pw")
    assert sec.write_metrics_login(d, "second-pw")
    assert (d / "password").read_text() == "second-pw"  # no newline: it is sent as is
    hashed = yaml.safe_load((d / "web.yml").read_text())["basic_auth_users"]["apcl"]
    assert sec.bcrypt("second-pw", hashed) == hashed != sec.bcrypt("first-pw", hashed)


def test_metrics_login_repairs_a_half_written_state(tmp_path):
    """nobody in the containers must be able to read both files, whatever the umask."""
    import os

    d, old = tmp_path / "metrics", os.umask(0o077)
    try:
        sec.write_metrics_login(d, "pw")
        modes = {stat.S_IMODE((d / f).stat().st_mode) for f in ("password", "web.yml")}
        assert modes == {0o644}
        (d / "password").chmod(0o600)
        assert not sec.write_metrics_login(d, "pw")
        assert stat.S_IMODE((d / "password").stat().st_mode) == 0o644
    finally:
        os.umask(old)
    for broken in ("", f'basic_auth_users:\n  apcl: "{sec.bcrypt("other")}"\n'):
        (d / "web.yml").write_text(broken)
        assert sec.write_metrics_login(d, "pw") and not sec.write_metrics_login(d, "pw")


@pytest.mark.parametrize("bad", ["", "x # note", "a/b", 'a"b'])
def test_metrics_password_that_breaks_a_file_format_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="APCL_METRICS_PASSWORD"):
        sec.write_metrics_login(tmp_path / "metrics", bad)


def test_env_value_reads_like_a_shell():
    text = "A=1\nexport B='x y'\nA=\"2\"\nAB=3\n"
    assert (sec.env_value(text, "A"), sec.env_value(text, "B")) == ("2", "x y")


def test_main_needs_an_env_file(tmp_path):
    assert sec.main(["--env-file", str(tmp_path / "no"), "--config-dir", str(tmp_path / "a")]) == 1


def test_example_and_compose_files_use_exactly_the_generated_names():
    example = _env((ROOT / ".env.example").read_text())
    assert {n for n in sec.GENERATED if example.get(n) == ""} == set(sec.GENERATED)
    assert {n: example[n] for n in sec.DEFAULTS} == sec.DEFAULTS
    used = set()
    for f in ("seaweedfs-compose.yml", "mlflow-compose.yml", "kafka-compose.yml"):
        used |= set(re.findall(r"\$\{((?:APCL|MINIO)_\w*(?:SECRET_KEY|PASSWORD)):\?", (ROOT / "configs/docker" / f).read_text()))
    accounts = {var for var, _ in users.USERS.values()}
    written_to_files = {"APCL_METRICS_PASSWORD"}  # mounted, not passed as a variable
    assert used | accounts | written_to_files == set(sec.GENERATED)


# ------------------------------------------------------------------ init_mlflow_users


class FakeServer:
    """The endpoints of MLflow 3.18.2 basic auth that the script calls."""

    def __init__(self, accounts: dict[str, str], experiments: dict[str, str]) -> None:
        self.accounts, self.experiments = {"admin": "root-pw", **accounts}, experiments
        self.grants: dict[tuple[str, str], str] = {}
        self.open = False  # True = server started without basic auth
        self.grant_error: str | None = None

    def request(self, method, url, *, auth=None, timeout=None, params=None, json=None):
        path = url.split("/api/", 1)[1]
        if not self.open and (auth is None or self.accounts.get(auth[0]) != auth[1]):
            return self._r(401)
        if path.endswith("users/current"):
            return self._r(200)
        assert auth[0] == "admin", "only the admin manages accounts"
        if path.endswith("users/get"):
            return self._r(200 if params["username"] in self.accounts else 404)
        if path.endswith(("users/create", "users/update-password")):
            assert (json["username"] in self.accounts) == path.endswith("update-password")
            self.accounts[json["username"]] = json["password"]
            return self._r(200)
        if path.endswith("experiments/get-by-name"):
            eid = self.experiments.get(params["experiment_name"])
            return self._r(200, {"experiment": {"experiment_id": eid}}) if eid else self._r(404)
        if path.endswith("experiments/create"):
            self.experiments[json["name"]] = str(20 + len(self.experiments))
            return self._r(200, {"experiment_id": self.experiments[json["name"]]})
        if path.endswith("permissions/grant"):
            key = (json["username"], json["resource_id"])
            if self.grant_error or key in self.grants:
                return self._r(400, {"error_code": self.grant_error or "RESOURCE_ALREADY_EXISTS"})
            self.grants[key] = json["permission"]
            return self._r(200)
        raise AssertionError(path)

    @staticmethod
    def _r(status: int, body: dict | None = None):
        import requests

        r = requests.Response()
        r.status_code, r._content = status, json.dumps(body or {}).encode()
        return r


@pytest.fixture()
def server(monkeypatch):
    srv = FakeServer({"apcl-monitor": "stale"}, {"apcl/track-c/kitti-drift-demo": "10"})
    monkeypatch.setattr(users.requests, "request", srv.request)
    monkeypatch.setattr(users.requests, "get", lambda url, **kw: srv.request("GET", url, **kw))
    monkeypatch.setenv("APCL_MLFLOW_ADMIN_PASSWORD", "root-pw")
    monkeypatch.setenv("APCL_MLFLOW_TRAINER_PASSWORD", "t-pw")
    monkeypatch.setenv("APCL_MLFLOW_MONITOR_PASSWORD", "m-pw")
    monkeypatch.setenv("APCL_MLFLOW_DRIFT_PASSWORD", "d-pw")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test:5000")
    return srv


def test_users_are_created_updated_and_granted_idempotently(server, capsys):
    assert users.main() == 0
    out = capsys.readouterr().out
    assert "apcl-trainer: created" in out and "apcl-monitor: password updated" in out
    assert server.accounts == {"admin": "root-pw", "apcl-trainer": "t-pw", "apcl-monitor": "m-pw", "apcl-drift": "d-pw"}
    trigger = server.experiments["apcl/track-c/retrain-trigger"]  # created, so admin owns it
    trainer = {("apcl-trainer", server.experiments[e]): "EDIT" for e in users.USERS["apcl-trainer"][1]}
    assert len(trainer) == 2
    stream = server.experiments["apcl/track-c/kitti-stream-drift"]
    assert server.grants == {("apcl-monitor", e): "EDIT" for e in ("10", trigger)} | {("apcl-drift", stream): "EDIT"} | trainer
    assert users.main() == 0
    assert capsys.readouterr().out.count("unchanged") == 3
    assert "-pw" not in out


def test_monitor_grants_match_the_services_it_runs():
    from src.platform.monitoring.drift_monitor import EXPERIMENT as DRIFT
    from src.platform.training.webhook_trigger import EXPERIMENT as TRIGGER

    manifest = (Path(users.__file__).parents[1] / "configs/kubernetes/monitors/drift-monitor.yaml").read_text()
    in_cluster = re.search(r"--experiment=(\S+)", manifest)[1]
    assert set(users.USERS["apcl-monitor"][1]) == {DRIFT, TRIGGER}
    assert users.USERS["apcl-drift"][1] == (in_cluster,)


def test_trainer_may_write_where_the_pods_log():
    from scripts.gate_candidate import EXPERIMENT as GATE
    from scripts.run_trainjob import EXPERIMENT as TRAINJOB
    from scripts.select_hard_cases import EXPERIMENT as SELECT

    assert set(users.USERS["apcl-trainer"][1]) == {TRAINJOB, SELECT, GATE}


def test_other_grant_errors_are_raised(server):
    server.grant_error = "INVALID_PARAMETER_VALUE"
    with pytest.raises(RuntimeError, match="INVALID_PARAMETER_VALUE"):
        users.main()


def test_refuses_a_server_without_login_and_missing_secrets(server, monkeypatch, capsys):
    server.open = True
    assert users.main() == 1 and "basic auth is not active" in capsys.readouterr().err
    monkeypatch.delenv("APCL_MLFLOW_TRAINER_PASSWORD")
    assert users.main() == 1 and "APCL_MLFLOW_TRAINER_PASSWORD" in capsys.readouterr().err
