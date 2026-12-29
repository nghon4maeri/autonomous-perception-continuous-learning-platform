#!/usr/bin/env python
"""Create the limited MLflow accounts (C7) and grant their experiments. Idempotent.

The server runs with basic auth and ``default_permission = READ``: every account reads
everything and may create experiments, and changes only what it created or was granted here.

- ``apcl-trainer``: training and pipeline pods; may write to their experiments, also when somebody else (a trial run on
  the laptop) was the first to log there.
- ``apcl-monitor``: drift demo and retrain webhook on this machine; may write to their two experiments.
- ``apcl-drift``: the drift monitor in the cluster; may write to its own experiment only.

An account whose password no longer matches ``.env`` gets the ``.env`` value.

    set -a; . ./.env; set +a
    python scripts/init_mlflow_users.py
"""

from __future__ import annotations

import os
import sys
from typing import Any

import requests

USERS = {  # name -> (password variable, experiments it may edit)
    "apcl-trainer": (
        "APCL_MLFLOW_TRAINER_PASSWORD",
        ("apcl/track-a/kitti-trainjob", "apcl/track-c/kitti-retraining"),
    ),
    "apcl-monitor": (
        "APCL_MLFLOW_MONITOR_PASSWORD",
        ("apcl/track-c/kitti-drift-demo", "apcl/track-c/retrain-trigger"),
    ),
    "apcl-drift": ("APCL_MLFLOW_DRIFT_PASSWORD", ("apcl/track-c/kitti-stream-drift",)),
}


class Mlflow:
    """The few REST calls needed (``mlflow.server.auth.client`` needs Flask-WTF, server only)."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        self.uri, self.auth = uri.rstrip("/"), (user, password)

    def call(
        self, method: str, path: str, *, ok: tuple[int, ...] = (200,), auth=None, **kw: Any
    ) -> requests.Response:
        r = requests.request(
            method, f"{self.uri}/api/{path}", auth=auth or self.auth, timeout=10, **kw
        )
        if r.status_code not in ok:
            raise RuntimeError(f"{method} {path}: HTTP {r.status_code} {r.text[:200]}")
        return r


def ensure_user(api: Mlflow, name: str, password: str) -> str:
    """Create ``name`` or bring its password in line; returns what was done."""
    me = api.call("GET", "2.0/mlflow/users/current", ok=(200, 401), auth=(name, password))
    if me.status_code == 200:
        return "unchanged"
    body = {"username": name, "password": password}
    known = api.call("GET", "2.0/mlflow/users/get", ok=(200, 404), params={"username": name})
    if known.status_code == 404:
        api.call("POST", "2.0/mlflow/users/create", json=body)
        return "created"
    api.call("PATCH", "2.0/mlflow/users/update-password", json=body)
    return "password updated"


def grant_experiment(api: Mlflow, user: str, experiment: str) -> str:
    """Give ``user`` EDIT on ``experiment``. Creates it first (as admin) when it is missing:
    otherwise whoever logs there first would own it, and ``user`` could be left with READ."""
    r = api.call(
        "GET",
        "2.0/mlflow/experiments/get-by-name",
        ok=(200, 404),
        params={"experiment_name": experiment},
    )
    if r.status_code == 200:
        experiment_id = r.json()["experiment"]["experiment_id"]
    else:
        r = api.call("POST", "2.0/mlflow/experiments/create", json={"name": experiment})
        experiment_id = r.json()["experiment_id"]
    granted = api.call(
        "POST",
        "3.0/mlflow/users/permissions/grant",
        ok=(200, 400),
        json={
            "username": user,
            "resource_type": "experiment",
            "resource_id": experiment_id,
            "permission": "EDIT",
        },
    )
    if granted.status_code == 400 and "RESOURCE_ALREADY_EXISTS" not in granted.text:
        raise RuntimeError(f"grant {user} on {experiment}: {granted.text[:200]}")
    return "EDIT"


def main() -> int:
    names = ["APCL_MLFLOW_ADMIN_PASSWORD", *(var for var, _ in USERS.values())]
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        print(f"error: not set: {', '.join(missing)} (scripts/init_dev_env.py)", file=sys.stderr)
        return 1
    uri = os.getenv("MLFLOW_TRACKING_URI") or "http://localhost:5000"
    api = Mlflow(uri, "admin", os.environ["APCL_MLFLOW_ADMIN_PASSWORD"])
    if requests.get(f"{uri}/api/2.0/mlflow/users/current", timeout=10).status_code != 401:
        print(f"error: {uri} answers without a login: basic auth is not active", file=sys.stderr)
        return 1
    for user, (var, experiments) in USERS.items():
        print(f"{user}: {ensure_user(api, user, os.environ[var])}")
        for exp in experiments:
            print(f"  {exp}: {grant_experiment(api, user, exp)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
