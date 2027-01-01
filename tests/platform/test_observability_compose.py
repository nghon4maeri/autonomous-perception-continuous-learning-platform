"""Static checks of the local observability stack (Phase 3 exit demo): compose hardening and
pinning, loopback listeners, Grafana provisioning, and that every dashboard/scrape reference
matches what the code exports. No Docker needed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import CollectorRegistry

ROOT = Path(__file__).resolve().parents[2]
OBS = ROOT / "configs" / "observability"
COMPOSE = ROOT / "configs" / "docker" / "observability-compose.yml"


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text())


def test_images_pinned_by_tag_and_digest_and_hardened():
    services = _compose()["services"]
    assert set(services) == {"prometheus", "alertmanager", "grafana"}
    for name, svc in services.items():
        assert re.fullmatch(r"[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}", svc["image"]), name
        assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"], name
        assert "no-new-privileges:true" in svc["security_opt"], name
        assert svc["network_mode"] == "host" and svc["mem_limit"], name
        assert "user" not in svc, f"{name}: keep the image's non-root user"
    assert "-slim" not in services["grafana"]["image"]  # -slim lacks the Prometheus plugin


def test_prometheus_image_matches_the_cluster_and_promtool_script():
    img = _compose()["services"]["prometheus"]["image"]
    k8s = (ROOT / "configs/kubernetes/monitoring/prometheus.yaml").read_text()
    script = (ROOT / "scripts/validate_alerts.sh").read_text()
    assert img in k8s and img in script


def test_every_listener_is_loopback():
    svc = _compose()["services"]
    assert "--web.listen-address=127.0.0.1:9090" in svc["prometheus"]["command"]
    am = svc["alertmanager"]["command"]
    assert "--web.listen-address=127.0.0.1:9093" in am
    assert "--cluster.listen-address=" in am  # HA gossip port (9094) off
    assert svc["grafana"]["environment"]["GF_SERVER_HTTP_ADDR"] == "127.0.0.1"


def test_prometheus_and_alertmanager_require_a_login_that_every_client_sends():
    services = _compose()["services"]
    mounts = {
        name: {v["target"]: v for v in svc["volumes"] if isinstance(v, dict)}
        for name, svc in services.items()
    }
    for name in ("prometheus", "alertmanager"):
        assert "--web.config.file=/etc/apcl/web.yml" in services[name]["command"]
    # Alertmanager checks logins but sends none, so it does not get the password
    assert {n: {Path(t).name for t in m} for n, m in mounts.items()} == {
        "prometheus": {"web.yml", "password"},
        "alertmanager": {"web.yml"},
        "grafana": {"password"},
    }
    for target, m in ((t, m) for per_service in mounts.values() for t, m in per_service.items()):
        assert m["source"] == f"${{HOME}}/.config/apcl/metrics/{Path(target).name}"
        assert m["read_only"] is True and m["bind"]["create_host_path"] is False
    for svc in services.values():  # a password in a URL is visible in `ps`
        assert "@127.0.0.1" not in str(svc["healthcheck"]["test"])
    login = {"username": "apcl", "password_file": "/etc/apcl/password"}
    prom = yaml.safe_load((OBS / "prometheus.yml").read_text())
    assert [a["basic_auth"] for a in prom["alerting"]["alertmanagers"]] == [login]
    # the login goes to these two only, never to the host processes that Prometheus scrapes
    jobs = {j["job_name"]: j.get("basic_auth") for j in prom["scrape_configs"]}
    assert {n for n, a in jobs.items() if a} == {"prometheus", "alertmanager"}
    assert jobs["prometheus"] == jobs["alertmanager"] == login
    ds = yaml.safe_load((OBS / "grafana/provisioning/datasources/prometheus.yml").read_text())
    (src,) = ds["datasources"]
    assert src["basicAuth"] is True and src["basicAuthUser"] == "apcl"
    assert src["secureJsonData"] == {"basicAuthPassword": "$__file{/etc/apcl/password}"}


def test_demo_sends_the_login_only_to_prometheus_and_alertmanager(monkeypatch):
    from scripts import phase3_exit_demo as demo

    monkeypatch.setenv("APCL_METRICS_PASSWORD", "pw")
    for base in (demo.PROM, demo.ALERTMANAGER):
        assert demo.request(f"{base}/-/ready").get_header("Authorization") == "Basic YXBjbDpwdw=="
    assert demo.request("http://127.0.0.1:5000/health").get_header("Authorization") is None
    assert demo.request("http://127.0.0.1:90901/x").get_header("Authorization") is None


def test_grafana_has_no_default_or_anonymous_access():
    env = _compose()["services"]["grafana"]["environment"]
    assert env["GF_SECURITY_ADMIN_PASSWORD"].startswith("${APCL_GRAFANA_ADMIN_PASSWORD:?")
    assert env["GF_AUTH_ANONYMOUS_ENABLED"] == "false"
    assert env["GF_SECURITY_COOKIE_SAMESITE"] == "strict"
    # DNS rebinding: Grafana redirects any other Host to the configured loopback domain
    assert env["GF_SERVER_ENFORCE_DOMAIN"] == "true"
    assert env["GF_SERVER_DOMAIN"] == "127.0.0.1"
    assert env["GF_USERS_ALLOW_SIGN_UP"] == "false"
    assert env["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"  # no unpinned downloads at start
    example = (ROOT / ".env.example").read_text()
    assert re.search(r"^APCL_GRAFANA_ADMIN_PASSWORD=$", example, re.M)


def test_slack_override_reads_the_webhook_from_a_file_only():
    override = yaml.safe_load((ROOT / "configs/docker/observability-compose.slack.yml").read_text())
    assert override["secrets"]["slack_webhook_url"]["file"].startswith(
        "${APCL_SLACK_WEBHOOK_URL_FILE:?"
    )
    slack = yaml.safe_load((OBS / "alertmanager.slack.yml").read_text())
    assert slack["global"]["slack_api_url_file"] == "/run/secrets/slack_webhook_url"
    for f in ("alertmanager.slack.yml", "alertmanager.local.yml"):
        assert "hooks.slack.com" not in (OBS / f).read_text()


def test_alertmanager_routes_to_the_local_receiver():
    for f in ("alertmanager.local.yml", "alertmanager.slack.yml"):
        cfg = yaml.safe_load((OBS / f).read_text())
        hooks = [w["url"] for r in cfg["receivers"] for w in r.get("webhook_configs", [])]
        assert hooks == ["http://127.0.0.1:9095/alertmanager"], f
        assert cfg["route"]["group_wait"] == "30s"  # = cluster alertmanager.yml
    from scripts import alert_webhook_receiver as rx

    assert rx.build_parser().parse_args(["--out", "x.jsonl"]).port == 9095


def test_slack_config_also_delivers_to_the_local_receiver():
    """The first route must catch every alert for the local receiver and continue to Slack."""
    route = yaml.safe_load((OBS / "alertmanager.slack.yml").read_text())["route"]
    first, *rest = route["routes"]
    assert first["receiver"] == "local-webhook" and first.get("continue") is True
    assert not first.get("matchers") and not first.get("match")
    severities = {m for r in rest for m in r.get("matchers", [])}
    assert {'severity="critical"', 'severity="warning"'} <= severities


def test_rules_query_only_exported_series():
    exported = _exported_series() | {"up"}
    for f in sorted((OBS / "alerts").glob("*.rules.yml")):
        exprs = [r["expr"] for g in yaml.safe_load(f.read_text())["groups"] for r in g["rules"]]
        used = {n for e in exprs for n in re.findall(r"\bapcl_[a-z0-9_]+", e)}
        assert used and used <= exported, (f.name, used - exported)


def _exported_series() -> set[str]:
    from src.platform.monitoring import drift_monitor as dm
    from src.platform.monitoring.log_monitor_service import KNOWN_FLAGS
    from src.platform.observability.metrics import (
        CameraStreamMetrics,
        InferenceMetrics,
        LidarDetectorMetrics,
        LiveFusionMetrics,
        LogMonitorMetrics,
        SignalCollectorMetrics,
    )

    reg = CollectorRegistry()
    CameraStreamMetrics(reg)
    dm.DriftMetrics(registry=reg)
    LogMonitorMetrics(reg, flags=KNOWN_FLAGS)
    LiveFusionMetrics(reg)
    LidarDetectorMetrics(reg)
    SignalCollectorMetrics(reg)
    names = {s.name for fam in reg.collect() for s in fam.samples}
    m = InferenceMetrics()
    m.inference_total.labels(model="m", status="success").inc()
    m.inference_latency.labels(model="m").observe(0.01)
    m.log_dropped.labels(reason="queue_full").inc()
    names |= {s.name for fam in m.registry.collect() for s in fam.samples}
    return names


@pytest.mark.parametrize(("name", "needed"), [
    ("apcl-phase3", {
        "apcl_inference_latency_seconds_bucket", "apcl_inference_total", "apcl_gateway_log_dropped_total",
        "apcl_log_monitor_flags_total", "apcl_drift_score", "apcl_drift_threshold",
    }),
    ("apcl-live-drive", {"apcl_camera_pictures_total", "apcl_fusion_scenes_total", "apcl_fusion_dropped_total", "apcl_fusion_silent_drives"}),
])
def test_dashboard_queries_only_exported_series_through_the_provisioned_datasource(name, needed):
    ds = yaml.safe_load((OBS / "grafana/provisioning/datasources/prometheus.yml").read_text())
    uid = ds["datasources"][0]["uid"]
    dash = json.loads((OBS / f"grafana/dashboards/{name}.json").read_text())
    panels = [p for p in dash["panels"] if p["type"] != "row"]
    assert all(p["datasource"]["uid"] == uid for p in panels)
    assert all(
        t.get("datasource", {"uid": uid})["uid"] == uid for p in panels for t in p["targets"]
    )
    exprs = [t["expr"] for p in panels for t in p["targets"]]
    used = {n for e in exprs for n in re.findall(r"\bapcl_[a-z0-9_]+", e)}
    exported = _exported_series()
    assert used and used <= exported, used - exported
    assert needed <= used


def test_prometheus_scrapes_the_jobs_the_alert_rules_expect():
    prom = yaml.safe_load((OBS / "prometheus.yml").read_text())
    targets = {j["job_name"]: j["static_configs"][0]["targets"] for j in prom["scrape_configs"]}
    assert targets["drift-monitor"] == ["127.0.0.1:9108"]
    assert targets["log-monitor"] == ["127.0.0.1:9109"]
    assert targets["gateway"] == ["127.0.0.1:8080"]
    rules = "".join(f.read_text() for f in (OBS / "alerts").glob("*.rules.yml"))
    jobs = set(re.findall(r'job="([\w-]+)"', rules))
    assert jobs and jobs <= set(targets), jobs - set(targets)
    interval = prom["global"]["scrape_interval"]
    seconds = int(interval[:-1]) * {"s": 1, "m": 60}[interval[-1]]
    assert seconds <= 30  # apcl-drift.rules.yml staleness window
