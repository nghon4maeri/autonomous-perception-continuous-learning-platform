"""Pure helpers of scripts/phase3_exit_demo.py (the orchestration itself is exercised by the demo run)."""

from __future__ import annotations

import json

import pytest

from scripts import phase3_exit_demo as demo


def _line(received_at, alertname, status="firing", alert_status=None):
    payload = {
        "status": status,
        "alerts": [{"status": alert_status or status, "labels": {"alertname": alertname}}],
    }
    return json.dumps({"received_at": received_at, "path": "/alertmanager", "payload": payload})


def test_alert_times_filters_name_status_and_window(tmp_path):
    f = tmp_path / "alerts.jsonl"
    f.write_text(
        "\n".join(
            [
                _line(100.0, "APCLInputDrift"),  # before the window
                _line(205.0, "APCLLogMonitorDown"),  # other alert
                _line(210.0, "APCLInputDrift", status="resolved"),
                _line(220.0, "APCLInputDrift"),
                _line(230.0, "APCLInputDrift"),
                "",
            ]
        )
    )
    assert demo.alert_times(f, "APCLInputDrift", start=200.0) == [220.0, 230.0]
    assert demo.alert_times(f, "APCLInputDrift", start=200.0, end=225.0) == [220.0]
    assert demo.alert_times(f, "APCLInputDrift", start=0.0, end=150.0) == [100.0]


def test_alert_times_missing_file_is_empty(tmp_path):
    assert demo.alert_times(tmp_path / "none.jsonl", "APCLInputDrift", start=0.0) == []


def test_alert_times_checks_each_alert_in_a_group(tmp_path):
    f = tmp_path / "alerts.jsonl"
    payload = {
        "status": "firing",
        "alerts": [
            {"status": "firing", "labels": {"alertname": "APCLDriftMonitorDown"}},
            {"status": "firing", "labels": {"alertname": "APCLInputDrift"}},
        ],
    }
    f.write_text(json.dumps({"received_at": 50.0, "path": "/a", "payload": payload}) + "\n")
    assert demo.alert_times(f, "APCLInputDrift", start=0.0) == [50.0]


def _matrix(*series):
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [{"metric": {}, "values": [[t, str(v)] for t, v in s]} for s in series],
        },
    }


def test_first_sample_at_or_after():
    resp = _matrix([(90, 1), (105, 0), (120, 1)], [(115, 1)])
    assert demo.first_sample(resp, after=100.0) == 105.0
    assert demo.first_sample(resp, after=100.0, predicate=lambda v: v >= 1) == 115.0
    assert demo.first_sample(resp, after=121.0) is None
    assert demo.first_sample(_matrix(), after=0.0) is None


def test_first_sample_rejects_failed_query():
    with pytest.raises(RuntimeError):
        demo.first_sample({"status": "error", "error": "bad"}, after=0.0)


def test_max_value_ignores_nan():
    assert demo.max_value(_matrix([(1, "NaN"), (2, 0.04)], [(3, 0.02)])) == pytest.approx(0.04)
    assert demo.max_value(_matrix([(1, "NaN")])) is None


def test_timeline_is_relative_to_injection_start():
    t = demo.timeline(1000.0, {"silver": 1062.5, "alert_received": 1210.0, "firing": None})
    assert t == {"silver": 62.5, "alert_received": 210.0, "firing": None}


def test_replay_argv(tmp_path):
    argv = demo.replay_argv(
        root=tmp_path, run_id="p3-inj", augment="brightness=0.3", loop=0, sequences=("0017",)
    )
    assert argv[:3] == [demo.sys.executable, "-m", "src.platform.ingestion.replay_producer"]
    joined = " ".join(argv)
    for part in (
        "--dataset kitti_tracking",
        "--split val",
        "--profile local-dev",
        "--sink gateway",
        "--speed inf",
        "--loop 0",
        "--replay-run-id p3-inj",
        "--augment brightness=0.3",
        "--sequence 0017",
    ):
        assert part in joined
    assert "--augment" not in demo.replay_argv(root=tmp_path, run_id="p3-ref", augment=None, loop=1)


def test_run_ids_are_valid_and_distinct():
    import re

    ids = demo.run_ids("20261221T0130")
    assert set(ids) == {"reference", "control", "injection"}
    assert len(set(ids.values())) == 3
    assert all(re.fullmatch(r"[A-Za-z0-9._-]{1,40}", v) for v in ids.values())


def test_parse_args_defaults_and_rejects_bad_augment(tmp_path):
    args = demo.parse_args(["--root", str(tmp_path)])
    assert args.inject == "brightness=0.3" and args.control == "brightness=1.0"
    with pytest.raises(SystemExit):
        demo.parse_args(["--root", str(tmp_path), "--inject", "brightness=1.5"])
    with pytest.raises(SystemExit):
        demo.parse_args(["--root", str(tmp_path), "--control", "contrast=2"])


def test_first_drift_run_after_injection_start():
    from types import SimpleNamespace as NS

    def run(rid, state, start_ms):
        return NS(info=NS(run_id=rid, start_time=start_ms), data=NS(params={"state": state}))

    runs = [run("old", "drift", 1_000), run("ok", "no_drift", 5_000), run("new", "drift", 9_000)]
    assert demo.first_drift_run(runs, after=4.0).info.run_id == "new"
    assert demo.first_drift_run(runs, after=10.0) is None


def test_run_ids_share_the_current_run_prefix():
    ids = demo.run_ids("20261221T0130")
    prefix = demo.current_run_prefix("20261221T0130")
    assert ids["control"].startswith(prefix) and ids["injection"].startswith(prefix)


def test_alert_times_skips_a_partially_written_last_line(tmp_path):
    f = tmp_path / "alerts.jsonl"
    f.write_text(_line(10.0, "APCLInputDrift") + "\n" + '{"received_at": 20.0, "pay')
    assert demo.alert_times(f, "APCLInputDrift", start=0.0) == [10.0]


def test_demo_passes_only_with_an_evaluated_quiet_control_and_an_alert():
    ok = {
        "time_to_alert_s": 180.0,
        "control_drift_alerts": 0,
        "control_max_drift_score": 0.0,
        "control_max_drift_detected": 0.0,
    }
    assert demo.demo_passed(ok)
    assert not demo.demo_passed({**ok, "control_max_drift_score": None})  # never evaluated
    assert not demo.demo_passed({**ok, "control_drift_alerts": 1})
    assert not demo.demo_passed({**ok, "time_to_alert_s": None})


def test_sigterm_becomes_keyboard_interrupt():
    import signal

    old = signal.getsignal(signal.SIGTERM)
    try:
        demo.install_signal_handlers()
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)


def test_alert_times_can_require_the_alert_to_start_after_a_time(tmp_path):
    """A firing alert re-sent by Alertmanager (leftover from an earlier phase or run) has an old
    startsAt; it must not count as the injection alert."""
    f = tmp_path / "alerts.jsonl"

    def rec(at, starts):
        alert = {"status": "firing", "startsAt": starts, "labels": {"alertname": "APCLInputDrift"}}
        return json.dumps({"received_at": at, "payload": {"status": "firing", "alerts": [alert]}})

    # 1797796800 = 2026-12-20T20:00:00Z
    f.write_text(
        rec(1797796900.0, "2026-12-20T19:55:00.5Z")
        + "\n"
        + rec(1797797000.0, "2026-12-20T20:01:00.123456789Z")
        + "\n"
    )
    assert demo.alert_times(f, "APCLInputDrift", start=0.0) == [1797796900.0, 1797797000.0]
    assert demo.alert_times(f, "APCLInputDrift", start=0.0, started_after=1797796800.0) == [
        1797797000.0
    ]


def test_demo_fails_when_drift_was_detected_during_control():
    ok = {
        "time_to_alert_s": 180.0,
        "control_drift_alerts": 0,
        "control_max_drift_score": 0.0,
        "control_max_drift_detected": 0.0,
    }
    assert demo.demo_passed(ok)
    assert not demo.demo_passed({**ok, "control_max_drift_detected": 1.0})


def test_settle_must_cover_the_pipeline_delay(tmp_path):
    with pytest.raises(SystemExit):
        demo.parse_args(["--root", str(tmp_path), "--settle-s", "60"])
    assert demo.parse_args(["--root", str(tmp_path)]).settle_s >= demo.alert_path_delay_s()


def test_alert_path_delay_excludes_mlflow_confirmation():
    # confirm_evals only delays the MLflow transition run, not the gauge or the alert
    assert demo.alert_path_delay_s() == 60 + 30 + 15 + 15 + 60 + 30


def test_rfc3339_offsets_and_precision():
    assert demo._rfc3339("2026-12-20T20:00:00Z") == 1797796800.0
    assert demo._rfc3339("2026-12-21T03:00:00.123456789+07:00") == pytest.approx(1797796800.123456)
    assert demo._rfc3339("2026-12-21T03:00:00+07:00") == 1797796800.0
    assert demo._rfc3339("2026-12-20T20:00:00.5Z") == 1797796800.5


def test_alert_without_starts_at_does_not_count_when_a_start_is_required(tmp_path):
    f = tmp_path / "alerts.jsonl"
    alert = {"status": "firing", "labels": {"alertname": "APCLInputDrift"}}
    f.write_text(json.dumps({"received_at": 5.0, "payload": {"alerts": [alert]}}) + "\n")
    assert demo.alert_times(f, "APCLInputDrift", start=0.0, started_after=0.0) == []
    assert demo.alert_times(f, "APCLInputDrift", start=0.0) == [5.0]
