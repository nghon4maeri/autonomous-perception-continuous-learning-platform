"""Logins and rights of the Kafka users. No broker needed."""

import re
from pathlib import Path

import pytest
import yaml
from confluent_kafka.admin import AclOperation

from scripts import init_kafka_topics as init
from scripts.run_camera_detector import GROUP
from src.platform.fusion.lidar import INPUT
from src.platform.fusion.service import INPUTS
from src.platform.ingestion.kafka_login import ROLES, kafka_login, password_name
from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.monitoring.log_monitor_service import GROUP_ID
from src.platform.serving.camera_stream import INPUT as CAMERA

COMPOSE = (Path(__file__).resolve().parents[2] / "configs/docker/kafka-compose.yml").read_text()


@pytest.mark.parametrize(("servers", "protocol"), [
    ("localhost:9092", "SASL_PLAINTEXT"),
    ("127.0.0.1:9092, localhost:9093", "SASL_PLAINTEXT"),
    ("SASL_PLAINTEXT://localhost:9092", "SASL_PLAINTEXT"),
    ("kafka.example.org:9092", "SASL_SSL"),
    ("localhost:9092,10.0.0.5:9092", "SASL_SSL"),
    ("localhost.example.org:9092", "SASL_SSL"),
    ("kafka.example.org", "SASL_SSL"),
])
def test_password_goes_to_another_machine_only_through_tls(servers, protocol, monkeypatch):
    monkeypatch.setenv("APCL_KAFKA_FUSION_PASSWORD", "secret")
    login = kafka_login("fusion", servers)
    assert login["security.protocol"] == protocol
    assert (login["sasl.username"], login["sasl.password"]) == ("fusion", "secret")


def test_own_authority_is_used_only_with_tls(monkeypatch):
    monkeypatch.setenv("APCL_KAFKA_FUSION_PASSWORD", "secret")
    monkeypatch.setenv("APCL_KAFKA_CA_FILE", "/run/ca.crt")
    assert kafka_login("fusion", "kafka:9093")["ssl.ca.location"] == "/run/ca.crt"
    assert "ssl.ca.location" not in kafka_login("fusion", "localhost:9092")


@pytest.mark.parametrize("value", [None, ""])
def test_no_password_is_an_error_that_names_the_variable(value, monkeypatch):
    monkeypatch.delenv("APCL_KAFKA_REPLAY_PASSWORD", raising=False)
    if value is not None:
        monkeypatch.setenv("APCL_KAFKA_REPLAY_PASSWORD", value)
    with pytest.raises(RuntimeError, match="APCL_KAFKA_REPLAY_PASSWORD.*init_dev_env"):
        SensorProducer(role="replay")
    with pytest.raises(ValueError, match="unknown Kafka user"):
        SensorProducer()


def test_each_program_may_use_exactly_its_topics():
    assert {"admin", *init.RIGHTS} == set(ROLES)
    known = {t["name"] for t in init.TOPICS}
    assert known == set(TOPICS.values())
    assert {t for reads, writes, _ in init.RIGHTS.values() for t in reads + writes} <= known | {"*"}
    assert set(init.RIGHTS["fusion"][0]) == set(INPUTS) and init.RIGHTS["detector"][0] == [INPUT]
    assert init.RIGHTS["camera"][0] == [CAMERA] and init.RIGHTS["camera"][2] == GROUP
    assert init.RIGHTS["monitor"] == ([TOPICS["logs"]], [], GROUP_ID)
    writers = {t: {user for user, (_, writes, _) in init.RIGHTS.items() if t in writes} for t in known}
    assert writers[TOPICS["fusion"]] == {"fusion"} and writers[TOPICS["logs"]] == {"gateway", "camera"}
    assert "*" not in {t for _, writes, _ in init.RIGHTS.values() for t in writes}


def test_topics_have_a_size_limit_also_when_they_exist_already():
    set_ = {}

    class Admin:
        def incremental_alter_configs(self, resources):
            for r in resources:
                set_[r.name] = {e.name: e.value for e in r.incremental_configs}
            return {}

    init.set_limits(Admin(), {"apcl.inference.logs", "somebody.else"})
    assert set(set_) == {"apcl.inference.logs"}
    assert set_["apcl.inference.logs"]["retention.ms"] == "259200000"
    per_partition = sum(int(v) for k, v in set_["apcl.inference.logs"].items() if k.endswith(".bytes"))
    assert per_partition * sum(t["partitions"] for t in init.TOPICS) < 2.5e9


def test_viewer_changes_nothing():
    mine = [b for b in init.bindings() if b.principal == "User:viewer"]
    assert mine and {b.operation for b in mine} <= {AclOperation.READ, AclOperation.DESCRIBE}


def test_a_right_that_is_no_longer_listed_is_taken_away(monkeypatch):
    class Done:
        def __init__(self, value=None):
            self.result = lambda: value

    class Admin:
        def __init__(self, rules):
            self.rules = set(rules)

        def describe_acls(self, _):
            return Done(list(self.rules))

        def create_acls(self, rules):
            self.rules |= set(rules)
            return {rule: Done() for rule in rules}

        def delete_acls(self, filters):
            for f in filters:
                self.rules -= {r for r in self.rules if (r.principal, r.name, r.operation) == (f.principal, f.name, f.operation)}
            return {f: Done() for f in filters}

    admin = Admin(init.bindings())
    monkeypatch.setitem(init.RIGHTS, "monitor", ([], [], None))
    init.set_rights(admin)
    assert admin.rules == set(init.bindings()) and not [r for r in admin.rules if r.principal == "User:monitor"]


def test_every_listener_needs_a_login():
    env = yaml.safe_load(COMPOSE)["services"]["kafka"]["environment"]
    listeners = re.findall(r"(\w+)://", env["KAFKA_LISTENERS"])
    protocols = dict(item.split(":") for item in env["KAFKA_LISTENER_SECURITY_PROTOCOL_MAP"].split(","))
    assert set(listeners) == set(protocols) and set(protocols.values()) == {"SASL_PLAINTEXT"}
    for name in listeners:
        users = dict(re.findall(r'user_(\w+)="\$\{(\w+):', env[f"KAFKA_LISTENER_NAME_{name}_PLAIN_SASL_JAAS_CONFIG"]))
        assert users == {role: password_name(role) for role in ROLES}
    assert env["KAFKA_AUTHORIZER_CLASS_NAME"] and env["KAFKA_SUPER_USERS"] == "User:admin"
    assert "KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND" not in env
