"""Logins of the Kafka clients: one user per program, with its password in ``APCL_KAFKA_<ROLE>_PASSWORD``.

What each user may read and write is set by scripts/init_kafka_topics.py.
"""

import os
from typing import Any, Final

ROLES: Final = ("admin", "replay", "gateway", "camera", "detector", "fusion", "monitor", "viewer")
_THIS_MACHINE = {"localhost", "127.0.0.1"}


def password_name(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown Kafka user {role!r} ({', '.join(ROLES)})")
    return f"APCL_KAFKA_{role.upper()}_PASSWORD"


def kafka_login(role: str, bootstrap_servers: str) -> dict[str, str]:
    """Client settings to log in as ``role``. Without its password this raises: there is no other user to fall back to.

    The password is sent as it is, so to another machine only through TLS. ``APCL_KAFKA_CA_FILE``: who signed the certificate of
    Kafka, when it is no public authority.
    """
    name = password_name(role)
    password = os.getenv(name)
    if not password:
        raise RuntimeError(f"{name} is not set: run scripts/init_dev_env.py, then load .env (set -a; . ./.env; set +a).")
    hosts = {server.strip().rpartition("://")[2].rpartition(":")[0] for server in bootstrap_servers.split(",")}
    local, authority = hosts <= _THIS_MACHINE, os.getenv("APCL_KAFKA_CA_FILE")
    return {
        "security.protocol": "SASL_PLAINTEXT" if local else "SASL_SSL",
        "sasl.mechanism": "PLAIN",
        "sasl.username": role,
        "sasl.password": password,
    } | ({"ssl.ca.location": authority} if authority and not local else {})


def stop_if_refused(error: Any) -> None:
    """Raise when ``error`` of a consumed message says that the user may not read the topic.

    The connection looks healthy then, and no message would ever come.
    """
    from confluent_kafka import KafkaError, KafkaException

    if error.code() in (KafkaError.TOPIC_AUTHORIZATION_FAILED, KafkaError.GROUP_AUTHORIZATION_FAILED):
        raise KafkaException(error)
