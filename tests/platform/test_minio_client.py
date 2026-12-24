"""S3 identities: each role signs with its own key and never falls back to the admin key."""

from __future__ import annotations

import pytest

from src.platform.storage import minio_client as mc


@pytest.fixture(autouse=True)
def _fresh_clients(monkeypatch):
    clients = mc.get_client  # a test may replace the module attribute
    clients.cache_clear()
    for role in mc.S3_ROLES:
        monkeypatch.delenv(f"APCL_S3_{role.upper()}_SECRET_KEY", raising=False)
    monkeypatch.setenv("MINIO_ACCESS_KEY", "root")
    monkeypatch.setenv("MINIO_SECRET_KEY", "root-secret")
    yield
    clients.cache_clear()


def _signs_as(client) -> tuple[str, str]:
    creds = client._request_signer._credentials
    return creds.access_key, creds.secret_key


def test_each_role_uses_its_own_identity(monkeypatch):
    monkeypatch.setenv("APCL_S3_INGEST_SECRET_KEY", "i-secret")
    monkeypatch.setenv("APCL_S3_SILVER_SECRET_KEY", "s-secret")
    assert _signs_as(mc.get_client("ingest")) == ("apcl-ingest", "i-secret")
    assert _signs_as(mc.get_client("silver")) == ("apcl-silver", "s-secret")
    assert _signs_as(mc.get_client("admin")) == ("root", "root-secret")
    assert mc.get_client("silver") is mc.get_client("silver")


def test_missing_role_secret_raises_instead_of_using_admin():
    with pytest.raises(RuntimeError, match="APCL_S3_SILVER_SECRET_KEY.*init_dev_env"):
        mc.get_client("silver")


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="unknown S3 role 'gold'"):
        mc.get_client("gold")


def test_writers_and_stores_ask_for_their_role(monkeypatch):
    from unittest.mock import MagicMock

    from src.platform.monitoring.log_monitor_service import S3ObjectStore
    from src.platform.storage.bronze_writer import BronzeWriter
    from src.platform.storage.silver_processor import SilverProcessor

    asked = []
    client = MagicMock()

    def fake(role):
        asked.append(role)
        return client

    monkeypatch.setattr(mc, "get_client", fake)
    monkeypatch.setattr("src.platform.storage.bronze_writer.get_client", fake)
    monkeypatch.setattr("src.platform.storage.silver_processor.get_client", fake)
    S3ObjectStore()
    BronzeWriter(dataset_id="kitti").write_bytes(b"x", "a.bin")
    frame = type("Frame", (), {"model_dump": lambda self: {}})()
    SilverProcessor(dataset_id="kitti", split="train").write_frame(
        frame, "s", "f", validate_fn=lambda _: []
    )
    assert asked == ["silver", "ingest", "silver"]
