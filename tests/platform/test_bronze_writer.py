"""Tests for BronzeWriter — mocks boto3 so no live MinIO needed."""

import json
from unittest.mock import MagicMock

import pytest

from src.platform.storage.bronze_writer import BronzeWriter


@pytest.fixture()
def mock_s3(monkeypatch):
    client = MagicMock()
    # Simulate object NOT existing (404) so first write proceeds
    from botocore.exceptions import ClientError
    client.head_object.side_effect = ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"
    )
    client.exceptions.ClientError = ClientError
    monkeypatch.setattr("src.platform.storage.bronze_writer.get_client", lambda role: client)
    return client


class TestBronzeWriter:
    def test_write_bytes_calls_put_object(self, mock_s3):
        writer = BronzeWriter(dataset_id="kitti", source="real")
        result = writer.write_bytes(b"hello world", "frame_000000.bin")

        assert mock_s3.put_object.called
        call_kwargs = mock_s3.put_object.call_args[1]
        assert call_kwargs["Bucket"] == "apcl-raw"
        assert "kitti/real/" in call_kwargs["Key"]
        assert result.already_existed is False
        assert result.size_bytes == len(b"hello world")

    def test_content_hash_in_key(self, mock_s3):
        import hashlib
        data = b"sensor data"
        writer = BronzeWriter(dataset_id="kitti", source="carla")
        result = writer.write_bytes(data, "frame.bin")
        expected_hash = hashlib.sha256(data).hexdigest()[:8]
        assert expected_hash in result.key

    def test_idempotent_on_existing_object(self, mock_s3):
        # Simulate object already existing (no ClientError on head_object)
        mock_s3.head_object.side_effect = None
        mock_s3.head_object.return_value = {"ContentLength": 42}
        writer = BronzeWriter(dataset_id="kitti", source="real")
        result = writer.write_bytes(b"data", "frame.bin")
        assert result.already_existed is True
        assert not mock_s3.put_object.called

    def test_write_json_serializes_dict(self, mock_s3):
        writer = BronzeWriter(dataset_id="nuscenes", source="real")
        payload = {"frame_id": "000000", "timestamp": 1234567890}
        writer.write_json(payload, "metadata.json")
        call_kwargs = mock_s3.put_object.call_args[1]
        body = call_kwargs["Body"].read()
        assert json.loads(body) == payload

    def test_put_is_conditional_create(self, mock_s3):
        BronzeWriter(dataset_id="kitti").write_bytes(b"x", "f.bin")
        assert mock_s3.put_object.call_args[1]["IfNoneMatch"] == "*"

    def test_concurrent_create_412_is_not_an_overwrite(self, mock_s3):
        from botocore.exceptions import ClientError
        mock_s3.put_object.side_effect = ClientError(
            {"Error": {"Code": "PreconditionFailed", "Message": "At least one of the pre-conditions"}},
            "PutObject",
        )
        result = BronzeWriter(dataset_id="kitti").write_bytes(b"x", "f.bin")
        assert result.already_existed is True
        assert result.object_uri.startswith("s3://apcl-raw/kitti/real/")

    def test_other_put_errors_propagate(self, mock_s3):
        from botocore.exceptions import ClientError
        mock_s3.put_object.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "no"}}, "PutObject")
        with pytest.raises(ClientError):
            BronzeWriter(dataset_id="kitti").write_bytes(b"x", "f.bin")
