"""Task 3.1: apcl.inference.logs v1.0 contract (schema file, builder, producer, topic init)."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.platform.ingestion.kafka_producer import TOPICS, SensorProducer
from src.platform.ingestion.schemas import (
    MessageSchemaError,
    build_inference_log_message,
    validate_message,
)
from tests.contracts.test_kafka_schemas import GOOD
from tests.helpers import FakeKafkaClient

REPO = Path(__file__).resolve().parents[2]
TOPIC = "apcl.inference.logs"


def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads((REPO / "schemas/kafka" / f"{TOPIC}.schema.json").read_text()))


def _good() -> dict:
    return copy.deepcopy(GOOD[TOPIC])


def test_topic_registered():
    assert TOPICS["logs"] == TOPIC


def test_schema_is_strict_at_every_level():
    schema = _validator().schema
    assert schema["additionalProperties"] is False
    for name in ("image_stats", "result_ref", "vlm_analysis"):
        assert schema["$defs"][name]["additionalProperties"] is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(vlm_analysis=None),
        lambda m: m.update(object_uri=None),
        lambda m: m.update(status="error", image_stats=None),
        lambda m: m.update(status="timeout", image_stats=None),
        lambda m: m.update(vlm_analysis={
            "model": "Qwen3-VL-2B-Instruct", "scene_tags": ["urban", "night"],
            "hazard": False, "ood": True,
        }),
    ],
)
def test_optional_and_nullable_fields(mutate):
    msg = _good()
    mutate(msg)
    _validator().validate(msg)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("request_id"),
        lambda m: m.update(request_id=""),
        lambda m: m.update(timestamp="2026-12-18T00:00:00Z"),
        lambda m: m.update(object_uri="file:///tmp/x.png"),
        lambda m: m.update(latency_ms=-1),
        lambda m: m.update(status="ERROR"),
        lambda m: m.update(image_stats=None),  # ok request must carry image stats
        lambda m: m["image_stats"].update(width=0),
        lambda m: m["image_stats"].update(brightness=256),
        lambda m: m["image_stats"].update(blur_score=-0.5),
        lambda m: m["image_stats"].pop("blur_score"),
        lambda m: m["image_stats"].update(extra=1),
        lambda m: m.pop("result_ref"),
        lambda m: m["result_ref"].update(frame_id=""),
        lambda m: m.update(detections=[]),  # predictions live in apcl.inference.results only
        lambda m: m.update(vlm_analysis={"scene_tags": ["x"], "hazard": "no", "ood": False,
                                         "model": "m"}),
        lambda m: m.update(vlm_analysis={"scene_tags": [], "hazard": False, "ood": False}),
        lambda m: m.update(schema_version="2.0"),
    ],
)
def test_bad_log_message_rejected(mutate):
    msg = _good()
    mutate(msg)
    assert list(_validator().iter_errors(msg)), msg


def test_builder_output_validates_and_is_faithful():
    msg = build_inference_log_message(
        request_id="r-1", timestamp=5.0, model="yolo11n", model_version="1", latency_ms=3.25,
        status="ok", image_stats={"width": 64, "height": 48, "brightness": 10.0, "blur_score": 1.0},
        sequence_id="0017", frame_id="000001",
    )
    validate_message(TOPIC, msg)
    assert msg["object_uri"] is None
    assert msg["result_ref"] == {"sequence_id": "0017", "frame_id": "000001"}
    assert "vlm_analysis" not in msg


def test_ok_log_without_image_stats_is_invalid():
    with pytest.raises(MessageSchemaError):
        validate_message(TOPIC, build_inference_log_message(
            request_id="r-2", timestamp=5.0, model="m", model_version="1", latency_ms=1.0,
            status="ok", image_stats=None, sequence_id="s", frame_id="f",
        ))


def test_producer_keys_log_by_request_id():
    client = FakeKafkaClient()
    producer = SensorProducer(client=client)
    payload = _good()
    producer.publish_inference_log(payload)
    assert client.messages(TOPIC) == [(payload["request_id"], payload)]


def test_producer_rejects_invalid_log():
    client = FakeKafkaClient()
    producer = SensorProducer(client=client)
    bad = _good()
    bad["status"] = "nope"
    with pytest.raises(MessageSchemaError):
        producer.publish_inference_log(bad)
    assert client.total() == 0


def _init_topic_specs() -> dict[str, dict]:
    """TOPICS list of scripts/init_kafka_topics.py, read without importing confluent_kafka."""
    tree = ast.parse((REPO / "scripts" / "init_kafka_topics.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign | ast.Assign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id == "TOPICS":
                return {t["name"]: t for t in ast.literal_eval(node.value)}
    raise AssertionError("TOPICS not found in init_kafka_topics.py")


def test_init_script_creates_every_contract_topic():
    specs = _init_topic_specs()
    assert set(specs) == set(TOPICS.values())
    assert specs[TOPIC]["partitions"] == 5
