"""Tags of a vision language model and the comparison with a black picture."""

import json

import numpy as np
import pytest

from src.platform.labeling import scene_tags as st

GOOD = {"weather": "rainy", "timeofday": "night", "scene": "highway"}


def _labels(count: int = 90) -> dict[str, dict[str, str]]:
    return {f"r{i:03d}-a": {f: names[i % len(names)] for f, names in st.SCORED.items()} for i in range(count)}


def _said(labels) -> dict[str, str]:
    return {n: json.dumps(t) for n, t in labels.items()}


def test_only_one_json_object_of_the_schema_is_valid():
    assert st.parse(json.dumps(GOOD)) == GOOD and st.parse(f" {json.dumps(GOOD)}\n") == GOOD
    assert st.parse(json.dumps(GOOD | {"weather": st.UNKNOWN})) is not None
    twice = json.dumps(GOOD)[:-1] + ', "scene": "tunnel"}'
    for bad in ("", "[]", "null", "rainy", f"```json\n{json.dumps(GOOD)}\n```", f"Sure: {json.dumps(GOOD)}", json.dumps(GOOD)[:-1], twice,
                json.dumps(GOOD | {"weather": "hail"}), json.dumps(GOOD | {"weather": ["rainy"]}), json.dumps(GOOD | {"risk": "high"}),
                json.dumps({"weather": "rainy", "scene": "tunnel"})):  # fmt: skip
        assert st.parse(bad) is None, bad


def test_schema_and_parser_agree():
    from jsonschema import Draft202012Validator

    check = Draft202012Validator(st.SCHEMA)
    for tags in (GOOD, GOOD | {"scene": st.UNKNOWN}, GOOD | {"scene": "sea"}, GOOD | {"more": 1}, {"scene": "tunnel"}):
        assert check.is_valid(tags) == (st.parse(json.dumps(tags)) is not None)


def test_choice_is_balanced_with_one_picture_per_recording():
    rng = np.random.default_rng(1)
    share = {"weather": [0.8, 0.05, 0.05, 0.05, 0.05], "timeofday": [0.6, 0.1, 0.3], "scene": [0.7, 0.2, 0.1]}
    labels = {f"r{i // 2}-{i}": {f: str(rng.choice(st.SCORED[f], p=share[f])) for f in share} for i in range(4000)}
    labels["foggy-1"], labels["odd-1"] = GOOD | {"weather": "foggy"}, GOOD | {"scene": "undefined"}
    chosen = st.choose(labels, 300)
    assert chosen == st.choose(dict(reversed(labels.items())), 300) != st.choose(labels, 300, seed=1)
    assert len({n.split("-")[0] for n in chosen}) == 300 and not {"foggy-1", "odd-1"} & set(chosen)
    for field, classes in st.SCORED.items():
        counts = [sum(labels[n][field] == c for n in chosen) for c in classes]
        assert min(counts) >= 0.8 * 300 / len(classes), (field, counts)
    with pytest.raises(ValueError, match="recordings"):
        st.choose(labels, 3000)


def test_every_class_counts_the_same():
    truth = np.array(["a"] * 9 + ["b"])
    assert st.balanced_accuracy(truth, (truth == "a").astype(float)) == 0.5
    assert st.balanced_accuracy(truth, (truth == "a").astype(float), np.r_[np.ones(9), 0]) == 1  # b was not drawn


def test_a_perfect_model_and_a_blind_one():
    labels = _labels()
    constant = dict.fromkeys(labels, json.dumps({f: names[0] for f, names in st.SCORED.items()}))
    r = st.evaluate(labels, _said(labels), constant)
    assert r["balanced_accuracy"] == 1 and r["valid_json"] == 1 and r["recordings"] == 90
    assert r["attributes"]["weather"]["gain_points"] == pytest.approx(80) and r["attributes"]["scene"]["blind"] == pytest.approx(1 / 3)
    assert r["attributes"]["weather"]["confusion"]["rainy"] == {"rainy": 18} and st.usable_tags(r) == list(st.SCORED)
    assert st.evaluate(labels, constant, constant)["gain_points"] == pytest.approx(0)


def test_unknown_for_the_black_picture_does_not_help():
    """A model that always says the same and unknown for black must not look as if it saw something."""
    labels = _labels()
    constant = dict.fromkeys(labels, json.dumps({f: names[0] for f, names in st.SCORED.items()}))
    unknown = dict.fromkeys(labels, json.dumps(dict.fromkeys(st.ANSWERS, st.UNKNOWN)))
    r = st.evaluate(labels, constant, unknown)
    assert r["attributes"]["scene"]["blind"] == 0 and r["gain_points"] == pytest.approx(0)
    assert st.evaluate(labels, unknown, unknown)["attributes"]["weather"]["unknown"] == 1


def test_invalid_answers_are_wrong_and_counted():
    labels = _labels()
    answers = _said(labels) | {"r000-a": "It rains."}
    r = st.evaluate(labels, answers, _said(labels))
    assert r["valid_json"] == pytest.approx(89 / 90) and r["attributes"]["weather"]["confusion"]["clear"]["invalid"] == 1
    assert r["attributes"]["weather"]["balanced_accuracy"] < 1


def test_the_interval_draws_whole_recordings():
    labels = {f"r{i // 30}-{i}": t for i, t in enumerate(_labels(90).values())}
    constant = json.dumps({f: names[0] for f, names in st.SCORED.items()})
    answers = {n: json.dumps(labels[n]) if n.startswith("r0-") else constant for n in labels}
    r = st.evaluate(labels, answers, dict.fromkeys(labels, constant))
    low, high = r["attributes"]["weather"]["gain_ci95"]
    assert r["recordings"] == 3 and low == pytest.approx(0) and high > 50  # one recording holds all that is right


def test_inputs_must_fit():
    labels = _labels()
    with pytest.raises(ValueError, match="not the same"):
        st.evaluate(labels, _said(labels), {})
    odd = labels | {"x-1": GOOD | {"weather": "foggy"}}
    with pytest.raises(ValueError, match="foggy"):
        st.evaluate(odd, _said(odd), _said(odd))


def test_the_rule():
    good = {"pictures": 500, "gain_points": 20.0, "valid_json": 1.0, "valid_json_blind": 1.0}
    assert st.failures(good, 7.5) == []
    for worse in ({"pictures": 499}, {"gain_points": 19.9}, {"gain_points": float("nan")}, {"valid_json": 0.999}, {"valid_json_blind": 0.0}):
        assert len(st.failures(good | worse, 7.5)) == 1, worse
    assert len(st.failures(good, 7.51)) == 1 and len(st.failures(good, float("nan"))) == 1
