"""Scene tags of a drive: what is asked, how it is stored, and which frames go to the label queue."""

import pandas as pd
import pytest

from src.platform.labeling import drive_tags as dt
from src.platform.monitoring.log_monitor_service import LocalObjectStore

CFG = dt.RareConfig({"timeofday": ("night", "dawn/dusk"), "weather": ("rainy",)}, min_consecutive=3, frames=10, random_share=0.5)


def logs(seq="0000", n=20, folder="a", at=1000.0, **over):
    return pd.DataFrame([{"object_uri": f"s3://apcl-raw/{folder}/{i * 7919 % 9973:x}/{seq}_{i:06d}.png", "sequence_id": seq, "frame_id": f"{i:06d}", "status": "ok",
                          "timestamp": at + i, "request_id": f"r/{folder}/{seq}/{i}"} | over for i in range(n)])


def tags(seq="0000", n=20, time="daytime", weather="clear"):
    return logs(seq, n).assign(weather=weather, timeofday=time, scene="city street", model="m", revision="r", prompt_hash="p")


def test_pictures_are_thinned_within_each_drive():
    rows = pd.concat([logs(n=12), logs("0001", 3), logs(n=12, folder="b", at=5000.0), logs("0002", object_uri=None), logs("0003", status="error")])
    asked = dt.to_ask(rows.sample(frac=1, random_state=1), 5)
    found = asked["object_uri"].str.extract(r"apcl-raw/(.)/.*/(\d+)_(\d+)\.png").agg(" ".join, axis=1)  # every picture has a folder of its own
    assert sorted(found) == [f"a 0000 {i:06d}" for i in (0, 5, 10)] + ["a 0001 000000"] + [f"b 0000 {i:06d}" for i in (0, 5, 10)]
    assert len(dt.to_ask(pd.concat([logs(n=4), logs(n=4)]), 1)) == 4  # a picture that was sent twice
    with pytest.raises(ValueError):
        dt.to_ask(rows, 0)


def test_tags_of_a_day_are_added_and_a_newer_answer_wins(tmp_path):
    store = LocalObjectStore(tmp_path)
    assert dt.load(store, "2026-12-30") is None
    dt.save(store, "2026-12-30", tags(n=4))
    assert dt.save(store, "2026-12-30", tags(n=2, time="unknown")) == "scene-tags/dt=2026-12-30/tags.parquet"
    kept = dt.load(store, "2026-12-30")
    assert list(kept.columns) == list(dt.COLUMNS) and kept["timeofday"].value_counts().to_dict() == {"daytime": 2, "unknown": 2}


def test_the_line_shows_what_the_model_does_not_know():
    text = dt.line(pd.concat([tags(n=6, weather="unknown"), tags("0001", 4, "night")]))
    assert "weather: unknown 60%, clear 40%" in text and "timeofday: daytime 60%, night 40%" in text and "hint of m from 10 pictures" in text


def test_half_of_the_frames_are_drawn_from_all_pictures():
    rows = pd.concat([tags(n=40), tags("0001", 40, "night")])
    frames = dt.nominate(rows, CFG, seed=1)
    drawn = [f for f in frames if dt.RANDOM in f.signals]
    rare = [f for f in frames if f not in drawn]
    assert (len(drawn), len(rare)) == (5, 5) and {f.sequence_id for f in rare} == {"0001"} and all(f.signals == {"scene_night": 1.0} for f in rare)
    assert len({(f.sequence_id, f.frame_id) for f in frames}) == 10
    assert frames == dt.nominate(rows.sample(frac=1, random_state=3), CFG, seed=1) != dt.nominate(rows, CFG, seed=2)
    # The control group does not depend on what the model said
    other = dt.nominate(pd.concat([tags(n=40, time="night"), tags("0001", 40)]), CFG, seed=1)
    assert [f for f in other if dt.RANDOM in f.signals] == drawn


def test_few_rare_scenes_do_not_make_the_control_group_larger():
    frames = dt.nominate(pd.concat([tags(n=200), tags("0001", 3, "night")]), CFG, seed=1)
    assert sum(dt.RANDOM in f.signals for f in frames) == 5 and len(frames) <= 8


def test_a_short_drive_has_both_groups():
    frames = dt.nominate(tags(n=6, time="night"), CFG, seed=1)
    assert sum(dt.RANDOM in f.signals for f in frames) == 3 and len(frames) == 6


def test_rare_answers_take_turns():
    rows = pd.concat([tags(n=300, time="night"), tags("0001", 30, weather="rainy")])
    found = [next(iter(f.signals)) for f in dt.nominate(rows, CFG, seed=1)]
    assert abs(found.count("scene_night") - found.count("scene_rainy")) <= 1


def test_one_odd_answer_and_unknown_are_not_rare():
    rows = tags(n=20)
    rows.loc[[4, 5, 9], "timeofday"] = "night"
    assert dt.nominate(rows, CFG, 1) == [] and dt.nominate(tags(time="unknown", weather="unknown"), CFG, 1) == []
    two = pd.concat([tags(n=2, time="night"), tags("0001", 2, "night")])  # in a row only when the drives are mixed up
    assert dt.nominate(two, CFG, 1) == []
    with pytest.raises(ValueError, match="twice"):
        dt.nominate(pd.concat([rows, rows]), CFG, 1)


@pytest.mark.parametrize("wrong", [{"rare": {"timeofday": ("unknown",)}}, {"rare": {"colour": ("red",)}}, {"rare": {}}, {"random_share": 0.0},
                                   {"random_share": 1.0}, {"random_share": 0.99}, {"frames": 1}, {"min_consecutive": 0}])
def test_settings_that_make_no_sense(wrong):
    good = {"rare": {"timeofday": ("night",)}, "min_consecutive": 3, "frames": 10, "random_share": 0.5}
    with pytest.raises(ValueError):
        dt.RareConfig(**good | wrong)


def test_the_settings_of_the_repo_keep_a_control_group():
    from scripts.select_hard_cases import RARE_SCENES

    cfg = dt.RareConfig.load(RARE_SCENES)
    assert cfg.random_frames >= 0.2 * cfg.frames and "night" in cfg.rare["timeofday"]
