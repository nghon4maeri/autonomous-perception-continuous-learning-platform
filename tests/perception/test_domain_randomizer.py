"""src/perception/domain/randomizer.py and configs/training/sim_to_real.yaml, without a CARLA server."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from src.perception.domain import randomizer as dr

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/training/sim_to_real.yaml"
GATE = dr.gate_scenarios(ROOT / "configs/carla/scenarios")
RAW = yaml.safe_load(SETTINGS.read_text())["recording"]


@pytest.fixture
def settings():
    return dr.Recording.load(SETTINGS)


def changed(**randomized):
    return dr.Recording.model_validate(RAW | {"randomized": RAW["randomized"] | randomized})


def test_the_same_seed_gives_the_same_plan_and_another_seed_another_one(settings):
    plan = dr.DomainRandomizer(settings).plan("randomized")
    assert plan == dr.DomainRandomizer(settings).plan("randomized")
    other = dr.DomainRandomizer(settings.model_copy(update={"seed": 7})).plan("randomized")
    assert all(a.weather != b.weather and a.place_seed != b.place_seed for a, b in zip(plan, other, strict=True))


def test_arms_differ_in_the_look_only(settings):
    plain, randomized = (dr.DomainRandomizer(settings).plan(arm) for arm in ("plain", "randomized"))
    assert len(plain) == len(randomized) == 80
    assert [(d.map, d.place_seed) for d in plain] == [(d.map, d.place_seed) for d in randomized]
    assert len({str(d.weather) for d in plain}) == 1 and len({str(d.weather) for d in randomized}) == 80
    assert len({d.place_seed for d in plain}) == 80
    traffic = settings.randomized.traffic
    assert settings.plain.vehicles == sum(traffic.vehicles) / 2 and settings.plain.walkers == sum(traffic.walkers) / 2


def test_every_value_is_inside_its_bounds_and_each_kind_of_weather_occurs(settings):
    plan = dr.DomainRandomizer(settings).plan("randomized")
    r = settings.randomized
    for d in plan:
        assert set(d.weather) == dr.WEATHER
        assert r.traffic.vehicles[0] <= d.vehicles <= r.traffic.vehicles[1] and r.traffic.walkers[0] <= d.walkers <= r.traffic.walkers[1]
        assert d.dark == (d.weather["sun_altitude_angle"] <= -5) and (d.dark or d.weather["sun_altitude_angle"] >= 5)
        assert (d.weather["precipitation"] == 0) == (d.weather["wetness"] == 0)
        assert d.weather["precipitation"] == 0 or d.weather["cloudiness"] >= 60
    for share in (np.mean([d.dark for d in plan]), np.mean([d.weather["precipitation"] > 0 for d in plan])):
        assert 0.15 < share < 0.45


def test_a_share_changes_only_the_drives_that_it_adds():
    night = RAW["randomized"]["sometimes"]
    none, all_ = (dr.DomainRandomizer(changed(sometimes=night | {"fog": night["fog"] | {"share": s}})).plan("randomized") for s in (0, 1))
    for a, b in zip(none, all_, strict=True):
        assert {k for k in a.weather if a.weather[k] != b.weather[k]} == {"fog_density", "fog_distance"}
        assert (a.vehicles, a.walkers) == (b.vehicles, b.walkers)


@pytest.mark.parametrize("wrong", [
    {"weather": {"cloudyness": [0, 1]}}, {"weather": {"cloudiness": [5, 1]}}, {"traffic": {"vehicles": [9, 3], "walkers": [1, 2]}},
    {"noise": RAW["randomized"]["noise"] | {"gain": [0, 1]}}, {"noise": RAW["randomized"]["noise"] | {"jpeg_quality": [50, 101]}},
    {"sometimes": {"rain": {"share": 1.2, "weather": {}}}},
])
def test_wrong_bounds_are_refused(wrong):
    with pytest.raises(ValidationError):
        changed(**wrong)


def test_plain_weather_must_name_every_value():
    weather = {k: v for k, v in RAW["plain"]["weather"].items() if k != "scattering_intensity"}
    with pytest.raises(ValidationError, match="scattering_intensity"):
        dr.Recording.model_validate(RAW | {"plain": RAW["plain"] | {"weather": weather}})


def test_plain_weather_is_the_clear_noon_of_the_simulator():
    carla = pytest.importorskip("carla")
    noon = carla.WeatherParameters.ClearNoon
    assert {name: pytest.approx(getattr(noon, name)) for name in dr.WEATHER} == RAW["plain"]["weather"]
    assert {n for n in dir(noon) if n[0].islower()} == dr.WEATHER


def test_noise_is_the_same_each_time_and_differs_between_pictures(settings):
    maker = dr.DomainRandomizer(settings)
    drive, other = maker.plan("randomized")[:2]
    picture = np.full((40, 60, 3), 120, np.uint8)
    picture[10:30, 20:40] = 200
    before = picture.copy()
    first = maker.jpeg(picture, drive, 0)
    assert first == dr.DomainRandomizer(settings).jpeg(picture, drive, 0) and (picture == before).all()
    assert len({first, maker.jpeg(picture, drive, 1), maker.jpeg(picture, other, 0)}) == 3
    assert cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR).shape == picture.shape


def test_plain_pictures_keep_their_look(settings):
    maker = dr.DomainRandomizer(settings)
    picture = np.full((40, 60, 3), 120, np.uint8)
    out = cv2.imdecode(np.frombuffer(maker.jpeg(picture, maker.plan("plain")[0], 0), np.uint8), cv2.IMREAD_COLOR)
    assert np.abs(out.astype(int) - 120).max() <= 1


def test_brighter_and_warmer_do_what_they_say():
    still = {"gain": [1, 1], "gamma": [1, 1], "warmth": [0, 0], "blur_px": [0, 0], "noise": [0, 0], "jpeg_quality": [95, 95]}
    picture = np.full((32, 32, 3), 100, np.uint8)

    def mean(**noise):
        maker = dr.DomainRandomizer(changed(noise=still | noise))
        return cv2.imdecode(np.frombuffer(maker.jpeg(picture, maker.plan("randomized")[0], 0), np.uint8), cv2.IMREAD_COLOR).mean((0, 1))

    assert mean() == pytest.approx([100] * 3, abs=1)
    assert mean(gain=[1.3, 1.3]) == pytest.approx([130] * 3, abs=1)
    blue, _, red = mean(warmth=[0.1, 0.1])
    assert blue == pytest.approx(90, abs=2) and red == pytest.approx(110, abs=2)
    assert mean(gamma=[1.25, 1.25])[0] < 95


def test_weather_goes_to_the_simulator_by_name(settings):
    carla, world = SimpleNamespace(WeatherParameters=lambda **values: values), SimpleNamespace()
    world.set_weather = lambda weather: setattr(world, "weather", weather)
    drive = dr.DomainRandomizer(settings).plan("randomized")[0]
    dr.set_weather(carla, world, drive)
    assert world.weather == drive.weather


def test_training_maps_are_not_those_of_the_gate(settings):
    assert len(GATE) == 9
    names = [d.name for arm in ("plain", "randomized") for d in dr.DomainRandomizer(settings).plan(arm)]
    dr.check_apart(GATE, settings.maps, names=names)
    for same in ("Town04", "Town05_Opt", "/Game/Carla/Maps/Town04_Opt"):
        with pytest.raises(ValueError, match="Town0[45]"):
            dr.check_apart(GATE, [*settings.maps, same])


def test_persons_vehicles_and_names_of_the_gate_are_refused():
    with pytest.raises(ValueError, match="walker.pedestrian.0001"):
        dr.check_apart(GATE, ["Town01"], ["walker.pedestrian.0001", "walker.pedestrian.0030"])
    with pytest.raises(ValueError, match="night"):
        dr.check_apart(GATE, ["Town01"], names=["night"])
    with pytest.raises(FileNotFoundError):
        dr.gate_scenarios(ROOT / "configs/training/no")
