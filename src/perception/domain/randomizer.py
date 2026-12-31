"""Domain randomization for training pictures from CARLA: weather, light, traffic, and the noise of a camera.

Everything about a drive follows from the settings (configs/training/sim_to_real.yaml), their seed and its number, so a plan can be made
again on any computer. The plain drives and the randomized ones have the same maps and the same places; only the look differs.
Nothing here needs CARLA: scripts/record_carla_drives.py drives the simulator, ``set_weather`` takes its module as an argument.

``check_apart`` keeps the training away from the scenarios of the gate (configs/carla/scenarios): a model must not learn their streets or
the very persons and vehicles that decide there.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.platform.simulation.scenario import Scenario

WEATHER = frozenset({  # the attributes of carla.WeatherParameters in 0.9.16
    "cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle", "sun_altitude_angle", "fog_density",
    "fog_distance", "fog_falloff", "wetness", "scattering_intensity", "mie_scattering_scale", "rayleigh_scattering_scale", "dust_storm"})
Arm = Literal["plain", "randomized"]
Share = Annotated[float, Field(ge=0, le=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _bounds(value: tuple[float, float]) -> tuple[float, float]:
    if not value[0] <= value[1]:
        raise ValueError(f"{value}: the lower bound comes first")
    return value


class Sometimes(_Strict):
    """In this share of the drives these values are drawn from other bounds, e.g. rain or night."""

    share: Share
    weather: dict[str, tuple[float, float]]


class Traffic(_Strict):
    vehicles: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
    walkers: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]


class Noise(_Strict):
    """Bounds of what a camera does to a picture. Gain, gamma and warmth stay the same for a drive, the rest changes with every picture."""

    gain: tuple[float, float]
    gamma: tuple[float, float]
    warmth: tuple[float, float]  # added to the gain of red and taken from that of blue
    blur_px: tuple[float, float]  # sigma
    noise: tuple[float, float]  # sigma, in steps of the 0..255 range
    jpeg_quality: tuple[int, int]

    @model_validator(mode="after")
    def _possible(self) -> Noise:
        for bounds in (self.gain, self.gamma, self.warmth, self.blur_px, self.noise, self.jpeg_quality):
            _bounds(bounds)
        if min(self.gain[0], self.gamma[0]) <= 0 or min(self.blur_px[0], self.noise[0]) < 0 or not 1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100:
            raise ValueError("gain and gamma are above 0, blur and noise not below 0, JPEG quality is 1 to 100")
        return self


class Randomized(_Strict):
    weather: dict[str, tuple[float, float]]
    sometimes: dict[str, Sometimes]
    traffic: Traffic
    noise: Noise


class Plain(_Strict):
    weather: dict[str, float]
    vehicles: Annotated[int, Field(ge=0)]
    walkers: Annotated[int, Field(ge=0)]
    jpeg_quality: Annotated[int, Field(ge=1, le=100)]


class Recording(_Strict):
    maps: Annotated[list[str], Field(min_length=1)]
    drives_per_map: Annotated[int, Field(gt=0)]
    pictures_per_drive: Annotated[int, Field(gt=0)]
    seed: int
    plain: Plain
    randomized: Randomized

    @model_validator(mode="after")
    def _known_weather(self) -> Recording:
        if set(self.plain.weather) != WEATHER:  # CARLA takes 0 for a missing one, also where the clear noon has another value
            raise ValueError(f"plain.weather must name every value once, wrong: {sorted(set(self.plain.weather) ^ WEATHER)}")
        for values in (self.randomized.weather, *(s.weather for s in self.randomized.sometimes.values())):
            if unknown := set(values) - WEATHER:
                raise ValueError(f"unknown weather {sorted(unknown)}")
            for bounds in values.values():
                _bounds(bounds)
        for bounds in (self.randomized.traffic.vehicles, self.randomized.traffic.walkers):
            _bounds(bounds)
        if len({plain_name(m) for m in self.maps}) != len(self.maps):
            raise ValueError("a map is named twice")
        return self

    @classmethod
    def load(cls, path: Path) -> Recording:
        return cls.model_validate(yaml.safe_load(Path(path).read_text())["recording"])


class Drive(_Strict):
    """One recording, all of it for the training."""

    name: str
    arm: Arm
    number: int
    map: str
    place_seed: int  # where everybody starts; the same for both arms
    weather: dict[str, float]
    vehicles: int
    walkers: int

    @property
    def dark(self) -> bool:
        return self.weather["sun_altitude_angle"] < 0


class DomainRandomizer:
    def __init__(self, settings: Recording) -> None:
        self.settings = settings

    def plan(self, arm: Arm) -> list[Drive]:
        s = self.settings
        return [self._drive(arm, number, s.maps[number % len(s.maps)]) for number in range(len(s.maps) * s.drives_per_map)]

    def _drive(self, arm: Arm, number: int, map_name: str) -> Drive:
        s = self.settings
        place = int(np.random.default_rng([s.seed, number, 0]).integers(2**31))
        weather, vehicles, walkers = dict(s.plain.weather), s.plain.vehicles, s.plain.walkers
        if arm == "randomized":
            rng = np.random.default_rng([s.seed, number, 1])
            weather |= _draw(rng, s.randomized.weather)
            for _, group in sorted(s.randomized.sometimes.items()):
                chance, values = rng.random(), _draw(rng, group.weather)  # always drawn, so that a share changes only its own drives
                if chance < group.share:
                    weather |= values
            vehicles, walkers = (int(rng.integers(low, high + 1)) for low, high in (s.randomized.traffic.vehicles, s.randomized.traffic.walkers))
        return Drive(name=f"{arm}_{plain_name(map_name)}_{number:03d}", arm=arm, number=number, map=map_name, place_seed=place,
                     weather=weather, vehicles=vehicles, walkers=walkers)

    def jpeg(self, picture: np.ndarray, drive: Drive, index: int) -> bytes:
        """The picture number ``index`` of a drive (BGR, 8 bit) as the training gets it."""
        if drive.arm == "plain":
            return _encode(picture, self.settings.plain.jpeg_quality)
        n = self.settings.randomized.noise
        camera = np.random.default_rng([self.settings.seed, drive.number, 2])
        gain, gamma, warmth = (camera.uniform(*b) for b in (n.gain, n.gamma, n.warmth))
        now = np.random.default_rng([self.settings.seed, drive.number, 3, index])
        light = picture.astype(np.float32) * np.array([gain - warmth, gain, gain + warmth], np.float32)
        if (sigma := now.uniform(*n.blur_px)) > 0.1:  # less changes nothing
            light = cv2.GaussianBlur(light, (0, 0), sigma)
        light += now.normal(0, now.uniform(*n.noise), light.shape).astype(np.float32)
        seen = 255 * (np.clip(light, 0, 255) / 255) ** gamma
        return _encode(np.rint(seen).astype(np.uint8), int(now.integers(n.jpeg_quality[0], n.jpeg_quality[1] + 1)))


def _draw(rng: np.random.Generator, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    return {name: round(float(rng.uniform(*bounds[name])), 3) for name in sorted(bounds)}


def _encode(picture: np.ndarray, quality: int) -> bytes:
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("the picture cannot be written as JPEG")
    return data.tobytes()


def set_weather(carla: Any, world: Any, drive: Drive) -> None:
    world.set_weather(carla.WeatherParameters(**drive.weather))


def plain_name(map_name: str) -> str:
    """Town04_Opt and /Game/Carla/Maps/Town04 are the same streets."""
    return map_name.rsplit("/", 1)[-1].removesuffix("_Opt")


def gate_scenarios(folder: Path) -> list[Scenario]:
    files = sorted(Path(folder).glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"no scenarios of the gate in {folder}: nothing to keep apart from")
    return [Scenario.load(f) for f in files]


def gate_blueprints(scenarios: Iterable[Scenario]) -> set[str]:
    return {m.blueprint for s in scenarios for m in (s.ego, *s.actors.values())}


def check_apart(scenarios: Iterable[Scenario], maps: Iterable[str], blueprints: Iterable[str] = (), names: Iterable[str] = ()) -> None:
    """Raises when the training shares a map, a person or vehicle, or the name of a recording with the scenarios of the gate."""
    scenarios = list(scenarios)
    shared = {plain_name(m) for m in maps} & {plain_name(s.map) for s in scenarios}
    shared |= set(blueprints) & gate_blueprints(scenarios)
    shared |= set(names) & {s.name for s in scenarios}
    if shared:
        raise ValueError(f"also in the scenarios of the gate: {sorted(shared)}")
