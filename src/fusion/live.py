"""One drive, live: camera boxes, LiDAR boxes and the motion of the vehicle in, tracked objects with their risk out.

The three kinds of messages come over a network and overtake each other, but the tracker needs them in the order in which
the sensors measured. ``LiveFusion`` therefore holds a measurement until all three kinds have come at least that far, or
until the vehicle state is ``delay_s`` ahead of it. Messages of one kind are expected in their order: one that comes after a later one
of its kind may be too late. What is too late is dropped and counted.

Frames: LiDAR boxes and the camera pose are in the ego frame, ``VehicleState`` and the result in one fixed frame (odom
or map). All times are sensor times in seconds.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import logging
import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from src.common.types import CoordinateFrame, Detection, FusedTrack
from src.fusion.calibration.camera import Camera, check_pose
from src.fusion.confirm import CameraCheck, confirm
from src.fusion.ekf.filter import wrap
from src.fusion.risk.assessment import EgoState, Risk, RiskConfig, assess_risk
from src.fusion.tracker import Detection3D, FusionConfig, FusionTracker

_FIXED = {CoordinateFrame.ODOM, CoordinateFrame.MAP}
_LIDAR, _CAMERA = "lidar", "camera"  # at the same moment the LiDAR goes first, because only it starts an object
_RANK = {_LIDAR: 0, _CAMERA: 1}
_VEHICLE = "vehicle"
SOURCES = (_LIDAR, _CAMERA, _VEHICLE)
_MAX_STATES = 1000  # kept while no measurement comes; 10 s at 100 Hz
_TURN_OVER_S = 0.3
_MAX_WAITING = 200  # measurements
_RESTART_AFTER = 3  # vehicle states
_SAME_MOMENT_S = 0.06  # a picture this near to a scan shows the same scene; both sensors run at 10 Hz
REASONS = ("late", "duplicate", "no_state", "wrong_time", "failed")  # why a message was not used

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class VehicleState:
    """``pose``: 4x4, ego frame to the fixed frame. ``velocity``: (vx, vy) [m/s] along the axes of the fixed frame."""

    timestamp: float
    pose: np.ndarray
    velocity: np.ndarray
    coordinate_frame: CoordinateFrame = CoordinateFrame.ODOM

    def __post_init__(self) -> None:
        object.__setattr__(self, "pose", check_pose("pose", self.pose))
        velocity = np.asarray(self.velocity, dtype=float)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError(f"velocity must be two finite numbers, got {self.velocity!r}")
        object.__setattr__(self, "velocity", velocity)
        if not math.isfinite(self.timestamp):
            raise ValueError("timestamp is not finite")
        if self.coordinate_frame not in _FIXED:
            raise ValueError(f"the vehicle state must be in odom or map, got {self.coordinate_frame!r}")

    @property
    def heading(self) -> float:
        return math.atan2(self.pose[1, 0], self.pose[0, 0])


@dataclass(frozen=True, eq=False)
class Scene:
    """Everything around the vehicle at one moment. ``risks`` has one entry per track, in the same order."""

    timestamp: float
    sensor: str
    tracks: list[FusedTrack]
    risks: list[Risk]
    coordinate_frame: CoordinateFrame


@dataclass
class LiveConfig:
    delay_s: float = 0.15  # longest wait; must be longer than the slowest kind lags behind, plus one vehicle state
    max_state_gap_s: float = 0.25  # between the two vehicle states around a measurement
    max_jump_s: float = 2.0  # a time further than this from the newest vehicle state is a wrong clock
    silent_s: float = 1.0  # a source this far behind the others has failed
    fusion: FusionConfig = field(default_factory=FusionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    check: CameraCheck | None = None  # None: every LiDAR object is believed

    def __post_init__(self) -> None:
        for name in ("delay_s", "max_state_gap_s", "max_jump_s", "silent_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if self.silent_s >= self.max_jump_s:  # what is further away than max_jump_s is not looked at any more
            raise ValueError("silent_s must be shorter than max_jump_s")


class LiveFusion:
    """The vehicle states are the clock of the drive. A camera or LiDAR time far away from it is a wrong clock and is not
    used. If ``_RESTART_AFTER`` states in a row are far away, the drive itself has jumped (it is played again, or it was
    silent for long): everything starts anew. Names of objects are never used twice."""

    def __init__(self, camera: Camera, frame: CoordinateFrame, config: LiveConfig | None = None) -> None:
        self.camera, self.frame, self.config = camera, frame, config or LiveConfig()
        self.dropped: Counter[str] = Counter()  # by reason, see REASONS
        self.unchecked = 0  # scans judged without a picture of the same moment, although ``check`` is on
        self._arrival = itertools.count()
        self._tracker = FusionTracker(self.config.fusion, frame)
        self._start()

    def _start(self) -> None:
        self._tracker = FusionTracker(self.config.fusion, self.frame, first_id=self._tracker.next_id)
        self._states: list[VehicleState] = []
        self._jumped: list[VehicleState] = []
        self._headings: deque[tuple[float, float]] = deque()  # time and heading at the last measurements
        self._waiting: list[tuple[float, int, int, Sequence]] = []  # heap: time, rank of the sensor, arrival, objects
        self._newest: dict[int, float] = {}  # newest time by rank of the sensor
        self._heard: dict[str, float] = {}  # newest time by source
        self._picture: tuple[float, Sequence[Detection]] | None = None  # the last one used
        self._first = math.inf
        self._done = (-math.inf, 0)  # time and rank of the last measurement that left the heap

    def add_state(self, state: VehicleState) -> list[Scene]:
        if state.coordinate_frame != self.frame:
            raise ValueError(f"this drive is in {self.frame}, the vehicle state in {state.coordinate_frame}")
        if self._states and self._far(state.timestamp):
            # they must go on in time: one wrong message that is sent three times is no jump
            if self._jumped and not 0 < state.timestamp - self._jumped[-1].timestamp <= self.config.max_jump_s:
                self._jumped = []
            self._jumped.append(state)
            if len(self._jumped) < _RESTART_AFTER:
                self.dropped["wrong_time"] += 1
                return []
            states = self._jumped
            scenes = self.flush()
            self._start()
            return scenes + [scene for s in states for scene in self.add_state(s)]
        self._jumped = []
        self._hear(_VEHICLE, state.timestamp)
        times = [s.timestamp for s in self._states]
        i = bisect.bisect_left(times, state.timestamp)
        if i < len(times) and times[i] == state.timestamp:
            return []  # sent twice
        self._states.insert(i, state)
        if not times:  # the clock is known now: look again at what came before it
            waiting, self._waiting, self._newest = self._waiting, [], {}
            for timestamp, rank, _, objects in sorted(waiting, key=lambda w: w[:3]):
                self._keep(rank, timestamp, objects)
        return self._release()

    def silent(self) -> frozenset[str]:
        """The sources that have stopped, never started or only send unusable data, while others go on. Without the LiDAR no new
        object is found."""
        if not self._heard:
            return frozenset()
        now = max(self._heard.values())
        return frozenset(s for s in SOURCES if now - self._heard.get(s, self._first) > self.config.silent_s)

    def _hear(self, source: str, timestamp: float) -> None:
        self._first = min(self._first, timestamp)
        self._heard[source] = max(timestamp, self._heard.get(source, -math.inf))

    def add_lidar(self, timestamp: float, objects: Sequence[Detection3D]) -> list[Scene]:
        return self._add(_LIDAR, timestamp, objects)

    def add_camera(self, timestamp: float, boxes: Sequence[Detection]) -> list[Scene]:
        return self._add(_CAMERA, timestamp, boxes)

    def flush(self) -> list[Scene]:
        """Use what still waits. Nothing more may come after this."""
        return self._release(math.inf)

    def _far(self, timestamp: float) -> bool:
        return abs(timestamp - self._states[-1].timestamp) > self.config.max_jump_s

    def _add(self, sensor: str, timestamp: float, objects: Sequence) -> list[Scene]:
        if not math.isfinite(timestamp):
            raise ValueError("timestamp is not finite")
        self._keep(_RANK[sensor], timestamp, objects)
        return self._release()

    def _keep(self, rank: int, timestamp: float, objects: Sequence) -> None:
        if self._states and self._far(timestamp):
            self.dropped["wrong_time"] += 1
            return
        if (timestamp, rank) == self._done or any(w[:2] == (timestamp, rank) for w in self._waiting):
            self.dropped["duplicate"] += 1  # used twice, one scan would count as two looks at an object
        elif (timestamp, rank) < self._done:
            self.dropped["late"] += 1
        else:
            if len(self._waiting) >= _MAX_WAITING:  # the vehicle state has stopped
                heapq.heappop(self._waiting)
                self.dropped["no_state"] += 1
            heapq.heappush(self._waiting, (timestamp, rank, next(self._arrival), objects))
            self._newest[rank] = max(timestamp, self._newest.get(rank, -math.inf))
            # Only now: a sensor whose results all come too late is as good as dead.
            self._hear(_LIDAR if rank == _RANK[_LIDAR] else _CAMERA, timestamp)

    def _release(self, until: float | None = None) -> list[Scene]:
        if until is None:
            if not self._states:
                return []
            clock = self._states[-1].timestamp
            everyone = min(clock, *self._newest.values()) if len(self._newest) == 2 else -math.inf
            until = max(everyone, clock - self.config.delay_s)
        scenes = []
        while self._waiting and self._waiting[0][0] <= until:
            timestamp, rank, _, objects = heapq.heappop(self._waiting)
            self._done = timestamp, rank
            state = self._state_at(timestamp)
            if state is None:
                self.dropped["no_state"] += 1
                continue
            try:
                scenes.append(self._use(rank, objects, state))
            except (ValueError, ArithmeticError):
                logger.exception("measurement at %s not used, tracking starts anew", timestamp)
                self.dropped["failed"] += 1
                # the tracker may be half updated
                self._tracker = FusionTracker(self.config.fusion, self.frame, first_id=self._tracker.next_id)
        # one state before the last measurement is enough to find the motion at any later time
        first = bisect.bisect_right([s.timestamp for s in self._states], self._done[0]) - 1
        del self._states[: max(first, len(self._states) - _MAX_STATES, 0)]
        return scenes

    def _use(self, rank: int, objects: Sequence, state: VehicleState) -> Scene:
        if rank == _RANK[_LIDAR]:
            if self.config.check is not None:
                picture = self._picture_at(state.timestamp)
                self.unchecked += picture is None
                objects = confirm(objects, picture, self.camera, self.config.check)
            sensor, tracks = _LIDAR, self._tracker.add_lidar(state.timestamp, objects, state.pose)
        else:
            self._picture = state.timestamp, objects
            sensor, tracks = _CAMERA, self._tracker.add_camera(state.timestamp, objects, self.camera, state.pose)
        ego = EgoState(state.pose[:2, 3], state.heading, state.velocity, self.frame, self._turn_rate(state))
        return Scene(state.timestamp, sensor, tracks, assess_risk(tracks, ego, self.config.risk), self.frame)

    def _picture_at(self, timestamp: float) -> Sequence[Detection] | None:
        """Camera boxes of the moment of a scan, or None. The picture of the same time is still waiting, the LiDAR goes first."""
        pictures = [(t, objects) for t, rank, _, objects in self._waiting if rank == _RANK[_CAMERA]]
        if self._picture is not None:
            pictures.append(self._picture)
        near = min(pictures, key=lambda p: abs(p[0] - timestamp), default=None)
        return near[1] if near is not None and abs(near[0] - timestamp) <= _SAME_MOMENT_S else None

    def _turn_rate(self, state: VehicleState) -> float:
        """[rad/s], over the last third of a second or a little more; 0 while that is not known."""
        now = state.timestamp
        self._headings.append((now, state.heading))
        while len(self._headings) > 2 and now - self._headings[1][0] >= _TURN_OVER_S:
            self._headings.popleft()
        then, heading = self._headings[0]
        if not _TURN_OVER_S <= now - then <= self.config.max_jump_s:
            return 0.0
        return wrap(state.heading - heading) / (now - then)

    def _state_at(self, timestamp: float) -> VehicleState | None:
        """The vehicle state at a moment between two known ones, or None."""
        times = [s.timestamp for s in self._states]
        i = bisect.bisect_left(times, timestamp)
        if i < len(times) and times[i] == timestamp:
            return self._states[i]
        if i in (0, len(times)) or times[i] - times[i - 1] > self.config.max_state_gap_s:
            return None
        a, b = self._states[i - 1], self._states[i]
        share = (timestamp - a.timestamp) / (b.timestamp - a.timestamp)
        pose = np.eye(4)
        pose[:3, 3] = (1 - share) * a.pose[:3, 3] + share * b.pose[:3, 3]
        turn = Rotation.from_matrix(a.pose[:3, :3].T @ b.pose[:3, :3]).as_rotvec()
        pose[:3, :3] = a.pose[:3, :3] @ Rotation.from_rotvec(share * turn).as_matrix()
        return VehicleState(timestamp, pose, (1 - share) * a.velocity + share * b.velocity, self.frame)
