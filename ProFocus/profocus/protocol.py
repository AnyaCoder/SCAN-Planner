"""Operations exchanged between the mission and the ROS adapter."""

from dataclasses import dataclass

from .search import Pose


@dataclass(frozen=True)
class Observe:
    pass


@dataclass(frozen=True)
class Candidates:
    task: str
    frames: list


@dataclass(frozen=True)
class Reachable:
    poses: list
    frontier: bool = False


@dataclass(frozen=True)
class Ask:
    detail: str
    prompt: str
    context: dict
    images: tuple = ()
    observation: object = None
    response_schema: dict = None


@dataclass(frozen=True)
class BatchAsk:
    detail: str
    requests: tuple


@dataclass(frozen=True)
class View:
    observation: object
    candidates: list


@dataclass(frozen=True)
class Action:
    kind: str
    detail: str
    target: Pose = None
    approval_required: bool = True
