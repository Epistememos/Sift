"""Read the commands and faults that NASA logged in its ADAPT files: the answer key of a real recording."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

EVENTS = {"UserCommand": "command", "FaultInject": "fault"}


@dataclass(frozen=True)
class Event:
    seconds: float  # since the first reading
    kind: str  # command or fault
    name: str  # such as EY141_CL, a relay
    value: str


def read_events(path: Path) -> list[Event]:
    """Return what was done to the system during a run, in time order."""
    lines = [line.split("\t") for line in path.read_text("utf-8").splitlines()]
    start = next(read_time(line[1]) for line in lines if line[0] == "AntagonistData")
    events = [
        Event((read_time(line[1]) - start).total_seconds(), EVENTS[line[0]], line[2], line[3])
        for line in lines
        if line[0] in EVENTS
    ]
    return sorted(events, key=lambda event: event.seconds)


def read_time(text: str) -> datetime:
    # The zone is the same all through a run.
    return datetime.strptime(text.split(" GMT")[0], "%Y-%m-%d %H:%M:%S.%f")
