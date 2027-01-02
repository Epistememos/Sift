"""Split a recording into phases. For now only shared freezes and pauses split it."""

from dataclasses import dataclass

import numpy as np

from sift.breaks import find_frozen_rows, find_pauses
from sift.shared import SharedFreeze


@dataclass(frozen=True)
class PhaseLimits:
    min_frozen: int = 2  # measurements, before a freeze is cut out
    pause_seconds: float = 1  # a pause must last this long, and this many usual steps
    pause_steps: float = 100


@dataclass(frozen=True)
class Phase:
    first_row: int
    last_row: int
    reason: str  # why it starts here: recording_start, freeze, freeze_end or pause

    @property
    def is_frozen(self) -> bool:
        return self.reason == "freeze"


def split_phases(
    time_ns: np.ndarray, freezes: tuple[SharedFreeze, ...] = (), limits: PhaseLimits = PhaseLimits()
) -> tuple[Phase, ...]:
    """Split a recording where everything freezes, and where its times pause."""
    breaks = find_breaks(time_ns, find_frozen_rows(freezes, time_ns.size, limits.min_frozen), limits)
    edges = [*breaks, time_ns.size]
    return tuple(Phase(first, after - 1, breaks[first]) for first, after in zip(edges, edges[1:]))


def find_breaks(time_ns: np.ndarray, frozen: np.ndarray, limits: PhaseLimits) -> dict[int, str]:
    """Return the rows where a phase starts whatever the channels do, in order, and why."""
    if not time_ns.size:
        return {}
    pauses = find_pauses(time_ns, limits.pause_seconds, limits.pause_steps).tolist()
    breaks = {0: "recording_start"} | {row: "pause" for row in pauses if not frozen[row]}
    flips = np.flatnonzero(np.diff(frozen, prepend=False)).tolist()
    return dict(sorted((breaks | {row: "freeze" if frozen[row] else "freeze_end" for row in flips}).items()))
