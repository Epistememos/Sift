"""Split a recording into phases, at the changes of the columns named by the user, shared freezes and pauses."""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from sift.breaks import find_frozen_rows, find_pauses
from sift.columns import Change, Column, find_changes
from sift.levels import count_rows, shortest_rows
from sift.shared import SharedFreeze


@dataclass(frozen=True)
class PhaseLimits:
    min_frozen: int = 2  # measurements, before a freeze is cut out
    pause_seconds: float = 1  # a pause must last this long, and this many usual steps
    pause_steps: float = 100
    still_seconds: float = 0.25  # how long a measurement must hold still before a change, to see where it begins
    max_move: float = 0.25  # longest move to a new level, as a share of the time at the old one


@dataclass(frozen=True)
class Phase:
    first_row: int
    last_row: int
    reason: str  # why it starts here: recording_start, change, freeze, freeze_end or pause
    changes: tuple[Change, ...] = ()  # of the named columns, at its start

    @property
    def is_frozen(self) -> bool:
        return self.reason == "freeze"


def split_phases(
    time_ns: np.ndarray,
    freezes: tuple[SharedFreeze, ...] = (),
    columns: tuple[Column, ...] = (),
    limits: PhaseLimits = PhaseLimits(),
) -> tuple[Phase, ...]:
    """Split a recording where a named column changes, where everything freezes, and where its times pause."""
    frozen = find_frozen_rows(freezes, time_ns.size, limits.min_frozen)
    breaks = find_breaks(time_ns, frozen, limits)
    min_rows = shortest_rows(time_ns)
    still_rows = max(min_rows, count_rows(time_ns, limits.still_seconds))
    rows = np.array(list(breaks), dtype=np.int64)
    changes = [c for column in columns for c in find_changes(column, rows, min_rows, still_rows, limits.max_move)]
    starts = group_changes(sorted(change for change in changes if not frozen[change.row]), list(breaks), min_rows)
    edges = sorted(breaks.keys() | starts.keys())
    return tuple(
        Phase(first, after - 1, breaks.get(first, "change"), tuple(starts.get(first, ())))
        for first, after in zip(edges, [*edges[1:], time_ns.size])
    )


def find_breaks(time_ns: np.ndarray, frozen: np.ndarray, limits: PhaseLimits) -> dict[int, str]:
    """Return the rows where a phase starts whatever the named columns do, in order, and why."""
    if not time_ns.size:
        return {}
    pauses = find_pauses(time_ns, limits.pause_seconds, limits.pause_steps).tolist()
    breaks = {0: "recording_start"} | {row: "pause" for row in pauses if not frozen[row]}
    flips = np.flatnonzero(np.diff(frozen, prepend=False)).tolist()
    return dict(sorted((breaks | {row: "freeze" if frozen[row] else "freeze_end" for row in flips}).items()))


def group_changes(changes: list[Change], breaks: list[int], min_rows: int) -> dict[int, list[Change]]:
    """Group the changes less than `min_rows` after the start of a phase with it. The others start a phase."""
    starts, start = {}, 0
    for change in changes:
        start = max(start, breaks[bisect_right(breaks, change.row) - 1])
        if change.row - start >= min_rows:
            start = change.row
        starts.setdefault(start, []).append(change)
    return starts
