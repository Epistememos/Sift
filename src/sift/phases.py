"""Split a recording into phases, which start where the levels of several channels change together."""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from sift.breaks import find_frozen_rows, find_pauses, hide_frozen
from sift.levels import UNKNOWN
from sift.shared import SharedFreeze
from sift.stats import NS_PER_S

MIN_DISTINCT = 10  # with fewer values, such as on/off, two different signals can match exactly
MAX_MISMATCH = 1.2  # compared with what rounding explains
SAMPLE = 1_000  # readings compared first, to rule out most pairs quickly
PRECISION = 1e-6  # share of the range lost when a number is converted or saved


@dataclass(frozen=True)
class PhaseLimits:
    together_seconds: float = 0.5  # changes this close count as one, or this many rows if that is longer
    together_rows: int = 5
    min_share: float = 0.1  # of the channels with a say, how many must change together
    min_channels: int = 2
    min_frozen: int = 2  # measurements, before a freeze is cut out
    pause_seconds: float = 1  # a pause must last this long, and this many usual steps
    pause_steps: float = 100


@dataclass(frozen=True)
class Switch:
    """A change of level in one channel."""

    row: int  # first row at the new level
    channel: str


@dataclass(frozen=True)
class Phase:
    first_row: int
    last_row: int
    reason: str  # why it starts here: recording_start, change, freeze, freeze_end or pause
    started_by: tuple[Switch, ...] = ()  # only for a change

    @property
    def is_frozen(self) -> bool:
        return self.reason == "freeze"


@dataclass(frozen=True)
class Split:
    phases: tuple[Phase, ...]
    needed: int  # channels that had to change together, when none is frozen
    same_signal: dict[str, str]  # channel without a say of its own, and the one it repeats
    unused: tuple[Switch, ...]  # changes that started nothing


def split_phases(
    values: dict[str, np.ndarray],
    levels: dict[str, np.ndarray],
    time_ns: np.ndarray,
    min_rows: int,
    freezes: tuple[SharedFreeze, ...] = (),
    limits: PhaseLimits = PhaseLimits(),
) -> Split:
    """Split a recording. `levels` has the level at each row of the channels with a say."""
    same_signal = find_same_signals({name: values[name] for name in levels})
    frozen = find_frozen_rows(freezes, time_ns.size, limits.min_frozen)
    breaks = find_breaks(time_ns, frozen, limits)
    voters = {name: level for name, level in levels.items() if name not in same_signal}
    voters = hide_frozen(voters, values, freezes, frozen)

    # What changed during a pause has no known time, so it is left out.
    switches = [switch for switch in list_switches(voters) if switch.row not in breaks]
    groups = group_switches(switches, voters, time_ns, np.array([*breaks, time_ns.size]), limits)
    # A phase starts at the second change, in case the first is a lone one that came just before.
    starts = keep_apart({group[:2][-1].row: group for group in groups}, [*breaks, time_ns.size], min_rows)
    edges = sorted(breaks.keys() | starts.keys())
    phases = tuple(
        Phase(first, after - 1, breaks.get(first, "change"), starts.get(first, ()))
        for first, after in zip(edges, [*edges[1:], time_ns.size])
    )
    used = {switch for group in starts.values() for switch in group}
    unused = tuple(switch for switch in switches if switch not in used)
    return Split(phases, count_needed(len(voters), limits), same_signal, unused)


def find_breaks(time_ns: np.ndarray, frozen: np.ndarray, limits: PhaseLimits) -> dict[int, str]:
    """Return the rows where a phase starts whatever the channels do, in order, and why."""
    if not time_ns.size:
        return {}
    pauses = find_pauses(time_ns, limits.pause_seconds, limits.pause_steps).tolist()
    breaks = {0: "recording_start"} | {row: "pause" for row in pauses if not frozen[row]}
    flips = np.flatnonzero(np.diff(frozen, prepend=False)).tolist()
    return dict(sorted((breaks | {row: "freeze" if frozen[row] else "freeze_end" for row in flips}).items()))


def count_needed(channels: int, limits: PhaseLimits) -> int:
    """Return how many channels must change together."""
    # Rounded first, because 0.07 * 100 is slightly more than 7.
    return max(limits.min_channels, int(np.ceil(round(limits.min_share * channels, 6))))


def list_switches(levels: dict[str, np.ndarray]) -> list[Switch]:
    """Return every change of level, in time order. Becoming known or unknown is not a change."""
    switches = []
    for name, level in levels.items():
        rows = np.flatnonzero((level[1:] != level[:-1]) & (level[1:] != UNKNOWN) & (level[:-1] != UNKNOWN)) + 1
        switches += [Switch(row, name) for row in rows.tolist()]
    return sorted(switches, key=lambda switch: switch.row)


def group_switches(
    switches: list[Switch], levels: dict[str, np.ndarray], time_ns: np.ndarray, breaks: np.ndarray, limits: PhaseLimits
) -> list[tuple[Switch, ...]]:
    """Return the groups of changes that are close in time and have enough channels, each counted once."""
    rows = np.array([switch.row for switch in switches], dtype=np.int64)
    window_ns = round(limits.together_seconds * NS_PER_S)
    last_rows = np.maximum(
        np.searchsorted(time_ns, time_ns[rows] + window_ns, side="right") - 1, rows + limits.together_rows
    )
    # Changes on both sides of a break are never together.
    last_rows = np.minimum(last_rows, breaks[np.searchsorted(breaks, rows, side="right")] - 1).tolist()
    with_a_say = sum(((level[rows] != UNKNOWN).astype(int) for level in levels.values()), np.zeros(rows.size, int))
    groups, first = [], 0
    while first < len(switches):
        seen, after = set(), first
        while after < len(switches) and switches[after].row <= last_rows[first] and switches[after].channel not in seen:
            seen.add(switches[after].channel)
            after += 1
        if len(seen) >= count_needed(int(with_a_say[first]), limits):
            groups.append(tuple(switches[first:after]))
            first = after
        else:
            # Only the first one is given up: the others may belong to a later group.
            first += 1
    return groups


def keep_apart(
    groups: dict[int, tuple[Switch, ...]], breaks: list[int], min_rows: int
) -> dict[int, tuple[Switch, ...]]:
    """Return the groups that leave enough rows before and after them, by the row where they start a phase."""
    kept, previous = {}, 0
    for row, group in groups.items():
        after = bisect_right(breaks, row)
        previous = max(previous, breaks[after - 1])
        if row - previous >= min_rows and breaks[after] - row >= min_rows:
            kept[row] = group
            previous = row
    return kept


def find_same_signals(values: dict[str, np.ndarray]) -> dict[str, str]:
    """Return the channels that repeat an earlier one, for example in another unit."""
    steps = {name: smallest_step(channel) for name, channel in values.items()}
    first_ones, repeats = [], {}
    for name, step in steps.items():
        if step is None:
            continue
        match = next((n for n in first_ones if is_same_signal(values[n], values[name], steps[n], step)), None)
        if match is None:
            first_ones.append(name)
        else:
            repeats[name] = match
    return repeats


def smallest_step(values: np.ndarray) -> float | None:
    """Return the smallest difference between two values, or None if there are too few to compare signals."""
    distinct = np.unique(values[~np.isnan(values)])
    if distinct.size < MIN_DISTINCT:
        return None
    return float(np.diff(distinct).min())


def is_same_signal(a: np.ndarray, b: np.ndarray, step_a: float, step_b: float) -> bool:
    """Tell if `b` is `a` times a number plus another, apart from rounding."""
    both = ~(np.isnan(a) | np.isnan(b))
    a, b = a[both], b[both]
    every = a.size // SAMPLE + 1
    return a.size >= MIN_DISTINCT and all(fits(a[::n], b[::n], step_a, step_b) for n in dict.fromkeys((every, 1)))


def fits(a: np.ndarray, b: np.ndarray, step_a: float, step_b: float) -> bool:
    """Tell if a straight line turns `a` into `b`, apart from rounding."""
    a, b = a - a.mean(), b - b.mean()
    if not a.any() or not b.any():
        return False
    factor = (a @ b) / (a @ a)
    # Rounding to a step leaves an error of step / sqrt(12) on average.
    rounding = np.hypot(step_b, factor * step_a) / np.sqrt(12)
    mismatch = np.sqrt(np.mean((b - factor * a) ** 2))
    return bool(mismatch <= MAX_MISMATCH * np.hypot(rounding, PRECISION * np.ptp(b)))
