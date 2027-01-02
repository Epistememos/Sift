"""Find the levels of a channel: the separate values it stays at, such as off, half power and full power.

Two levels are separated by a gap: a range of values that the channel crosses but does not stay in.
"""

from dataclasses import dataclass

import numpy as np

from sift.stats import NS_PER_S

GRID = 200  # steps in which gaps are searched, between the lowest and the highest value
SELDOM = 0.1  # share of the readings that differ from the one before
UNKNOWN = -1  # level of the rows before the first reading


@dataclass(frozen=True)
class LevelLimits:
    min_seconds: float = 0.1  # a level held for less is ignored, such as a glitch
    min_rows: int = 3
    max_crossing: float = 0.25  # readings inside a gap, as a share of those on its less used side
    min_gap: float = 0.2  # width of a gap, as a share of the range it splits
    min_gap_noise: float = 20  # width of a gap, compared with the channel's usual step
    max_flicker: float = 0.05  # share of the rows that may be in levels held too briefly


@dataclass(frozen=True)
class Levels:
    gaps: tuple[tuple[float, float], ...] = ()  # end of one level and start of the next, lowest first
    by_row: np.ndarray | None = None  # level at each row, 0 is the lowest
    no_levels: str | None = None  # why the channel has none


def shortest_rows(time_ns: np.ndarray, limits: LevelLimits = LevelLimits()) -> int:
    """Convert the shortest time a level must last into rows."""
    return max(limits.min_rows, count_rows(time_ns, limits.min_seconds))


def count_rows(time_ns: np.ndarray, seconds: float) -> int:
    """Return how many rows usually cover this time, or 0 if the times do not tell."""
    step = np.median(np.diff(time_ns)) if time_ns.size > 1 else 0
    return int(np.ceil(seconds * NS_PER_S / step)) if step else 0


def find_levels(values: np.ndarray, min_rows: int, limits: LevelLimits = LevelLimits()) -> Levels:
    """Find the levels of a channel. `values` has one value per row, NaN where there is no reading."""
    rows = np.flatnonzero(~np.isnan(values))
    readings = values[rows]
    brief = int(np.ceil(min_rows * rows.size / values.size)) if values.size else 0
    if readings.size <= 2 * brief:
        return Levels(no_levels="too_few_readings")
    if readings.min() == readings.max():
        return Levels(no_levels="constant")
    gaps = find_gaps(ignore_extremes(readings, brief), limits)
    if not gaps:
        return Levels(no_levels="no_clear_gap")
    level = drop_brief(assign_levels(readings, gaps), rows, values.size, min_rows, limits.max_flicker)
    if level is None:
        return Levels(no_levels="flickers")
    level, gaps = drop_unused(level, gaps)
    if not gaps:
        return Levels(no_levels="no_clear_gap")
    by_row = np.full(values.size, UNKNOWN)
    by_row[rows[0] :] = np.repeat(level, np.diff(rows, append=values.size))
    return Levels(gaps, by_row)


def ignore_extremes(readings: np.ndarray, count: int) -> np.ndarray:
    """Limit the `count` highest and lowest readings to the next one, so a glitch does not set the range."""
    ordered = np.partition(readings, (count, readings.size - 1 - count))
    return np.clip(readings, ordered[count], ordered[readings.size - 1 - count])


def find_gaps(readings: np.ndarray, limits: LevelLimits) -> tuple[tuple[float, float], ...]:
    """Split the values at their widest gap, then do the same on each side."""
    min_width = limits.min_gap_noise * usual_step(readings)
    gaps, parts = [], [np.sort(readings)]
    while parts:
        part = parts.pop()
        gap = widest_gap(part, min_width, limits)
        if gap:
            gaps.append(gap)
            parts += [part[part <= gap[0]], part[part >= gap[1]]]
    return tuple(sorted(gaps))


def usual_step(readings: np.ndarray) -> float:
    """Return the median change between readings that differ, or 0 if the channel seldom moves."""
    low, high = readings.min(), readings.max()
    steps = np.abs(np.diff(readings))
    moves = steps[steps > 0]
    # Then its moves are changes of level, not noise.
    if moves.size <= SELDOM * steps.size or np.all((readings == low) | (readings == high)):
        return 0
    return float(np.median(moves))


def widest_gap(ordered: np.ndarray, min_width: float, limits: LevelLimits) -> tuple[float, float] | None:
    """Return the widest range that few readings fall in, compared with those on each side of it."""
    low, high = ordered[0], ordered[-1]
    min_width = max(min_width, limits.min_gap * (high - low))
    if high - low <= min_width:
        return None
    edges = np.linspace(low, high, GRID + 1)
    below = np.searchsorted(ordered, edges, side="right")[:, None]
    above = ordered.size - np.searchsorted(ordered, edges, side="left")[None, :]
    inside = ordered.size - below - above
    width = edges[None, :] - edges[:, None]
    fewest = np.minimum(below, above)
    allowed = (width >= min_width) & (inside <= limits.max_crossing * fewest)
    if not allowed.any():
        return None
    first, last = np.unravel_index(np.argmax(np.where(allowed, width, 0)), width.shape)
    return float(ordered[below[first, 0] - 1]), float(ordered[ordered.size - above[0, last]])


def assign_levels(readings: np.ndarray, gaps: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Return the level of each reading. Inside a gap, the level before it still holds."""
    lows, highs = np.array(gaps).T
    passed, reached = np.searchsorted(lows, readings, side="left"), np.searchsorted(highs, readings, side="right")
    in_level = passed == reached
    return reached[np.maximum.accumulate(np.where(in_level, np.arange(readings.size), 0))]


def drop_brief(
    level: np.ndarray, rows: np.ndarray, row_count: int, min_rows: int, max_flicker: float
) -> np.ndarray | None:
    """Replace levels held for too few rows by the one before. None if that happens too much to trust the rest."""
    starts = np.flatnonzero(np.diff(level, prepend=UNKNOWN))
    lengths = np.diff(rows[starts], append=row_count)
    brief = lengths < min_rows
    if lengths[brief].sum() > max_flicker * row_count:
        return None
    # At the start there is none before, so the first one that lasts is used.
    kept = np.maximum.accumulate(np.where(brief, np.argmin(brief), np.arange(starts.size)))
    return np.repeat(level[starts[kept]], np.diff(starts, append=level.size))


def drop_unused(
    level: np.ndarray, gaps: tuple[tuple[float, float], ...]
) -> tuple[np.ndarray, tuple[tuple[float, float], ...]]:
    """Number the levels again without those that were only held too briefly."""
    used = np.unique(level)
    merged = tuple((gaps[below][0], gaps[above - 1][1]) for below, above in zip(used, used[1:]))
    return np.searchsorted(used, level), merged
