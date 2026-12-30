"""Find dead, stuck and silent channels, with the evidence for each.

Rows count from 0 at the first line of data.
"""

from dataclasses import dataclass

import numpy as np

from sift.load import Cells
from sift.settings import Settings
from sift.stats import NS_PER_S, finite

LEVELS = (None, "suspected", "strongly_suspected")


@dataclass(frozen=True)
class Stretch:
    """Readings in a row with the same value, whether that is a problem or not."""

    first_row: int
    last_row: int
    duration_s: float
    value: float
    repeats: int
    score: float | None  # length compared with the channel's typical stretch
    lead: float | None  # length compared with the channel's longest other stretch
    level: str | None  # how strongly it is suspected of being stuck
    after_error: bool


@dataclass(frozen=True)
class Silence:
    """Many rows in a row without any valid reading."""

    first_row: int
    last_row: int
    duration_s: float  # from the last reading before to the first one after
    after_error: bool


@dataclass(frozen=True)
class Faults:
    flags: tuple[str, ...]
    longest: Stretch | None = None  # reported even when it is not a problem
    stuck: tuple[Stretch, ...] = ()
    silences: tuple[Silence, ...] = ()


def find_faults(time_ns: np.ndarray, cells: Cells, settings: Settings = Settings()) -> Faults:
    """Check one channel. `time_ns` holds the time of every row in the file."""
    rows = np.flatnonzero(~np.isnan(cells.values))
    if not rows.size:
        return Faults(("not_numeric" if cells.is_error.any() else "empty",))
    step_ns = float(np.median(np.diff(time_ns[rows]))) if rows.size > 1 else 0.0
    silences = find_silences(time_ns, rows, cells.is_error, step_ns, settings)
    longest, stuck = find_stuck(time_ns, rows, cells, step_ns, settings)

    flags = []
    if longest.repeats == rows.size > 1:
        flags.append("dead")
    elif longest.score is None:
        flags.append("not_assessable")
    # The channel gets its strongest level. Each stretch keeps its own.
    levels = [stretch.level for stretch in stuck]
    if levels:
        flags.append(f"{max(levels, key=LEVELS.index)}_stuck")
    if any(stretch.after_error for stretch in stuck):
        flags.append("froze_after_error")
    if any(silence.after_error for silence in silences):
        flags.append("stopped_after_error")
    if any(not silence.after_error for silence in silences):
        flags.append("silent")
    return Faults(tuple(flags), longest, stuck, silences)


def find_stuck(
    time_ns: np.ndarray, rows: np.ndarray, cells: Cells, step_ns: float, settings: Settings
) -> tuple[Stretch, tuple[Stretch, ...]]:
    """Return the longest stretch, and every stretch suspected of being stuck."""
    values = cells.values[rows]
    starts, lengths = find_runs(values)
    first_rows, last_rows = rows[starts], rows[starts + lengths - 1]
    start_ns = time_ns[first_rows]
    durations_s = (time_ns[last_rows] - start_ns) / NS_PER_S
    if lengths.size > settings.min_changes:
        scores, leads = compare_runs(lengths)
    else:
        scores = leads = np.full(lengths.size, np.nan)
    levels = rate_runs(durations_s, scores, leads, settings)
    link_ns = int(settings.error_link_steps * step_ns)

    def describe(run: int) -> Stretch:
        return Stretch(
            first_row=int(first_rows[run]),
            last_row=int(last_rows[run]),
            duration_s=float(durations_s[run]),
            value=float(values[starts[run]]),
            repeats=int(lengths[run]),
            score=finite(scores[run]),
            lead=finite(leads[run]),
            level=LEVELS[levels[run]],
            after_error=has_error(time_ns, cells.is_error, start_ns[run] - link_ns, start_ns[run] + link_ns),
        )

    return describe(lengths.argmax()), tuple(describe(run) for run in np.flatnonzero(levels))


def find_runs(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where each stretch of equal values starts, and its length."""
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    return starts, np.diff(starts, append=values.size)


def compare_runs(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each stretch's score and lead. Needs at least two stretches."""
    longest = lengths.argmax()
    # Without the longest one, so that a long freeze does not become the reference.
    others = np.sort(np.delete(lengths, longest))
    leads = lengths / lengths[longest]
    leads[longest] = lengths[longest] / others[-1]
    return lengths / typical_run(others), leads


def typical_run(sorted_lengths: np.ndarray) -> int:
    """Length of the stretch that a typical reading belongs to: half the readings are in shorter ones."""
    readings = np.cumsum(sorted_lengths)
    return int(sorted_lengths[np.searchsorted(readings, readings[-1] / 2)])


def rate_runs(
    durations_s: np.ndarray, scores: np.ndarray, leads: np.ndarray, settings: Settings
) -> np.ndarray:
    """Return a level for each stretch: 0 is normal, 1 suspected, 2 strongly suspected."""
    alone = (scores >= settings.stuck_alone_score) & (leads >= settings.stuck_alone_lead)
    suspected = (scores >= settings.stuck_score) | alone
    strongly = scores >= settings.stuck_strong_score
    return (durations_s >= settings.stuck_min_seconds) * (suspected.astype(int) + (suspected & strongly))


def find_silences(
    time_ns: np.ndarray, rows: np.ndarray, is_error: np.ndarray, step_ns: float, settings: Settings
) -> tuple[Silence, ...]:
    """Find long waits for a valid reading, and tell which ones begin with an error."""
    if rows.size < 2:
        return ()
    # The file's start and end count as well: a channel can be silent from the first row.
    edges_ns = np.r_[time_ns[0], time_ns[rows], time_ns[-1]]
    before, after = np.r_[-1, rows], np.r_[rows, time_ns.size]
    waits_ns = np.diff(edges_ns)
    # Steps are counted in rows, because a pause of the whole recording is not this channel's fault.
    step_rows = np.median(np.diff(rows))
    is_long = (waits_ns >= settings.silence_min_seconds * NS_PER_S) & (
        after - before >= settings.silence_min_steps * step_rows
    )
    silences = []
    for i in np.flatnonzero(is_long):
        first, last = int(before[i]) + 1, int(after[i]) - 1
        silent = slice(first, last + 1)
        link_end = edges_ns[i] + int(settings.error_link_steps * step_ns)
        after_error = has_error(time_ns[silent], is_error[silent], edges_ns[i], link_end)
        silences.append(Silence(first, last, float(waits_ns[i] / NS_PER_S), after_error))
    return tuple(silences)


def has_error(time_ns: np.ndarray, is_error: np.ndarray, start_ns: int, end_ns: int) -> bool:
    """Tell if there is an error cell between two times, both included."""
    first = np.searchsorted(time_ns, start_ns, side="left")
    last = np.searchsorted(time_ns, end_ns, side="right")
    return bool(is_error[first:last].any())
