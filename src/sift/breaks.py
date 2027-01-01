"""Find what interrupts a recording: shared freezes, and pauses in its times."""

import numpy as np

from sift.levels import UNKNOWN
from sift.shared import SharedFreeze
from sift.stats import NS_PER_S


def find_pauses(time_ns: np.ndarray, min_seconds: float, min_steps: float) -> np.ndarray:
    """Return the first row after each pause."""
    if time_ns.size < 2:
        return np.array([], dtype=np.int64)
    steps = np.diff(time_ns)
    return np.flatnonzero((steps >= min_seconds * NS_PER_S) & (steps >= min_steps * np.median(steps))) + 1


def find_frozen_rows(freezes: tuple[SharedFreeze, ...], row_count: int, min_channels: int) -> np.ndarray:
    """Tell for each row if every measurement is frozen."""
    frozen = np.zeros(row_count, dtype=bool)
    for freeze in freezes:
        group = freeze.measurements
        if group.share_held == 1 and len(group.flagged) + len(group.also_held) >= min_channels:
            frozen[freeze.first_row : freeze.last_row + 1] = True
    return frozen


def hide_frozen(
    levels: dict[str, np.ndarray], values: dict[str, np.ndarray], freezes: tuple[SharedFreeze, ...], frozen: np.ndarray
) -> dict[str, np.ndarray]:
    """Make the level of a channel unknown while it is frozen, and of all channels in the `frozen` rows."""
    hidden = {name: np.where(frozen, UNKNOWN, level) for name, level in levels.items()}
    for freeze in freezes:
        # Without a frozen measurement, it can be a real state of the machine.
        if freeze.measurements.flagged:
            held = freeze.measurements.flagged + freeze.measurements.also_held + freeze.on_off.flagged
            for name in hidden.keys() & set(held):
                first, last = held_rows(values[name], freeze.first_row, freeze.last_row)
                hidden[name][first : last + 1] = UNKNOWN
    return hidden


def held_rows(values: np.ndarray, first: int, last: int) -> tuple[int, int]:
    """Extend the rows where a channel holds one value, up to its nearest different readings."""
    part = values[first : last + 1]
    value = part[~np.isnan(part)][0]
    differs = np.flatnonzero(~np.isnan(values) & (values != value))
    after = np.searchsorted(differs, last)
    return (
        int(differs[after - 1]) + 1 if after else 0,
        int(differs[after]) - 1 if after < differs.size else values.size - 1,
    )
