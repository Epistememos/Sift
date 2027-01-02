"""Find what interrupts a recording: shared freezes, and pauses in its times."""

import numpy as np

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
