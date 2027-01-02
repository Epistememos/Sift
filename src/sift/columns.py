"""Read the columns that the user names to mark phases, and find where each of them changes."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from sift.edges import find_onset
from sift.levels import SELDOM, UNKNOWN, find_levels
from sift.load import matches, parse_cells, stripped
from sift.settings import Settings

NO_LEVELS = {
    "no_clear_gap": "its values do not stay at clearly separate levels",
    "flickers": "it jumps between levels too often",
    "too_few_readings": "it has too few readings",
}


class ColumnError(ValueError):
    """A named column cannot mark phases. The message says why."""


@dataclass(frozen=True)
class Column:
    name: str
    states: np.ndarray  # a number for the state at each row, UNKNOWN before the first reading
    values: np.ndarray | None = None  # only for a measurement, to find where it begins to change


@dataclass(frozen=True, order=True)
class Change:
    row: int  # where the column begins to change
    column: str
    reached: int  # first row in the new state; later than `row` only for a measurement


def read_columns(
    channels: pl.DataFrame, names: list[str], min_rows: int, settings: Settings = Settings()
) -> tuple[Column, ...]:
    """Read the named columns, and stop if one of them cannot mark phases."""
    for name in names:
        if name not in channels.columns:
            raise ColumnError(f"there is no channel named {name!r}")
    return tuple(read_column(channels[name], min_rows, settings) for name in dict.fromkeys(names))


def read_column(text: pl.Series, min_rows: int, settings: Settings = Settings()) -> Column:
    values = parse_cells(text, settings).values
    readings = values[~np.isnan(values)]
    if not readings.size:
        return Column(text.name, read_words(text, settings))
    low, high = readings.min(), readings.max()
    if np.all((readings == low) | (readings == high)):
        return Column(text.name, fill_states((values == high).astype(int), ~np.isnan(values)))
    if is_step_number(readings):
        return Column(text.name, fill_states(np.searchsorted(np.unique(readings), values), ~np.isnan(values)))
    levels = find_levels(values, min_rows)
    if levels.by_row is None:
        raise ColumnError(f"{text.name!r} cannot mark phases: {NO_LEVELS[levels.no_levels]}")
    return Column(text.name, levels.by_row, values)


def is_step_number(readings: np.ndarray) -> bool:
    """Tell if these look like the steps of a program: whole numbers that seldom change."""
    changes = np.count_nonzero(np.diff(readings))
    return bool(changes <= SELDOM * (readings.size - 1) and np.all(readings % 1 == 0))


def read_words(text: pl.Series, settings: Settings) -> np.ndarray:
    """Return the state at each row of a column without numbers. Each different text is a state."""
    words = stripped(text)
    numbers = words.cast(pl.Float64, strict=False)
    known = ~matches(words.str.to_lowercase(), numbers, settings.missing_values + settings.error_values).to_numpy()
    if not known.any():
        raise ColumnError(f"{text.name!r} cannot mark phases: it is empty")
    return fill_states(words.rank("dense").to_numpy().astype(int), known)


def fill_states(states: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Keep the last known state in the rows without one."""
    last = np.maximum.accumulate(np.where(known, np.arange(states.size), -1))
    return np.where(last >= 0, states[last], UNKNOWN)


def find_changes(
    column: Column, breaks: np.ndarray, min_rows: int, still_rows: int, max_move: float
) -> list[Change]:
    """Return the changes of a column, in order. `breaks` has the rows that start a phase anyway."""
    states = column.states
    rows = np.flatnonzero((states[1:] != states[:-1]) & (states[:-1] != UNKNOWN)) + 1
    rows = drop_glitches(rows, states, min_rows)
    if column.values is None:
        return [Change(row, column.name, row) for row in rows.tolist()]
    # A change cannot begin before the previous one, or before a break.
    since = np.maximum(np.r_[0, rows][:-1], breaks[np.searchsorted(breaks, rows, side="right") - 1])
    return [
        Change(find_onset(column.values, start, row, still_rows, max_move), column.name, row)
        for start, row in zip(since.tolist(), rows.tolist())
    ]


def drop_glitches(rows: np.ndarray, states: np.ndarray, min_rows: int) -> np.ndarray:
    """Leave out the changes that are undone in less than `min_rows` rows."""
    kept, first = np.zeros(rows.size, dtype=bool), 0
    while first < rows.size:
        near = rows[first : np.searchsorted(rows, rows[first] + min_rows)]
        undone = np.flatnonzero(states[near] == states[rows[first] - 1])
        if undone.size:
            first += int(undone[0]) + 1
        else:
            kept[first] = True
            first += 1
    return rows[kept]
