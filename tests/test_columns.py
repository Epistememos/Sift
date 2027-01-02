"""Check how the named columns are read, and where they change, against cases worked out by hand."""

import numpy as np
import polars as pl
import pytest

from sift.columns import Change, Column, ColumnError, drop_glitches, find_changes, is_step_number, read_column, read_columns
from sift.levels import UNKNOWN
from sift.settings import Settings

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

MIN_ROWS = 3


def read(*parts: tuple[object, int], settings: Settings = Settings()) -> Column:
    """Read a column made of cells that repeat."""
    cells = [None if cell is None else str(cell) for cell, count in parts for _ in range(count)]
    return read_column(pl.Series("x", cells, dtype=pl.String), MIN_ROWS, settings)


def changes(column: Column, *breaks: int) -> list[tuple[int, int]]:
    found = find_changes(column, np.array([0, *breaks]), MIN_ROWS, still_rows=10, max_move=0.25)
    assert all(change.column == "x" for change in found)
    return [(change.row, change.reached) for change in found]


@pytest.mark.parametrize("low, high", [("0", "1"), ("0.00", "24.1"), ("Off", "On"), ("-1", "1")])
def test_every_change_of_two_values_counts(low: str, high: str) -> None:
    assert changes(read((low, 50), (high, 3), (low, 50), (high, 1))) == [(50, 50), (53, 53), (103, 103)]


def test_every_change_of_a_step_number_counts() -> None:
    column = read(*((step, 20) for step in (*range(12), 100, 101)), (None, 5), (101, 5), (3, 20))
    assert changes(column) == [(row, row) for row in (*range(20, 280, 20), 290)]
    assert column.states[-1] == column.states[60]


@pytest.mark.parametrize("rows, size, expected", [(101, 1, True), (100, 1, False), (101, 0.5, False)])
def test_limits_of_a_step_number(rows: int, size: float, expected: bool) -> None:
    # 10 changes in 100 steps between rows are exactly 10%.
    assert is_step_number(np.minimum(np.arange(rows) // 9, 10) * size) == expected


def test_each_text_is_a_state() -> None:
    column = read(("Idle", 20), (" Idle ", 5), ("Running", 20), ("Cooling", 20), ("Idle", 20))
    assert changes(column) == [(25, 25), (45, 45), (65, 65)]
    assert column.states[0] == column.states[-1] and np.unique(column.states).size == 3


@pytest.mark.parametrize("low, high", [("0", "1"), ("Off", "On")])
def test_cells_without_a_state_keep_the_last_one(low: str, high: str) -> None:
    settings = Settings(error_values=("ERR",))
    column = read((None, 5), (low, 20), ("NA", 5), (low, 5), (None, 5), (high, 20), ("err", 10), settings=settings)
    assert changes(column) == [(40, 40)]
    assert np.all(column.states[:5] == UNKNOWN) and np.all(column.states[40:] == column.states[40])


def test_words_in_a_column_of_numbers_are_errors() -> None:
    assert changes(read((0, 20), ("FAULT", 10), (0, 20), (1, 20))) == [(50, 50)]


@pytest.mark.parametrize("cell", ["5", "Idle"])
def test_column_that_never_changes_is_accepted(cell: str) -> None:
    assert changes(read((cell, 50))) == []


@pytest.mark.parametrize("rows, expected", [(2, []), (3, [(50, 50), (53, 53)])])
def test_glitch_starts_nothing(rows: int, expected: list[tuple[int, int]]) -> None:
    assert changes(read((0, 50), (1, rows), (0, 50))) == expected


@pytest.mark.parametrize(
    "states, kept",
    [
        ("aaabccc", [3, 4]),  # passes through b
        ("aaabaccc", [5]),
        ("aaababbb", [5]),  # a switch that bounces
        ("aaabcaaa", []),
        ("aaabbcaaa", [3, 5, 6]),  # 3 rows before it is back
        ("aaabcba", [3, 6]),  # only c is undone
        ("aaa", []),
    ],
)
def test_drop_glitches(states: str, kept: list[int]) -> None:
    numbers = np.array([ord(state) for state in states])
    found = drop_glitches(np.flatnonzero(np.diff(numbers)) + 1, numbers, MIN_ROWS)
    assert found.tolist() == kept


def noisy(*parts: tuple[float, float, int]) -> Column:
    """Read a measurement that goes in a straight line from one value to another in each part."""
    values = np.concatenate([np.linspace(first, last, count, endpoint=False) for first, last, count in parts])
    values += np.random.default_rng(0).normal(0, 0.01, values.size)
    return read_column(pl.Series("x", values).cast(pl.String), MIN_ROWS)


def test_measurement_starts_where_it_begins_to_change() -> None:
    (row, reached), = changes(noisy((0, 0, 200), (0, 10, 20), (10, 10, 200)))
    assert 200 <= row <= 202 and 205 <= reached <= 220


def test_measurement_does_not_begin_before_a_break() -> None:
    (row, _), = changes(noisy((0, 0, 200), (0, 10, 20), (10, 10, 200)), 208)
    assert row >= 208


def test_measurement_that_changes_during_a_pause() -> None:
    assert changes(noisy((0, 0, 200), (10, 10, 200)), 200) == [(200, 200)]


def test_measurement_that_arrives_at_a_break() -> None:
    column = noisy((0, 0, 200), (0, 10, 20), (10, 10, 200))
    (_, reached), = changes(column)
    assert changes(column, reached) == [(reached, reached)]


def test_longest_move_depends_on_the_time_since_the_previous_change() -> None:
    # 60 rows are too long for a move after only 100 rows at the old level.
    *_, (row, reached) = changes(noisy((5, 5, 1_000), (0, 0, 1_000), (5, 5, 100), (5, 10, 60), (10, 10, 1_000)))
    assert row == reached > 2_100


def test_second_change_begins_after_the_first() -> None:
    found = changes(noisy((0, 0, 200), (5, 5, 100), (5, 10, 10), (10, 10, 200)))
    assert len(found) == 2 and found[0] == (200, 200) and 300 <= found[1][0] <= 302


@pytest.mark.parametrize(
    "cells, reason",
    [
        ([str(i) for i in range(500)], "clearly separate levels"),
        (["1", "2", "3"], "too few readings"),
        ([None, "", "NaN"], "empty"),
    ],
)
def test_column_that_cannot_mark_phases(cells: list[str | None], reason: str) -> None:
    with pytest.raises(ColumnError, match=f"'x' cannot mark phases: .*{reason}"):
        read_column(pl.Series("x", cells, dtype=pl.String), MIN_ROWS)


def test_measurement_that_flickers_cannot_mark_phases() -> None:
    values = np.tile(np.repeat([0.0, 1.0], 6), 50) + np.random.default_rng(0).normal(0, 0.001, 600)
    with pytest.raises(ColumnError, match="too often"):
        read_column(pl.Series("x", values).cast(pl.String), min_rows=10)


def test_named_columns() -> None:
    channels = pl.DataFrame({"a": ["0", "1"], "b": ["On", "Off"]})
    assert [column.name for column in read_columns(channels, ["b", "a", "b"], MIN_ROWS)] == ["b", "a"]
    with pytest.raises(ColumnError, match="there is no channel named 'c'"):
        read_columns(channels, ["a", "c"], MIN_ROWS)
