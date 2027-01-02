"""Check the levels against cases worked out by hand, and on the recording with known phases."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from synthetic import GAP_ROW, MAX_LAG, ROWS, make_phased_dataset

from sift.levels import UNKNOWN, LevelLimits, drop_unused, find_levels, shortest_rows

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

LIMITS = LevelLimits()
SECOND = 10**9
DATA, TRUTH = make_phased_dataset()


def steady(*parts: tuple[float, int], noise: float = 0) -> np.ndarray:
    """Return a channel that holds each value for a number of rows."""
    values = np.repeat([float(value) for value, _ in parts], [rows for _, rows in parts])
    return values + np.random.default_rng(0).normal(0, noise, values.size) if noise else values


def levels(values: np.ndarray, min_rows: int = 3, **limits: float) -> list[int] | str:
    """Return the level of each stretch in order, or why there is none."""
    found = find_levels(values, min_rows, replace(LIMITS, **limits))
    if found.by_row is None:
        assert not found.gaps
        return found.no_levels
    assert found.no_levels is None and found.by_row.size == values.size
    return found.by_row[np.flatnonzero(np.diff(found.by_row, prepend=-9))].tolist()


def test_staircase_has_one_level_per_step() -> None:
    values = steady((0, 100), (1, 100), (4, 100), (8, 100), (9.5, 100), (0, 100), noise=0.01)
    assert levels(values) == [0, 1, 2, 3, 4, 0]
    gaps = find_levels(values, 3).gaps
    assert np.allclose(gaps, [(0, 1), (1, 4), (4, 8), (8, 9.5)], atol=0.05)


def test_modes_without_noise() -> None:
    assert levels(steady((0, 50), (1, 50), (2, 50), (1, 50))) == [0, 1, 2, 1]


def test_changes_are_found_at_the_exact_row() -> None:
    found = find_levels(steady((0, 40), (5, 60), (0, 30)), 3)
    assert (np.flatnonzero(np.diff(found.by_row)) + 1).tolist() == [40, 100]


@pytest.mark.parametrize("scale, shift", [(1e-9, 0), (1e9, 0), (1, 1e6), (0.001, -5)])
def test_units_do_not_matter(scale: float, shift: float) -> None:
    values = steady((0, 100), (1, 100), (4, 100), (0, 100), noise=0.01)
    assert levels(values * scale + shift) == [0, 1, 2, 0]


def test_upside_down_gives_the_same_changes() -> None:
    assert levels(-steady((0, 100), (1, 100), (4, 100), noise=0.01)) == [2, 1, 0]


def test_falling_thrust_is_one_level() -> None:
    thrust = np.r_[np.zeros(1_000), np.linspace(1_000, 600, 500), np.zeros(1_000)]
    assert levels(thrust + np.random.default_rng(0).normal(0, 1, thrust.size)) == [0, 1, 0]


@pytest.mark.parametrize(
    "values, reason",
    [
        (np.random.default_rng(0).normal(0, 1, 5_000), "no_clear_gap"),
        (np.linspace(0, 100, 5_000), "no_clear_gap"),
        (np.full(100, 7.0), "constant"),
        (steady((7, 50), (9, 2), (7, 50)), "no_clear_gap"),  # only a glitch
        (np.array([]), "too_few_readings"),
        (np.full(100, np.nan), "too_few_readings"),
        (np.array([1.0]), "too_few_readings"),
        (steady((0, 3), (1, 3)), "too_few_readings"),
        (np.random.default_rng(0).integers(0, 2, 5_000).astype(float), "flickers"),
        (20 + 0.25 * np.round(np.random.default_rng(0).normal(0, 0.5, 5_000)), "no_clear_gap"),  # last digit
    ],
    ids="noise ramp constant glitch empty blank single short flicker digit".split(),
)
def test_channels_without_levels_say_why(values: np.ndarray, reason: str) -> None:
    assert levels(values) == reason


@pytest.mark.parametrize("rows, expected", [(9, [0, 1, 0]), (10, [0, 1, 0, 1, 0])])
def test_shortest_level(rows: int, expected: list[int]) -> None:
    assert levels(steady((0, 100), (5, 100), (0, 100), (5, rows), (0, 100)), min_rows=10) == expected


def test_glitch_does_not_hide_the_levels() -> None:
    assert levels(steady((0, 100), (5, 50), (5_000, 2), (5, 50), (0, 100))) == [0, 1, 0]
    wild = np.random.default_rng(0).uniform(-5_000, 5_000, 80)
    assert levels(np.r_[steady((0, 600), (5, 600)), wild, steady((5, 600), (0, 600))], min_rows=90) == [0, 1, 0]


def test_rare_glitches_are_not_a_level() -> None:
    # Four short ones, below everything else.
    parts = [(5, 100), (-9, 2), (5, 100), (8, 100), (-9, 2), (8, 100)] * 2
    found = find_levels(steady(*parts), 3)
    assert np.unique(found.by_row).tolist() == [0, 1] and found.gaps == ((5, 8),)
    assert levels(steady(*[(5, 100), (9, 2)] * 4)) == "no_clear_gap"


def test_gaps_around_an_unused_level_become_one() -> None:
    level, gaps = drop_unused(np.array([0, 3, 0]), ((1, 2), (3, 4), (5, 6)))
    assert level.tolist() == [0, 1, 0] and gaps == ((1, 6),)


def test_brief_level_at_the_start_is_dropped() -> None:
    assert levels(steady((5, 2), (0, 100), (5, 100))) == [0, 1]


@pytest.mark.parametrize("count, expected", [(5, [0, 1, 2, 3, 4]), (6, "no_clear_gap")])
def test_known_limit_of_equal_steps(count: int, expected: list[int] | str) -> None:
    # With more steps, each gap is under 20% of the range.
    assert levels(steady(*[(i, 200) for i in range(count)], noise=0.01)) == expected


def test_level_holds_inside_a_gap() -> None:
    # A dip halfway is not a change, and neither is a slow crossing until it arrives.
    values = steady((0, 100), (10, 100), (5, 8), (10, 100), (5, 8), (0, 100))
    found = find_levels(values, 3)
    assert (np.flatnonzero(np.diff(found.by_row)) + 1).tolist() == [100, 316]


@pytest.mark.parametrize("crossing, expected", [(25, [0, 1]), (26, "no_clear_gap")])
def test_most_readings_inside_a_gap(crossing: int, expected: list[int] | str) -> None:
    values = np.r_[np.zeros(200), np.linspace(1, 9, crossing), np.full(100, 10.0)]
    assert levels(values, min_gap=0.95) == expected


def test_blank_cells_keep_the_level_before_them() -> None:
    values = steady((0, 100), (5, 100), (0, 100))
    values[:10] = values[95:120] = np.nan
    found = find_levels(values, 3)
    assert np.all(found.by_row[:10] == UNKNOWN)
    assert (np.flatnonzero(np.diff(found.by_row)) + 1).tolist() == [10, 120, 200]


def test_slow_channel_is_measured_in_rows() -> None:
    # One reading every 10 rows: 2 readings last 20 rows, which is long enough.
    values = np.full(3_000, np.nan)
    values[::10] = steady((0, 100), (5, 100), (0, 50), (5, 2), (0, 48))
    assert levels(values, min_rows=10) == [0, 1, 0, 1, 0]
    assert levels(values, min_rows=21) == [0, 1, 0]
    values[::10] = steady((0, 200), (5, 5), (0, 95))
    assert levels(values, min_rows=10) == [0, 1, 0]


@pytest.mark.parametrize("step_ns, rows", [(SECOND // 1_000, 100), (SECOND // 100, 10), (10 * SECOND, 3), (0, 3)])
def test_shortest_time_in_rows(step_ns: int, rows: int) -> None:
    assert shortest_rows(np.arange(50) * step_ns) == rows
    assert shortest_rows(np.array([5])) == 3


@pytest.mark.parametrize("name", TRUTH.levels)
def test_phased_recording_matches_its_answer_key(name: str) -> None:
    found = find_levels(DATA[name].cast(pl.Float64).to_numpy(), 10)
    frozen = {n: TRUTH.partly_frozen[1] for n in TRUTH.partly_frozen[0]}.get(name, (ROWS, ROWS))
    for period in TRUTH.periods:
        rows = np.arange(period.rows[0] + MAX_LAG + TRUTH.ramps.get(name, 0), period.rows[1] + 1)
        rows = rows[(rows < frozen[0]) | (rows > frozen[1])]
        if period.letter:
            assert np.all(found.by_row[rows] == TRUTH.levels[name][period.letter]), period


def test_slow_and_noisy_channels_have_no_levels() -> None:
    for name in TRUTH.no_say:
        assert levels(DATA[name].cast(pl.Float64).to_numpy(), 10) == "no_clear_gap", name


def test_shortest_rows_of_the_phased_recording() -> None:
    time_ns = (DATA["time_s"].cast(pl.Float64).to_numpy() * SECOND).round().astype(np.int64)
    assert GAP_ROW < time_ns.size and shortest_rows(time_ns) == 10
