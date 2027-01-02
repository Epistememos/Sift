"""Check where a change begins, on signals made by hand."""

import numpy as np
import pytest

from sift.edges import find_onset

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

ROWS = 3_000
START = 2_000  # first row of the move in every signal
ROW = np.arange(ROWS)


def ramp(length: int, noise: float = 0, size: float = 10) -> np.ndarray:
    """Return a channel that goes from 0 to `size` in `length` rows."""
    values = np.interp(ROW, (START - 1, START - 1 + length), (0, size))
    return values + np.random.default_rng(0).normal(0, noise, ROWS) if noise else values


def onset(values: np.ndarray, reached: int, start: int = 0, still_rows: int = 25, max_share: float = 0.25) -> int:
    return find_onset(values, start, reached, still_rows, max_share)


@pytest.mark.parametrize("length", [1, 60, 200])
@pytest.mark.parametrize("size", [10, -10, 1e-6, 1e9])
def test_exact_row_without_noise(length: int, size: float) -> None:
    assert onset(ramp(length, size=size) + 7 * size, START + length - 1) == START


@pytest.mark.parametrize(
    "length, noise, late", [(1, 0.2, 0), (60, 0.02, 1), (60, 0.2, 5), (200, 0.02, 2), (200, 0.2, 25)]
)
def test_noise_hides_only_the_first_rows(length: int, noise: float, late: int) -> None:
    assert 0 <= onset(ramp(length, noise), START + length - 1) - START <= late


def test_noise_alone_does_not_move_the_start() -> None:
    found = [onset(ramp(1) + np.random.default_rng(seed).normal(0, 0.2, ROWS), START) for seed in range(100)]
    assert sum(row != START for row in found) <= 1


def test_large_offset_does_not_hide_the_still_moment() -> None:
    assert onset(ramp(60, size=1) + 1e9 + 0.1, START + 59) == START


def test_decimals_do_not_hide_the_still_moment() -> None:
    # Sums of decimals are not exact, so two halves with equal values can have slightly different means.
    assert onset(ramp(20) + 10 * 0.07 * (ROW >= START - 27), START + 19) == START


def test_earlier_step_in_the_same_level_is_not_the_start() -> None:
    values = ramp(20, 0.02) + 1.5 * (ROW >= START - 100)
    assert abs(onset(values, START + 19) - START) <= 1


def test_coarse_sensor() -> None:
    # Steps of 0.5: the first one shows after 2 rows.
    assert onset(np.round(ramp(60) / 0.5) * 0.5, START + 59) == START + 1


@pytest.mark.parametrize("length, expected", [(501, START), (502, START + 500)])
def test_longest_move(length: int, expected: int) -> None:
    # At most 20% of the 2,500 rows before the new level. The last still row does not count.
    reached = START + 500
    assert onset(np.interp(ROW, (reached - length, reached), (0, 10)), reached, max_share=0.2) == expected


def test_channel_that_always_moves_keeps_its_row() -> None:
    thrust = np.interp(ROW, (1_000, START), (1_000, 600)) * (ROW >= 1_000) * (ROW < START)
    noisy = thrust + np.random.default_rng(0).normal(0, 0.05, ROWS)
    assert onset(noisy, START, start=1_000) == START


def test_noise_that_falls_outside_once_is_not_the_start() -> None:
    values = ramp(1, 0.02)
    values[START - 10] = 3
    assert onset(values, START) == START


def test_only_the_time_at_the_old_level_counts() -> None:
    values = ramp(60, 0.02)
    values[: START - 50] = 30
    assert abs(onset(values, START + 59, start=START - 50, max_share=0.6) - START) <= 1
    # 5 rows are too few to see it hold still, and the level before them says nothing.
    values[: START - 5] = 30
    assert onset(values, START + 59, start=START - 5, max_share=1) == START + 59


def test_slow_channel_with_blanks() -> None:
    values = ramp(200)
    values[ROW % 10 != 0] = np.nan
    assert onset(values, START + 200) == START
    # It holds still for 100 rows, which is only 10 readings.
    values += 1.5 * (ROW >= START - 100)
    assert onset(values, START + 200) == START
    values[:] = np.nan
    values[[0, START]] = 0, 10
    assert onset(values, START) == START


def test_blank_cells_at_the_edge() -> None:
    values = ramp(1)
    values[START - 5 : START + 3] = np.nan
    assert onset(values, START + 3) == START + 3


@pytest.mark.parametrize("start", [START, START - 1])
def test_very_short_old_level(start: int) -> None:
    assert onset(ramp(3, 0.02), START + 2, start=start) in (START, START + 1, START + 2)
