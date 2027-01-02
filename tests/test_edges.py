"""Check where a change begins, on signals made by hand."""

import numpy as np
import pytest

from sift.edges import find_onset
from sift.phases import PhaseLimits, Split, split_phases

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


# In a split


def split(*signals: np.ndarray, pause: int | None = None, min_rows: int = 10, **limits: float) -> Split:
    """Split a recording where a channel reaches its new level at 90% of the way."""
    names = [chr(ord("a") + i) for i in range(len(signals))]
    levels = {name: (values > 0.9 * np.nanmax(values)).astype(int) for name, values in zip(names, signals)}
    time_ms = ROW * 10
    if pause:
        time_ms[pause:] += 5_000
    return split_phases(dict(zip(names, signals)), levels, time_ms * 10**6, min_rows, limits=PhaseLimits(**limits))


def test_phase_starts_where_the_second_channel_begins() -> None:
    early, late = np.roll(ramp(80), -5), np.roll(ramp(60), 2)
    found = split(early, late)
    assert found.phases[1].first_row == START + 2 and found.phases[0].last_row == START + 1
    assert [(s.channel, s.began) for s in found.phases[1].started_by] == [("b", START + 2), ("a", START - 5)]
    assert all(s.row > s.began + 50 for s in found.phases[1].started_by)


def test_start_does_not_cross_a_pause() -> None:
    signals = ramp(80), np.roll(ramp(60), 2)
    # After the pause there is no still moment.
    after = split(*signals, pause=START + 20).phases
    assert [phase.reason for phase in after] == ["recording_start", "pause", "change"]
    assert all(switch.began == switch.row for switch in after[2].started_by)
    assert after[2].first_row == after[2].started_by[1].row


def test_start_leaves_enough_rows_after_a_pause() -> None:
    # Only 4 readings after the pause before it moves, and then nothing for long.
    values = np.where(ROW < 1_004, 0.0, np.where(ROW < 1_060, 5.0, 10.0))
    values[1_005:1_060] = np.nan
    found = split(values, values * (1 + ROW % 2 / 100), pause=1_000, max_move=1)
    assert [switch.began for switch in found.phases[2].started_by] == [1_004, 1_004]
    assert found.phases[2].first_row == 1_010


def test_slow_change_that_began_before_the_last_phase() -> None:
    jumps = [np.where(ROW < START + 10, 0, 10 + i * (ROW % (5 + i)) / 100) for i in range(2)]
    found = split(*jumps, ramp(80), np.roll(ramp(90), 1))
    assert [phase.first_row for phase in found.phases] == [0, START + 10, START + 20]


def test_slow_and_noisy_change() -> None:
    signals = ramp(200, 0.2), ramp(200) + np.random.default_rng(1).normal(0, 0.2, ROWS)
    assert 0 <= split(*signals).phases[1].first_row - START <= 30
    assert 0 <= split(*signals, min_rows=25, still_seconds=0.02).phases[1].first_row - START <= 30


def test_still_moment_can_be_short() -> None:
    signals = [ramp(60, 0.02) + 1.5 * (ROW >= START - 100), np.roll(ramp(60), 1)]
    assert all(abs(switch.began - START) <= 2 for switch in split(*signals).phases[1].started_by)


def test_long_move_after_a_short_level_is_not_followed() -> None:
    # 100 rows down, then 80 rows or more to climb back.
    signals = [np.interp(ROW, (999, 1_000, 1_100, 1_180 + i), (10, 0, 0, 10)) for i in (0, 20)]
    last = split(*signals).phases[2]
    assert all(switch.began == switch.row for switch in last.started_by)
