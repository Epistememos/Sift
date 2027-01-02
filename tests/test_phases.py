"""Check the phases against cases worked out by hand, and on the recording with known phases."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synthetic import GAP_ROW, MAX_LAG, make_phased_dataset, write_csv

from sift.levels import UNKNOWN, find_levels, shortest_rows
from sift.load import load_csv
from sift.phases import PhaseLimits, Split, Switch, count_needed, find_same_signals, split_phases
from sift.profile import profile_recording

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

ROWS = 1_000
MS = 10**6


def split(changes: dict[str, list[int]], step_ms: int = 10, min_rows: int = 10, **limits: float) -> Split:
    """Split a recording of channels that go up and down at the given rows."""
    row = np.arange(ROWS)
    levels = {name: np.searchsorted(rows, row, side="right") % 2 for name, rows in changes.items()}
    values = {name: level.astype(float) for name, level in levels.items()}
    return split_phases(values, levels, row * step_ms * MS, min_rows, limits=PhaseLimits(**limits))


def starts(found: Split) -> list[int]:
    return [phase.first_row for phase in found.phases[1:]]


def test_channels_that_change_together_start_a_phase() -> None:
    found = split({"a": [300, 700], "b": [302, 701], "c": []})
    assert [(phase.first_row, phase.last_row) for phase in found.phases] == [(0, 301), (302, 700), (701, 999)]
    assert found.phases[0].started_by == ()
    assert found.phases[1].started_by == (Switch(300, "a", began=300), Switch(302, "b", began=302))
    assert found.unused == ()


def test_change_in_one_channel_starts_nothing() -> None:
    found = split({"a": [300, 500], "b": [300], "c": [800]})
    assert starts(found) == [300]
    assert found.unused == (Switch(500, "a"), Switch(800, "c"))


@pytest.mark.parametrize(
    "step_ms, apart, together", [(10, 50, True), (10, 51, False), (1_000, 5, True), (1_000, 6, False)]
)
def test_together_is_half_a_second_or_five_rows(step_ms: int, apart: int, together: bool) -> None:
    assert starts(split({"a": [300], "b": [300 + apart]}, step_ms)) == ([300 + apart] if together else [])


def test_each_channel_counts_once_per_change() -> None:
    # A phase of 30 rows, shorter than the 50 rows that count as together.
    assert starts(split({"a": [300, 330], "b": [301, 331]})) == [301, 331]
    # One channel that goes up and down agrees with nobody.
    assert starts(split({"a": [300, 320], "b": []})) == []


def test_lone_change_just_before_does_not_hide_a_phase() -> None:
    # The 50 rows counted from the lone change end in the middle of the group.
    others = {f"c{i}": [300 + i] for i in range(3)}
    found = split({"lone": [250], **others}, min_channels=3)
    assert starts(found) == [301] and found.unused == (Switch(250, "lone"),)


def test_lone_change_in_the_same_group_does_not_move_the_start() -> None:
    assert starts(split({"lone": [270], "a": [300], "b": [301]})) == [300]


def test_only_the_second_change_needs_enough_rows_around_it() -> None:
    assert starts(split({"a": [5], "b": [12], "c": []})) == [12]
    assert starts(split({"a": [970], "b": [985], "c": [995]})) == [985]


@pytest.mark.parametrize("channels, needed", [(0, 2), (2, 2), (20, 2), (21, 3), (30, 3), (70, 7), (71, 8)])
def test_how_many_must_agree(channels: int, needed: int) -> None:
    assert count_needed(channels, PhaseLimits()) == needed


def test_share_is_not_rounded_up_by_mistake() -> None:
    assert 0.07 * 100 > 7
    assert count_needed(100, PhaseLimits(min_share=0.07)) == 7


def test_two_of_many_are_not_enough() -> None:
    quiet = {f"q{i}": [] for i in range(18)}
    assert starts(split({"a": [300], "b": [300], **quiet})) == [300]
    assert starts(split({"a": [300], "b": [300], "q": [], **quiet})) == []


def test_one_channel_can_be_enough_when_asked() -> None:
    assert starts(split({"a": [300, 600]}, min_channels=1)) == [300, 600]


@pytest.mark.parametrize(
    "first, second, expected",
    [(10, 20, [10, 20]), (9, 30, [30]), (100, 109, [100]), (100, 990, [100, 990]), (100, 991, [100])],
)
def test_shortest_phase(first: int, second: int, expected: list[int]) -> None:
    found = split({name: [first, second] for name in "ab"})
    assert starts(found) == expected
    assert len(found.unused) == 2 * (2 - len(expected))


def test_first_reading_is_not_a_change() -> None:
    level = np.where(np.arange(ROWS) < 300, UNKNOWN, 1)
    values = {name: np.where(level == UNKNOWN, np.nan, 1.0) for name in "ab"}
    found = split_phases(values, {"a": level, "b": level}, np.arange(ROWS) * MS, 10)
    assert starts(found) == [] and found.unused == ()


@pytest.mark.parametrize("rows, phases", [(0, 0), (ROWS, 1)])
def test_no_channel_with_a_say(rows: int, phases: int) -> None:
    found = split_phases({}, {}, np.arange(rows) * MS, 10)
    assert len(found.phases) == phases and found.unused == () and found.same_signal == {}


# Same signal


def signal(seed: int = 0, noise: float = 0.05) -> np.ndarray:
    step = np.where(np.arange(5_000) < 2_500, 10, 20)
    return step + np.random.default_rng(seed).normal(0, noise, step.size)


@pytest.mark.parametrize(
    "copy",
    [
        lambda x: (x / 2.54).round(2),
        lambda x: (x * 1.8 + 32).round(2),
        lambda x: (-1_000 * x).round(),
        lambda x: (-x / 2.54).round(2),
        lambda x: x.round(1),
        lambda x: x * 6.894757,
    ],
    ids="inches fahrenheit reversed reversed_inches coarser exact".split(),
)
def test_same_signal_in_another_unit(copy) -> None:
    original = signal().round(2)
    assert find_same_signals({"a": original, "b": copy(original)}) == {"b": "a"}
    assert find_same_signals({"b": copy(original), "a": original}) == {"a": "b"}


def test_copy_saved_with_less_precision() -> None:
    original = signal()
    assert find_same_signals({"a": original, "b": original.astype(np.float32).astype(float)}) == {"b": "a"}


def test_third_copy_points_to_the_first() -> None:
    a = signal().round(2)
    assert find_same_signals({"a": a, "b": 2 * a, "c": signal(1).round(2), "d": 3 * a}) == {"b": "a", "d": "a"}


@pytest.mark.parametrize("digits", [1, 2, 12])
def test_sensors_that_follow_each_other_are_not_the_same(digits: int) -> None:
    # Two sensors on one pipe: the same steps, but each has its own noise.
    assert find_same_signals({"a": signal(0).round(digits), "b": signal(1).round(digits)}) == {}


def test_noise_of_one_digit_is_enough_to_tell_two_sensors_apart() -> None:
    steps = np.arange(5_000) // 250
    a, b = ((steps + np.random.default_rng(seed).normal(0, 0.3, 5_000)).round() for seed in (0, 1))
    assert np.abs(a - b).max() <= 2
    assert find_same_signals({"a": a, "b": b}) == {}


def test_sensors_often_one_digit_apart_are_not_the_same() -> None:
    # As on both sides of a closed breaker. No single row shows it, but the average does.
    a = np.arange(5_000) // 250
    b = a + np.random.default_rng(0).choice([-1, 0, 1], a.size, p=[0.3, 0.4, 0.3])
    assert find_same_signals({"a": a.astype(float), "b": b.astype(float)}) == {}


def test_thrust_and_pressure_are_not_the_same() -> None:
    data, _ = make_phased_dataset()
    both = {name: data[name].cast(pl.Float64).to_numpy() for name in ("FT-1", "PC-1")}
    assert np.corrcoef(*both.values())[0, 1] > 0.98
    assert find_same_signals(both) == {}


def test_switches_that_move_together_both_count() -> None:
    # Nothing in the values can tell two valves from one valve recorded twice.
    assert starts(split({"a": [300], "b": [300]})) == [300]


def test_difference_in_a_few_rows_is_enough() -> None:
    a = signal().round(2)
    b = a.copy()
    b[1_003:1_008] += 5  # between the readings compared first
    assert find_same_signals({"a": a, "b": b}) == {}


def test_short_difference_between_steady_channels_is_enough() -> None:
    # Two valve positions, equal except in 20 of 50,000 rows.
    a = np.interp(np.arange(50_000), (0, 20_000, 20_100, 50_000), (0, 0, 100, 100)).round()
    b = a.copy()
    b[30_000:30_020] = 90
    assert find_same_signals({"a": a, "b": a * 2}) == {"b": "a"}
    assert find_same_signals({"a": a, "b": b}) == {}


def test_blank_cells_do_not_hide_a_copy() -> None:
    a = signal().round(2)
    a[np.arange(a.size) % 10 != 0] = np.nan
    b = a * 2
    b[:1_000] = np.nan
    assert find_same_signals({"a": a, "b": b}) == {"b": "a"}


def test_channels_never_read_at_the_same_row_are_not_compared() -> None:
    a, b = signal().round(2), signal().round(2)
    a[::2] = b[1::2] = np.nan
    assert find_same_signals({"a": a, "b": b}) == {}


def test_flat_where_both_have_readings() -> None:
    a = signal().round(2)
    b = np.full(a.size, np.nan)
    a[:100], b[:100] = 5, a[:100]
    b[100:200], a[100:200] = np.arange(100), np.nan
    assert find_same_signals({"a": a, "b": b}) == {}


# Recording with known phases


@pytest.mark.parametrize("seed", range(3))
def test_phased_recording_matches_its_answer_key(seed: int, tmp_path: Path) -> None:
    write_csv(tmp_path / "phases.csv", seed, make_phased_dataset)
    recording = load_csv(tmp_path / "phases.csv")
    time_ns, truth = recording.time_ns, make_phased_dataset(seed)[1]
    values = {channel.name: channel.cast(pl.Float64).to_numpy() for channel in recording.channels}
    min_rows = shortest_rows(time_ns)
    by_row = {name: find_levels(x, min_rows).by_row for name, x in values.items()}
    levels = {name: level for name, level in by_row.items() if level is not None}
    found = split_phases(values, levels, time_ns, min_rows, profile_recording(recording).shared_freezes)

    cm, inches = truth.same_signal
    assert found.same_signal == {inches: cm}
    assert [phase.is_frozen for phase in found.phases] == [period.letter is None for period in truth.periods]
    reasons = {0: "recording_start", 8_000: "freeze", 8_600: "freeze_end", GAP_ROW: "pause"}
    for phase, period in zip(found.phases, truth.periods):
        first = period.rows[0]
        assert phase.reason == reasons.get(first, "change")
        assert 0 <= phase.first_row - first <= (0 if first in reasons else MAX_LAG)
    # PT-1 misses a change while it is frozen. Its jump afterwards is not one.
    alone = [(row, name) for name, rows in truth.alone.items() for row in rows if name not in (inches, "PT-1")]
    assert len(found.unused) == len(alone)
    for change, (row, name) in zip(found.unused, sorted(alone)):
        assert change.channel == name and abs(change.row - row) <= 1
