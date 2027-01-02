"""Check that the planted faults are really in the data, without using Sift itself."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synthetic import (
    DUPLICATE_ROWS,
    GAP_ROW,
    GAP_US,
    JITTER_US,
    MAX_LAG,
    RATE_HZ,
    ROWS,
    TIME_COLUMN,
    make_dataset,
    make_phased_dataset,
    make_shared_dataset,
    write_csv,
)

DATA, TRUTH = make_dataset()
FROZEN = [name for name, t in TRUTH.items() if any("stuck" in f or f == "dead" for f in t.findings)]


def numbers(name: str) -> np.ndarray:
    """Return a channel as numbers, with NaN for blanks and errors."""
    return DATA[name].cast(pl.Float64, strict=False).to_numpy()


def longest_repeat(values: np.ndarray) -> int:
    values = values[~np.isnan(values)]
    changes = np.flatnonzero(np.diff(values)) + 1
    return int(np.diff(np.r_[0, changes, values.size]).max())


def test_same_seed_gives_identical_file(tmp_path: Path) -> None:
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        write_csv(tmp_path / name, seed)
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert (tmp_path / "a").read_bytes() != (tmp_path / "c").read_bytes()


def test_answer_key_covers_every_channel() -> None:
    assert DATA.columns[0] == TIME_COLUMN
    assert set(DATA.columns[1:]) == set(TRUTH)
    assert DATA.height == ROWS


def test_time_has_jitter_one_gap_and_duplicates() -> None:
    time_us = np.array([int(t.replace(".", "")) for t in DATA[TIME_COLUMN]])
    steps = np.diff(time_us)
    nominal = 1_000_000 // RATE_HZ
    assert steps.min() == 0
    assert tuple(np.flatnonzero(steps == 0) + 1) == DUPLICATE_ROWS
    assert steps.argmax() + 1 == GAP_ROW
    assert abs(steps.max() - nominal - GAP_US) <= 2 * JITTER_US
    assert np.median(np.abs(steps - nominal)) > 0


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_rows_match_answer_key_exactly(name: str) -> None:
    first, last = TRUTH[name].rows
    values = numbers(name)
    assert np.unique(values[first : last + 1]).size == 1
    # The rows just outside must differ, or the freeze would be longer than the key says.
    if first > 0:
        assert values[first - 1] != values[first]
    if last < ROWS - 1:
        assert values[last + 1] != values[last]


@pytest.mark.parametrize("name", ["PT-101", "PT-102", "TT-202", "FT-402", "FT-403"])
def test_noisy_channels_have_no_accidental_freeze(name: str) -> None:
    assert longest_repeat(numbers(name)) < 10


def test_errors_and_blanks_are_where_expected() -> None:
    errors = {name: (DATA[name] == "ERR").sum() for name in TRUTH}
    assert {name for name, count in errors.items() if count} == {"FT-401", "FT-402", "FT-403"}
    assert errors["FT-401"] == errors["FT-402"] == 1
    assert DATA["FT-401"][TRUTH["FT-401"].rows[0] - 1] == "ERR"
    first, last = TRUTH["FT-402"].rows
    assert DATA["FT-402"][first] == "ERR"
    assert DATA["FT-402"][first + 1 : last + 1].is_null().all()
    assert DATA["TT-202"].is_not_null().sum() == ROWS // 10
    first, last = TRUTH["FT-404"].rows
    assert DATA["FT-404"][first : last + 1].is_null().all()
    assert DATA["FT-404"].null_count() == last - first + 1


def test_unjudgeable_channels() -> None:
    assert np.count_nonzero(np.diff(numbers("XV-301"))) == 6
    assert np.count_nonzero(np.diff(numbers("XV-302"))) == 1
    assert set(DATA["ST-501"]) == {"OPEN", "CLOSED"}


def test_shared_freezes_are_where_the_answer_key_says() -> None:
    data, truth = make_shared_dataset()
    for expected in truth:
        first, last = expected.rows
        for name in expected.flagged | expected.also_held:
            assert data[name][first : last + 1].n_unique() == 1, name
        # One row more on either side, and at least one of them moves.
        for rows in ((first - 1, last), (first, last + 1)):
            assert any(data[name][rows[0] : rows[1] + 1].n_unique() > 1 for name in expected.flagged)
    assert data["PT-4"][8_000:9_000].n_unique() == data["PT-5"][8_500:9_500].n_unique() == 1
    assert data["PT-4"][9_000:9_500].n_unique() > 100 < data["PT-5"][8_000:8_500].n_unique()


PHASED, PHASES = make_phased_dataset()


def phased(name: str) -> np.ndarray:
    return PHASED[name].cast(pl.Float64).to_numpy()


def test_periods_cover_the_recording_in_order() -> None:
    rows = [period.rows for period in PHASES.periods]
    assert rows[0][0] == 0 and rows[-1][1] == ROWS - 1
    assert all(before[1] + 1 == after[0] for before, after in zip(rows, rows[1:]))
    assert GAP_ROW in [first for first, _ in rows]
    assert min(last - first + 1 for first, last in rows) == 30


def test_only_a_freeze_or_a_pause_separates_equal_patterns() -> None:
    letters = [period.letter for period in PHASES.periods]
    same = [after.rows[0] for before, after in zip(PHASES.periods, PHASES.periods[1:]) if before.letter == after.letter]
    assert same == [GAP_ROW]
    assert letters == ["A", "B", "C", "D", "A", "B", "A", None, "A", "A", "E", "A", "F", "A"]


def test_every_channel_of_the_phased_recording_has_an_answer() -> None:
    known = PHASES.levels.keys() | PHASES.no_say | set(PHASES.same_signal) | PHASES.alone.keys() | {"MODE"}
    assert set(PHASED.columns[1:]) == known
    assert not PHASES.levels.keys() & PHASES.no_say


def test_same_letter_means_same_levels() -> None:
    patterns = {x: tuple(levels[x] for levels in PHASES.levels.values()) for x in "ABCDEF"}
    assert len(set(patterns.values())) == 6


@pytest.mark.parametrize("name", PHASES.levels)
def test_levels_are_clear_and_in_order(name: str) -> None:
    values, seen = phased(name), {}
    skip = np.zeros(ROWS, bool)
    for channel, (first, last) in (PHASES.glitch, *((c, PHASES.partly_frozen[1]) for c in PHASES.partly_frozen[0])):
        if channel == name:
            skip[first : last + 1] = True
    for period in PHASES.periods:
        if period.letter:
            rows = np.arange(period.rows[0] + MAX_LAG + PHASES.ramps.get(name, 0), period.rows[1] + 1)
            if rows.size:
                seen.setdefault(PHASES.levels[name][period.letter], []).append(values[rows[~skip[rows]]])
    ranges = [(min(v.min() for v in seen[level]), max(v.max() for v in seen[level])) for level in sorted(seen)]
    assert sorted(seen) == list(range(len(ranges))) and len(ranges) > 1
    assert all(high < low - 0.5 for (_, high), (low, _) in zip(ranges, ranges[1:]))


def test_every_new_pattern_shows_in_two_channels_that_work() -> None:
    frozen, (first, last) = PHASES.partly_frozen
    for before, after in zip(PHASES.periods, PHASES.periods[1:]):
        if before.letter and after.letter and before.letter != after.letter:
            row = after.rows[0]
            moved = [n for n, x in PHASES.levels.items() if x[before.letter] != x[after.letter]]
            working = [n for n in moved if not (n in frozen and first <= row <= last)]
            settled = {n: row + MAX_LAG + PHASES.ramps.get(n, 0) for n in working}
            jumps = [n for n in working if abs(phased(n)[settled[n]] - phased(n)[row - 1]) > 0.5]
            assert len(jumps) == len(working) >= 2, row


def test_thrust_falls_all_through_the_firing() -> None:
    first, last = next(period.rows for period in PHASES.periods if period.letter == "E")
    tenths = phased("FT-1")[first + MAX_LAG : last + 1][: 990 // 10 * 10].reshape(10, -1).mean(axis=1)
    assert np.all(np.diff(tenths) < -20) and tenths[-1] > 500


def test_ramps_climb_in_even_steps() -> None:
    first, last = next(period.rows for period in PHASES.periods if period.letter == "F")
    for name, rows in PHASES.ramps.items():
        for start, sign in ((first, 1), (last + 1, -1)):
            values = phased(name)[start - 1 : start + MAX_LAG + rows]
            moving = values[MAX_LAG:-MAX_LAG]
            assert np.all(np.diff(moving) * sign > 0) and abs(values[-1] - values[0]) > 9, name


def test_only_switches_move_in_the_full_freeze() -> None:
    first, last = next(period.rows for period in PHASES.periods if period.letter is None)
    moving = {name for name in PHASED.columns[1:] if PHASED[name][first : last + 1].n_unique() > 1}
    assert moving == {"XV-2", "XV-3"}
    # A few rows of margin, because noise can repeat a value by chance.
    assert all(PHASED[n][first - 10 : last + 11].n_unique() > 1 for n in PHASES.no_say)


def test_partly_frozen_channels_miss_a_change() -> None:
    names, (first, last) = PHASES.partly_frozen
    assert any(first < period.rows[0] <= last for period in PHASES.periods)
    for name in names:
        assert PHASED[name][first : last + 1].n_unique() == 1
    assert PHASED["IT-1"][first : last + 1].n_unique() > 10


def test_lone_changes_and_glitch_are_where_expected() -> None:
    for name, rows in PHASES.alone.items():
        for row in rows:
            jumps = np.flatnonzero(np.abs(np.diff(phased(name)[row - 20 : row + 20])) > 1)
            assert jumps.tolist() == [19], name
    name, (first, last) = PHASES.glitch
    assert np.flatnonzero(phased(name)[:2_000] > 10).tolist() == list(range(first, last + 1))


def test_two_columns_hold_the_same_signal() -> None:
    cm, inches = map(phased, PHASES.same_signal)
    assert np.abs(cm - 2.54 * inches).max() < 0.02


def test_channels_without_a_say_have_no_levels() -> None:
    for name in PHASES.no_say:
        values = np.sort(phased(name))
        assert np.diff(values).max() < 0.1, name
    assert np.ptp(phased("TE-1")) > 50


def test_phased_recording_depends_only_on_the_seed(tmp_path: Path) -> None:
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        write_csv(tmp_path / name, seed, make_phased_dataset)
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes() != (tmp_path / "c").read_bytes()
