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
    RATE_HZ,
    ROWS,
    TIME_COLUMN,
    make_dataset,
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
