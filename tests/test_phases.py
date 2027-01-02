"""Check how a recording is split, by hand and on the recording with known phases."""

from pathlib import Path

import numpy as np
import pytest
from synthetic import MAX_LAG, PERIODS, RAMPS, make_phased_dataset, write_csv
from test_breaks import MS, ROWS, freeze

from sift.columns import Change, Column, read_columns
from sift.levels import shortest_rows
from sift.load import Recording, load_csv
from sift.phases import Phase, PhaseLimits, split_phases
from sift.profile import profile_recording
from sift.shared import SharedFreeze

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

START = (0, "recording_start")


def split_all(
    *freezes: SharedFreeze,
    pauses: dict[int, int] | None = None,
    switches: dict[str, list[int]] | None = None,
    **limits: float,
) -> tuple[Phase, ...]:
    """Split a recording with a row every 10 ms.

    `pauses` has the milliseconds lost before a row, and `switches` the rows where each on/off column changes.
    """
    time_ms = np.arange(ROWS) * 10
    rows = np.arange(ROWS)
    columns = tuple(Column(n, np.searchsorted(x, rows, side="right") % 2) for n, x in (switches or {}).items())
    for first, lost in (pauses or {}).items():
        time_ms[first:] += lost
    phases = split_phases(time_ms * MS, freezes, columns, PhaseLimits(**limits))
    # Together they cover every row once.
    assert phases[0].first_row == 0 and phases[-1].last_row == ROWS - 1
    assert all(before.last_row + 1 == after.first_row for before, after in zip(phases, phases[1:]))
    assert [phase.is_frozen for phase in phases] == [phase.reason == "freeze" for phase in phases]
    return phases


def split(*freezes: SharedFreeze, **options) -> list[tuple[int, str]]:
    return [(phase.first_row, phase.reason) for phase in split_all(*freezes, **options)]


def test_recording_without_breaks_is_one_phase() -> None:
    assert split() == [START]
    assert split_phases(np.array([], np.int64)) == ()


def test_full_freeze_is_cut_out() -> None:
    assert split(freeze(400, 599, "ab")) == [START, (400, "freeze"), (600, "freeze_end")]
    assert split(freeze(400, 999, "ab")) == [START, (400, "freeze")]
    assert split(freeze(0, 399, "ab")) == [(0, "freeze"), (400, "freeze_end")]


def test_channels_that_were_not_flagged_count_as_frozen() -> None:
    assert split(freeze(400, 599, "a", "b")) == [START, (400, "freeze"), (600, "freeze_end")]


def test_partial_freeze_does_not_split() -> None:
    assert split(freeze(400, 599, "ab", changed="c")) == [START]
    assert split(freeze(400, 599, on_off="xy")) == [START]


def test_freeze_of_one_measurement_does_not_split() -> None:
    assert split(freeze(400, 599, "a", on_off="x")) == [START]
    assert len(split(freeze(400, 599, "a", on_off="x"), min_frozen=1)) == 3


def test_freezes_that_overlap_are_one() -> None:
    both = freeze(400, 599, "ab", "cd"), freeze(500, 699, "cd", "ab")
    assert split(*both) == [START, (400, "freeze"), (700, "freeze_end")]


# With rows every 10 ms, 1 second is also 100 usual steps.
@pytest.mark.parametrize("lost_ms, expected", [(989, [START]), (990, [START, (300, "pause")])])
def test_pause_ends_a_phase(lost_ms: int, expected: list[tuple[int, str]]) -> None:
    assert split(pauses={300: lost_ms}) == expected


def test_pause_inside_a_freeze_does_not_split_it() -> None:
    assert split(freeze(400, 599, "ab"), pauses={500: 5_000}) == [START, (400, "freeze"), (600, "freeze_end")]


def test_change_in_any_column_starts_a_phase() -> None:
    phases = split_all(switches={"a": [300, 600], "b": [450]})
    assert [(phase.first_row, phase.reason) for phase in phases] == [START, *((r, "change") for r in (300, 450, 600))]
    assert [phase.changes for phase in phases[1:3]] == [(Change(300, "a", 300),), (Change(450, "b", 450),)]


# Less than 0.1 s apart, which is 10 rows, counts as one change.
def test_close_changes_start_one_phase() -> None:
    phases = split_all(switches={"a": [309], "b": [300]})
    assert [phase.first_row for phase in phases] == [0, 300]
    assert [change.column for change in phases[1].changes] == ["b", "a"]
    assert split(switches={"a": [310], "b": [300]}) == [START, (300, "change"), (310, "change")]


def test_series_of_close_changes_is_not_one() -> None:
    found = split(switches={name: [300 + 6 * i] for i, name in enumerate("abcd")})
    assert found == [START, (300, "change"), (312, "change")]


def test_change_just_after_a_break_belongs_to_it() -> None:
    phases = split_all(switches={"a": [509]}, pauses={500: 5_000})
    assert [(phase.first_row, phase.reason) for phase in phases] == [START, (500, "pause")]
    assert phases[1].changes == (Change(509, "a", 509),)
    assert split(switches={"a": [510]}, pauses={500: 5_000}) == [START, (500, "pause"), (510, "change")]


def test_change_just_before_a_pause_starts_its_own_phase() -> None:
    assert split(switches={"a": [497]}, pauses={500: 5_000}) == [START, (497, "change"), (500, "pause")]


def test_change_during_a_pause_belongs_to_it() -> None:
    phases = split_all(switches={"a": [495], "b": [500]}, pauses={500: 5_000})
    assert [(phase.first_row, phase.reason) for phase in phases] == [START, (495, "change"), (500, "pause")]
    assert [change.column for change in phases[2].changes] == ["b"]


def test_short_stop_on_the_way_is_not_the_start() -> None:
    # It stops for 15 rows, less than the 0.25 s of a still moment.
    values = np.interp(np.arange(ROWS), (400, 420, 435, 455), (0, 3, 3, 10))
    values += np.random.default_rng(0).normal(0, 0.01, ROWS)
    columns = (Column("a", (values > 7).astype(int), values),)
    _, phase = split_phases(np.arange(ROWS) * 10 * MS, columns=columns)
    assert 400 <= phase.first_row <= 402 and phase.changes[0].reached > 440


def test_changes_in_a_full_freeze_start_nothing() -> None:
    found = split(freeze(400, 599, "ab"), switches={"x": [450, 520, 560]})
    assert found == [START, (400, "freeze"), (600, "freeze_end")]


@pytest.fixture(scope="module", params=range(3))
def phased(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[Recording, tuple]:
    path = tmp_path_factory.mktemp("phased") / "phases.csv"
    write_csv(path, request.param, make_phased_dataset)
    recording = load_csv(path)
    return recording, profile_recording(recording).shared_freezes


def split_on(phased: tuple[Recording, tuple], *names: str) -> list[tuple[int, str]]:
    recording, freezes = phased
    columns = read_columns(recording.channels, list(names), shortest_rows(recording.time_ns))
    return [(phase.first_row, phase.reason) for phase in split_phases(recording.time_ns, freezes, columns)]


# A freeze of 6 seconds, and a pause of 3.
BREAKS = [START, (8_000, "freeze"), (8_600, "freeze_end"), (9_000, "pause")]


def test_breaks_of_the_phased_recording(phased: tuple[Recording, tuple]) -> None:
    assert split_on(phased) == BREAKS


def test_text_column_gives_the_answer_key(phased: tuple[Recording, tuple]) -> None:
    found = split_on(phased, "MODE")
    assert [row for row, _ in found] == [period.rows[0] for period in PERIODS]
    assert [(row, reason) for row, reason in found if reason != "change"] == BREAKS


@pytest.mark.parametrize(
    "name, rows",
    [
        ("XV-1", [2_000, 6_000, 7_000, 7_030]),
        ("FT-1", [9_500, 10_500]),  # the thrust falls all through the firing
        ("IT-1", [2_000, 3_500, 5_000, 6_000, 7_000, 7_030]),
        # Frozen from 4,500 to 5,299, so its change at 5,000 only shows at 5,300.
        ("PT-1", [2_000, 5_300, 6_000, 7_000, 7_030]),
    ],
)
def test_one_column_finds_its_own_changes(phased: tuple[Recording, tuple], name: str, rows: list[int]) -> None:
    found = [row for row, reason in split_on(phased, name) if reason == "change"]
    assert len(found) == len(rows)
    assert all(0 <= row - expected <= MAX_LAG for row, expected in zip(found, rows)), found


def test_slow_column_starts_where_it_begins_to_move(phased: tuple[Recording, tuple]) -> None:
    found = [row for row, reason in split_on(phased, "RT-1") if reason == "change"]
    assert len(found) == 2
    # Far less than the 60 rows that it needs to arrive.
    assert RAMPS["RT-1"][0] == 60
    assert all(0 <= row - expected <= MAX_LAG + 3 for row, expected in zip(found, (10_800, 11_600))), found
