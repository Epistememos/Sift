"""Check that freezes and pauses split a recording, by hand and on the recording with known phases."""

from pathlib import Path

import numpy as np
import pytest
from synthetic import make_phased_dataset, write_csv
from test_breaks import MS, ROWS, freeze

from sift.load import load_csv
from sift.phases import PhaseLimits, split_phases
from sift.profile import profile_recording
from sift.shared import SharedFreeze

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

START = (0, "recording_start")


def split(*freezes: SharedFreeze, pauses: dict[int, int] | None = None, **limits: float) -> list[tuple[int, str]]:
    """Split a recording with a row every 10 ms. `pauses` has the milliseconds lost before a row."""
    time_ms = np.arange(ROWS) * 10
    for first, lost in (pauses or {}).items():
        time_ms[first:] += lost
    phases = split_phases(time_ms * MS, freezes, PhaseLimits(**limits))
    # Together they cover every row once.
    assert phases[0].first_row == 0 and phases[-1].last_row == ROWS - 1
    assert all(before.last_row + 1 == after.first_row for before, after in zip(phases, phases[1:]))
    assert [phase.is_frozen for phase in phases] == [phase.reason == "freeze" for phase in phases]
    return [(phase.first_row, phase.reason) for phase in phases]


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


@pytest.mark.parametrize("seed", range(3))
def test_breaks_of_the_phased_recording(seed: int, tmp_path: Path) -> None:
    write_csv(tmp_path / "phases.csv", seed, make_phased_dataset)
    recording = load_csv(tmp_path / "phases.csv")
    phases = split_phases(recording.time_ns, profile_recording(recording).shared_freezes)
    # A freeze of 6 seconds, and a pause of 3.
    expected = [START, (8_000, "freeze"), (8_600, "freeze_end"), (9_000, "pause")]
    assert [(phase.first_row, phase.reason) for phase in phases] == expected
