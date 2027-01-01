"""Check how shared freezes and pauses split a recording, against cases worked out by hand."""

import numpy as np
import pytest

from sift.breaks import find_pauses, held_rows
from sift.phases import PhaseLimits, Split, Switch, split_phases
from sift.shared import Group, SharedFreeze

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

ROWS = 1_000
MS = 10**6


def freeze(first: int, last: int, flagged: str = "", also_held: str = "", changed: str = "", on_off: str = ""):
    """Return a shared freeze. Each letter is a channel."""
    measurements = Group(tuple(flagged), tuple(also_held), dict.fromkeys(changed, 9), ())
    return SharedFreeze(first, last, 1.0, 0, 0, measurements, Group(tuple(on_off), (), {}, ()), {})


def split(
    changes: dict[str, list[int]],
    *freezes: SharedFreeze,
    held: dict[str, tuple[int, int]] | None = None,
    pauses: dict[int, int] | None = None,
    min_rows: int = 10,
    **limits: float,
) -> Split:
    """Split a recording of channels that go up and down at the given rows.

    `held` has the rows where a channel keeps one value, and `pauses` the milliseconds lost before a row.
    """
    row = np.arange(ROWS)
    levels = {name: np.searchsorted(rows, row, side="right") % 2 for name, rows in changes.items()}
    # Each channel has its own noise, or they would all be the same signal.
    noise = np.random.default_rng(0)
    values = {name: level + noise.normal(0, 0.01, ROWS) for name, level in levels.items()}
    for name, (first, last) in (held or {}).items():
        levels[name][first : last + 1], values[name][first : last + 1] = levels[name][first], values[name][first]
    time_ms = row * 10
    for first, lost in (pauses or {}).items():
        time_ms[first:] += lost
    return split_phases(values, levels, time_ms * MS, min_rows, freezes, PhaseLimits(**limits))


def phases(found: Split) -> list[tuple[int, str]]:
    return [(phase.first_row, phase.reason) for phase in found.phases]


START = (0, "recording_start")


def test_full_freeze_is_cut_out() -> None:
    hold = {"a": (400, 599), "b": (400, 599)}
    # The switches move in the freeze, and both measurements jump when it ends.
    found = split({"a": [500], "b": [500], "x": [450], "y": [450]}, freeze(400, 599, "ab"), held=hold)
    assert phases(found) == [START, (400, "freeze"), (600, "freeze_end")]
    assert [phase.is_frozen for phase in found.phases] == [False, True, False]
    assert found.phases[1].last_row == 599 and found.phases[2].last_row == ROWS - 1
    assert found.unused == ()


def test_channels_that_were_not_flagged_count_as_frozen() -> None:
    hold = {"a": (400, 599), "b": (400, 599)}
    found = split({"a": [], "b": []}, freeze(400, 599, "a", "b"), held=hold)
    assert phases(found) == [START, (400, "freeze"), (600, "freeze_end")]


def test_freeze_of_one_measurement_is_not_cut_out() -> None:
    hold = {"a": (400, 599)}
    assert phases(split({"a": []}, freeze(400, 599, "a", on_off="x"), held=hold)) == [START]
    assert len(split({"a": []}, freeze(400, 599, "a", on_off="x"), held=hold, min_frozen=1).phases) == 3


def test_freeze_up_to_the_end_or_from_the_start() -> None:
    hold = {"a": (400, 999), "b": (400, 999)}
    assert phases(split({"a": [], "b": []}, freeze(400, 999, "ab"), held=hold)) == [START, (400, "freeze")]
    hold = {"a": (0, 399), "b": (0, 399)}
    found = split({"a": [], "b": []}, freeze(0, 399, "ab"), held=hold)
    assert phases(found) == [(0, "freeze"), (400, "freeze_end")]


def test_freezes_that_overlap_are_one() -> None:
    hold = dict.fromkeys("abcd", (400, 699))
    found = split(dict.fromkeys("abcd", []), freeze(400, 599, "ab", "cd"), freeze(500, 699, "cd", "ab"), held=hold)
    assert phases(found) == [START, (400, "freeze"), (700, "freeze_end")]


def test_last_channels_to_recover_start_nothing() -> None:
    # Both hold for 30 rows more than the part that all channels share.
    hold = {"a": (400, 629), "b": (400, 629), "c": (400, 599)}
    found = split({"a": [500], "b": [500], "c": []}, freeze(400, 599, "abc"), held=hold)
    assert phases(found) == [START, (400, "freeze"), (600, "freeze_end")] and found.unused == ()


def test_partial_freeze_hides_the_jump_of_its_channels() -> None:
    hold = {"a": (400, 599), "b": (400, 599)}
    changes = {"a": [500], "b": [500], "c": []}
    assert phases(split(changes, held=hold)) == [START, (600, "change")]
    found = split(changes, freeze(400, 599, "a", "b", changed="c"), held=hold)
    assert phases(found) == [START] and found.unused == ()


def test_switches_that_froze_with_a_measurement_have_no_say() -> None:
    hold = dict.fromkeys("axy", (400, 599))
    changes = {"a": [500], "x": [500], "y": [500], "c": []}
    assert phases(split(changes, freeze(400, 599, "a", changed="c", on_off="xy"), held=hold)) == [START]


def test_others_still_start_phases_in_a_partial_freeze() -> None:
    hold = {"a": (400, 599), "b": (400, 599)}
    changes = {"a": [800], "b": [800], "c": [500], "d": [501]}
    found = split(changes, freeze(400, 599, "ab", changed="cd"), held=hold)
    assert phases(found) == [START, (501, "change"), (800, "change")]


def test_frozen_channels_do_not_count_for_how_many_must_agree() -> None:
    # 30 channels need 3 to agree, and the 15 that still work need 2.
    names = [chr(ord("a") + i) for i in range(26)] + list("ABCD")
    changes = dict.fromkeys(names, []) | {"a": [200, 500], "b": [200, 500]}
    frozen = "".join(names[15:])
    found = split(changes, freeze(400, 599, frozen, changed="ab"), held=dict.fromkeys(frozen, (400, 599)))
    assert found.needed == 3 and phases(found) == [START, (500, "change")]


def test_switches_that_hold_together_stay_in() -> None:
    hold = {"x": (400, 599), "y": (400, 599)}
    found = split({"x": [500], "y": [500], "a": []}, freeze(400, 599, changed="a", on_off="xy"), held=hold)
    assert phases(found) == [START, (600, "change")]


@pytest.mark.parametrize("held", [(400, 599), (380, 640), (0, 999)])
def test_held_rows(held: tuple[int, int]) -> None:
    values = np.arange(ROWS, dtype=float)
    values[held[0] : held[1] + 1] = 5_000
    assert held_rows(values, 400, 599) == held
    values[[400, 450]] = np.nan
    assert held_rows(values, 400, 599) == held


# Pauses


@pytest.mark.parametrize(
    "step_ms, pause_ms, found", [(1, 999, []), (1, 1_000, [5]), (100, 9_999, []), (100, 10_000, [5])]
)
def test_shortest_pause(step_ms: int, pause_ms: int, found: list[int]) -> None:
    time_ms = np.arange(50) * step_ms
    time_ms[5:] += pause_ms - step_ms
    assert find_pauses(time_ms * MS, 1, 100).tolist() == found


@pytest.mark.parametrize("rows", [0, 1])
def test_too_short_for_a_pause(rows: int) -> None:
    assert find_pauses(np.zeros(rows, np.int64), 1, 100).size == 0


def test_pause_ends_a_phase() -> None:
    found = split({"a": [], "b": []}, pauses={300: 5_000})
    assert phases(found) == [START, (300, "pause")]
    assert found.phases[0].last_row == 299 and found.phases[1].started_by == ()


@pytest.mark.parametrize("lost_ms, expected", [(989, []), (990, [300])])
def test_default_limits_of_a_pause(lost_ms: int, expected: list[int]) -> None:
    # With rows every 10 ms, 1 second is also 100 usual steps.
    assert [first for first, _ in phases(split({"a": []}, pauses={300: lost_ms}))[1:]] == expected


def test_changes_on_both_sides_of_a_pause_are_not_together() -> None:
    found = split({"a": [299], "b": [303]}, pauses={300: 5_000}, min_rows=3)
    assert phases(found) == [START, (300, "pause")]
    assert found.unused == (Switch(299, "a"), Switch(303, "b"))


def test_change_during_a_pause_is_left_out() -> None:
    found = split({"a": [300], "b": [300]}, pauses={300: 5_000})
    assert phases(found) == [START, (300, "pause")] and found.unused == ()


@pytest.mark.parametrize("row, expected", [(309, []), (310, [310]), (590, [590]), (591, [])])
def test_shortest_phase_next_to_a_pause(row: int, expected: list[int]) -> None:
    found = split({"a": [row], "b": [row]}, pauses={300: 5_000, 600: 5_000})
    assert [first for first, reason in phases(found) if reason == "change"] == expected


def test_pause_inside_a_freeze_does_not_split_it() -> None:
    hold = {"a": (400, 599), "b": (400, 599)}
    found = split({"a": [], "b": []}, freeze(400, 599, "ab"), held=hold, pauses={500: 5_000})
    assert phases(found) == [START, (400, "freeze"), (600, "freeze_end")]
