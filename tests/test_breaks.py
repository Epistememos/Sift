"""Check how freezes and pauses are found, against cases worked out by hand."""

import numpy as np
import pytest

from sift.breaks import find_pauses, held_rows, hide_frozen
from sift.levels import UNKNOWN
from sift.shared import Group, SharedFreeze

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

ROWS = 1_000
MS = 10**6


def freeze(first: int, last: int, flagged: str = "", also_held: str = "", changed: str = "", on_off: str = ""):
    """Return a shared freeze. Each letter is a channel."""
    measurements = Group(tuple(flagged), tuple(also_held), dict.fromkeys(changed, 9), ())
    return SharedFreeze(first, last, 1.0, 0, 0, measurements, Group(tuple(on_off), (), {}, ()), {})


def hidden(freeze: SharedFreeze, held: dict[str, tuple[int, int]], frozen: tuple[int, int] = (0, -1)) -> dict:
    """Return the first and last row where each channel is hidden. `held` has the rows where it keeps one value."""
    row = np.arange(ROWS)
    values = {name: np.where((row >= first) & (row <= last), 5_000.0, row) for name, (first, last) in held.items()}
    levels = {name: np.ones(ROWS, int) for name in held}
    found = hide_frozen(levels, values, (freeze,), (row >= frozen[0]) & (row <= frozen[1]))
    assert all(np.all(level == 1) for level in levels.values())  # the input is not changed
    rows = {name: np.flatnonzero(level == UNKNOWN) for name, level in found.items()}
    assert all(np.all(np.diff(hole) == 1) for hole in rows.values())
    return {name: (int(hole[0]), int(hole[-1])) for name, hole in rows.items() if hole.size}


def test_channels_are_hidden_until_they_recover() -> None:
    held = {"a": (400, 629), "b": (380, 599), "x": (400, 610), "c": (0, -1)}
    found = hidden(freeze(400, 599, "a", "b", changed="c", on_off="x"), held)
    assert found == {"a": (400, 629), "b": (380, 599), "x": (400, 610)}


def test_every_channel_is_hidden_in_a_full_freeze() -> None:
    held = {"a": (400, 629), "b": (400, 599), "x": (0, -1)}
    found = hidden(freeze(400, 599, "ab"), held, frozen=(400, 599))
    assert found == {"a": (400, 629), "b": (400, 599), "x": (400, 599)}


def test_switches_that_hold_together_are_not_hidden() -> None:
    assert hidden(freeze(400, 599, also_held="a", on_off="xy"), dict.fromkeys("axy", (400, 599))) == {}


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
