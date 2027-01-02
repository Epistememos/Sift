"""Check how freezes and pauses are found, against cases worked out by hand."""

import numpy as np
import pytest

from sift.breaks import find_pauses
from sift.shared import Group, SharedFreeze

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

ROWS = 1_000
MS = 10**6


def freeze(first: int, last: int, flagged: str = "", also_held: str = "", changed: str = "", on_off: str = ""):
    """Return a shared freeze. Each letter is a channel."""
    measurements = Group(tuple(flagged), tuple(also_held), dict.fromkeys(changed, 9), ())
    return SharedFreeze(first, last, 1.0, 0, 0, measurements, Group(tuple(on_off), (), {}, ()), {})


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
