"""Check which freezes are grouped, at the exact limit, and what is said about the other channels."""

import numpy as np
import polars as pl
import pytest
from synthetic import ROWS, TIME_COLUMN, make_dataset, make_shared_dataset

from sift.load import Recording, to_nanoseconds
from sift.profile import Profile, profile_recording
from sift.settings import Settings
from sift.faults import Faults, Stretch
from sift.shared import ChannelTrace, Group, count_changes, group_stretches, sort_channels, trace_changes

pytestmark = pytest.mark.filterwarnings("error")


def profile(data: pl.DataFrame, **options: float) -> Profile:
    text = data[TIME_COLUMN]
    recording = Recording(to_nanoseconds(text), text, data.drop(TIME_COLUMN))
    return profile_recording(recording, Settings(**options))


def profile_values(**channels: np.ndarray) -> Profile:
    """Profile readings at 100 Hz. NaN is a missing cell."""
    cells = {name: np.char.mod("%.6f", values) for name, values in channels.items()}
    size = len(next(iter(cells.values())))
    return profile(pl.DataFrame({TIME_COLUMN: np.char.mod("%.2f", np.arange(size) / 100), **cells}))


def noise(seed: int, size: int = 6_000) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=size)


def frozen(seed: int, first: int, last: int) -> np.ndarray:
    values = noise(seed)
    values[first : last + 1] = values[first]
    return values


def group(*stretches: tuple[int, int], max_difference: float = 0.1) -> list[list[int]]:
    first_rows, last_rows = np.array(stretches, dtype=np.int64).reshape(-1, 2).T
    return [members.tolist() for members in group_stretches(first_rows, last_rows, max_difference)]


# The synthetic recordings


@pytest.mark.parametrize("seed", range(5))
def test_every_shared_freeze_matches_the_answer_key(seed: int) -> None:
    data, truth = make_shared_dataset(seed)
    freezes = profile(data).shared_freezes
    assert len(freezes) == len(truth) == 3
    for freeze, expected in zip(freezes, truth):
        assert set(freeze.stretches) == expected.flagged
        assert {*freeze.measurements.flagged, *freeze.on_off.flagged} == expected.flagged
        assert set(freeze.measurements.also_held) == expected.also_held
        assert freeze.measurements.share_held == pytest.approx(expected.share_held)
        if seed == 0:  # with other seeds, the reading after a freeze can be equal by chance
            assert (freeze.first_row, freeze.last_row) == expected.rows


def test_every_channel_is_accounted_for() -> None:
    data, _ = make_shared_dataset()
    everything, partial, switches = profile(data).shared_freezes
    assert (everything.start_spread_rows, everything.end_spread_rows) == (35, 35)
    assert (partial.start_spread_rows, partial.end_spread_rows) == (20, 20)
    assert everything.duration_s == pytest.approx(9.64, abs=0.01)
    assert not everything.measurements.changed
    assert set(everything.on_off.changed) == {"XV-1", "XV-2", "XV-3"}
    assert set(partial.measurements.changed) == {"TT-1", *(f"PT-{i}" for i in range(4, 9))}
    assert set(switches.on_off.changed) == {"XV-3"}
    # Counted again without Sift.
    for freeze in (everything, partial, switches):
        for name, count in (freeze.measurements.changed | freeze.on_off.changed).items():
            cells = data[name][freeze.first_row : freeze.last_row + 1].cast(pl.Float64).to_numpy()
            assert count == np.count_nonzero(np.diff(cells))
        # The row number and the constant channel say nothing about a freeze.
        for channels in (freeze.measurements, freeze.on_off):
            named = {*channels.flagged, *channels.also_held, *channels.changed, *channels.not_judged}
            assert not {"row", "PT-9"} & named


def test_unrelated_freezes_are_not_grouped() -> None:
    result = profile(make_shared_dataset()[0])
    grouped = {(name, stretch) for freeze in result.shared_freezes for name, stretch in freeze.stretches.items()}
    found = {channel.name: channel.faults.stuck for channel in result.channels}
    alone = [(name, s.first_row, s.last_row) for name, all_ in found.items() for s in all_ if (name, s) not in grouped]
    assert alone == [("PT-4", 8_000, 8_999), ("PT-5", 8_500, 9_499)]
    # The first recording has four freezes, all at different times.
    assert profile(make_dataset()[0]).shared_freezes == ()


def test_the_limit_comes_from_the_settings() -> None:
    data, _ = make_shared_dataset()
    assert [len(freeze.stretches) for freeze in profile(data).shared_freezes] == [8, 3, 2]
    assert [len(f.stretches) for f in profile(data, together_max_difference=0.0001).shared_freezes] == []


# Which stretches go together


@pytest.mark.parametrize(
    ("other", "together"),
    [
        ((1_000, 1_999), True),
        ((1_100, 1_999), False),  # 100 rows, but the shorter one only allows 90
        ((1_090, 1_999), True),
        ((1_091, 1_999), False),
        ((1_000, 1_909), True),
        ((1_000, 1_908), False),
        ((900, 1_999), True),
        ((899, 1_999), False),
        ((1_000, 2_099), True),
        ((1_000, 2_100), False),
        ((900, 2_099), True),  # each side has its own limit
        ((1_500, 2_499), False),
        ((2_000, 2_999), False),
    ],
)
def test_limit_at_both_ends(other: tuple[int, int], together: bool) -> None:
    expected = [[0, 1]] if together else []
    assert group((1_000, 1_999), other) == group(other, (1_000, 1_999)) == expected


def test_freezes_are_compared_with_one_reference_and_not_in_a_chain() -> None:
    chain = [(1_000 + 80 * i, 1_999 + 80 * i) for i in range(5)]
    assert group(*chain) == [[0, 1, 2], [3, 4]]


def test_stretches_left_over_by_a_group_are_not_grouped_by_default() -> None:
    # The last two both match the third one, which already has a group, but not each other.
    taken = [(920, 1_919), (880, 1_939), (920, 2_039), (960, 1_939)]
    assert group(*taken, (980, 2_079), (840, 2_079)) == [[0, 1, 2, 3]]


def test_two_groups_at_different_times() -> None:
    assert group((0, 99), (500, 599), (0, 99), (501, 599), (200, 299)) == [[0, 2], [1, 3]]
    assert group() == group((0, 99)) == []


@pytest.mark.parametrize("seed", range(5))
def test_groups_of_random_stretches(seed: int) -> None:
    rng = np.random.default_rng(seed)
    first_rows = rng.integers(0, 2_000, 300)
    last_rows = first_rows + rng.integers(20, 400, 300)
    lengths = last_rows - first_rows + 1
    allowed = 0.1 * np.minimum.outer(lengths, lengths)
    match = (abs(np.subtract.outer(first_rows, first_rows)) <= allowed) & (
        abs(np.subtract.outer(last_rows, last_rows)) <= allowed
    )
    groups = group_stretches(first_rows, last_rows, 0.1)
    members = np.concatenate(groups)
    assert len(groups) > 10 and np.unique(members).size == members.size
    for positions in groups:
        assert match[np.ix_(positions, positions)].all(axis=1).any()  # one of them matches all the others
    alone = np.setdiff1d(np.arange(300), members)
    assert match[np.ix_(alone, alone)].sum() == alone.size  # each one only matches itself


# What the other channels did


def test_count_changes_with_missing_cells() -> None:
    nan = np.nan
    values = np.array([1, 1, nan, 2, 2, nan, nan, nan, 3, 1, 1, nan])
    changes = trace_changes(values)
    assert changes.tolist() == [1, 1, 0, 2, 1, 0, 0, 0, 2, 2, 1, 0]
    parts = {(0, 12): (7, 3), (0, 2): (2, 0), (2, 5): (2, 0), (5, 8): (0, 0), (7, 9): (1, 0), (8, 10): (2, 1)}
    for (start, end), expected in parts.items():
        assert count_changes(changes[start:end]) == expected
    assert trace_changes(np.full(3, nan)).tolist() == [0, 0, 0]
    assert trace_changes(np.array([5.0])).tolist() == [1]


def test_holding_only_counts_when_it_is_unusual() -> None:
    def channel(name: str, usual: float | None, *changes: int, kind: str = "measurement") -> ChannelTrace:
        """`usual` is the length of the channel's typical stretch, and None if it cannot be assessed."""
        longest = Stretch(0, 99, 1, 0, 100, usual and 100 / usual, None, None, False)
        return ChannelTrace(name, kind, np.array([2, *changes, 2], dtype=np.uint8), Faults((), longest))

    held = [1] * 99
    channels = [
        channel("stuck", 1, *held, 1),
        channel("moved", 5, *held[:93], *[2] * 7),
        channel("long", 5, *held, 1),
        channel("short", 5, *held, 0),
        channel("unknown", None, *held, 1),
        channel("one", 0.01, 1, *[0] * 99),
        channel("switch", None, 1, 1, *[0] * 98, kind="on_off"),
        channel("one switch", None, 1, *[0] * 99, kind="on_off"),
    ]
    result = sort_channels(channels, {"stuck"}, (1, 100), min_score=20)
    assert result == Group(
        ("stuck",), ("long", "switch"), {"moved": 7}, ("short", "unknown", "one", "one switch")
    )
    result = sort_channels(channels[:4], {"stuck"}, (1, 100), min_score=20)
    assert result.share_held == pytest.approx(2 / 3)
    assert Group((), (), {}, ("a",)).share_held is None


def test_channel_that_cannot_be_assessed_only_counts_when_it_moves() -> None:
    steps = np.repeat([1.0, 2.0, 3.0, 4.0], 1_500)
    result = profile_values(a=frozen(0, 2_000, 2_900), b=frozen(1, 2_000, 2_900), steps=steps)
    assert result.shared_freezes[0].measurements.not_judged == ("steps",)
    result = profile_values(a=frozen(0, 1_000, 1_900), b=frozen(1, 1_000, 1_900), steps=steps)
    assert result.shared_freezes[0].measurements.changed == {"steps": 1}


def test_slow_and_silent_channels() -> None:
    slow, silent = frozen(1, 2_000, 2_999), noise(2)
    slow[np.arange(6_000) % 10 != 0] = np.nan
    silent[1_500:3_500] = np.nan
    (freeze,) = profile_values(fast=frozen(0, 2_000, 2_999), slow=slow, silent=silent).shared_freezes
    assert freeze.measurements.flagged == ("fast", "slow")
    assert freeze.measurements.not_judged == ("silent",)
    assert (freeze.first_row, freeze.last_row) == (2_000, 2_990)
    assert (freeze.start_spread_rows, freeze.end_spread_rows) == (0, 9)


def test_freezes_up_to_the_ends_of_the_file() -> None:
    result = profile_values(
        a=frozen(0, 0, 999), b=frozen(1, 0, 999), **{name: frozen(i, 5_000, 5_999) for i, name in enumerate("cde", 2)}
    )
    # In time order, although the second one has more channels.
    assert [(f.first_row, f.last_row, tuple(f.stretches)) for f in result.shared_freezes] == [
        (0, 999, ("a", "b")),
        (5_000, 5_999, ("c", "d", "e")),
    ]


def test_kinds_of_channels() -> None:
    row = np.arange(6_000.0)
    result = profile_values(
        noise=noise(0), switch=row // 100 % 2, dead=np.full(6_000, 7.0), counter=10 * row, down=5 - 0.1 * row,
        steps=row // 100, late=np.where(row < 1, 0, row + 5), empty=np.full(6_000, np.nan),
    )  # fmt: skip
    assert {channel.name: channel.kind for channel in result.channels} == {
        "noise": "measurement",
        "switch": "on_off",
        "dead": "constant",
        "counter": "counter",
        "down": "counter",
        "steps": "measurement",
        "late": "measurement",
        "empty": None,
    }
    assert result.shared_freezes == ()
