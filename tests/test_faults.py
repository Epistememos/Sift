"""Check the fault rules against the synthetic answer key, at their exact limits, and on awkward channels."""

import numpy as np
import pytest
from synthetic import ROWS, TIME_COLUMN, make_dataset

from sift.faults import Faults, compare_runs, find_faults, find_runs, typical_run
from sift.load import Cells, parse_cells, to_nanoseconds
from sift.settings import Settings

pytestmark = pytest.mark.filterwarnings("error")

SECOND = 10**9


def check(
    values: np.ndarray, errors: object = (), blanks: object = (), rate_hz: float = 100, **options: float
) -> Faults:
    """Run the checks on readings at a steady rate. `errors` and `blanks` select rows."""
    values = np.array(values, dtype=float)
    is_error = np.zeros(values.size, dtype=bool)
    if not isinstance(errors, tuple):
        is_error[errors] = True
    if not isinstance(blanks, tuple):
        values[blanks] = np.nan
    values[is_error] = np.nan
    times = np.round(np.arange(values.size) * SECOND / rate_hz).astype(np.int64)
    return find_faults(times, Cells(values, is_error, {}, {}), Settings(**options))


def noise(size: int = 12_000, seed: int = 0) -> np.ndarray:
    """Readings that never repeat."""
    return np.random.default_rng(seed).normal(size=size)


def frozen(first: int, count: int, size: int = 12_000) -> np.ndarray:
    values = noise(size)
    values[first : first + count] = values[first]
    return values


def rows(faults: Faults) -> list[tuple[int, int]]:
    return [(stretch.first_row, stretch.last_row) for stretch in faults.stuck]


# The synthetic recording


@pytest.mark.parametrize("seed", range(5))
def test_every_channel_matches_the_answer_key(seed: int) -> None:
    data, truth = make_dataset(seed)
    times = to_nanoseconds(data[TIME_COLUMN])
    found = {name: find_faults(times, parse_cells(data[name])) for name in truth}
    assert {name: set(faults.flags) for name, faults in found.items()} == {
        name: set(expected.findings) for name, expected in truth.items()
    }
    if seed == 0:  # with other seeds, the reading after a freeze can be equal by chance
        for name, expected in truth.items():
            if expected.rows:
                evidence = [*found[name].stuck, *found[name].silences] or [found[name].longest]
                assert [(e.first_row, e.last_row) for e in evidence] == [expected.rows], name


# Stretches, by hand


def test_runs_by_hand() -> None:
    starts, lengths = find_runs(np.array([5.0, 5, 7, 5, 5, 5]))
    assert (starts.tolist(), lengths.tolist()) == ([0, 2, 3], [2, 1, 3])
    starts, lengths = find_runs(np.array([5.0]))
    assert (starts.tolist(), lengths.tolist()) == ([0], [1])


def test_typical_run_follows_readings_not_stretches() -> None:
    # Of 20 readings, 4 are in stretches of 1 and 16 in stretches of 8.
    assert typical_run(np.array([1, 1, 1, 1, 8, 8])) == 8


def test_score_and_lead_by_hand() -> None:
    # Without the 60, a typical reading is in a stretch of 2, and the longest is 3.
    scores, leads = compare_runs(np.array([1, 2, 60, 2, 3, 2]))
    assert scores.tolist() == [0.5, 1, 30, 1, 1.5, 1]
    assert leads.tolist() == [1 / 60, 2 / 60, 20, 2 / 60, 3 / 60, 2 / 60]


# The limits. In noise, a freeze of n readings scores n.


def test_evidence_of_a_freeze() -> None:
    values = frozen(4_000, 500)
    faults = check(values)
    assert faults.flags == ("suspected_stuck",)
    (stretch,) = faults.stuck
    assert stretch == faults.longest
    assert (stretch.first_row, stretch.last_row, stretch.repeats) == (4_000, 4_499, 500)
    assert stretch.duration_s == pytest.approx(4.99)
    assert (stretch.value, stretch.score, stretch.lead) == (values[4_000], 500, 500)
    assert not stretch.after_error


@pytest.mark.parametrize(
    ("rate_hz", "repeats", "flags"),
    [
        # At least 1 s: 101 readings at 100 Hz span exactly 1 s.
        (100, 100, ()),
        (100, 101, ("suspected_stuck",)),
        # At least 20 repeats when no other stretch comes close.
        (1, 19, ()),
        (1, 20, ("suspected_stuck",)),
        (100, 999, ("suspected_stuck",)),
        (100, 1_000, ("strongly_suspected_stuck",)),
    ],
)
def test_limits_on_time_and_score(rate_hz: float, repeats: int, flags: tuple[str, ...]) -> None:
    assert check(frozen(4_000, repeats), rate_hz=rate_hz).flags == flags


def test_limit_on_lead() -> None:
    values = frozen(4_000, 40)
    values[8_000:8_010] = values[8_000]
    assert check(values, rate_hz=1).flags == ("suspected_stuck",)  # 40 is 4 times 10
    values[8_000:8_011] = values[8_000]
    assert check(values, rate_hz=1).flags == ()
    # From a score of 100, other long stretches do not matter.
    values[4_000:4_100] = values[8_000:8_099] = 3
    assert rows(check(values, rate_hz=1)) == [(4_000, 4_099)]


def test_limit_on_changes() -> None:
    ten_changes = np.repeat(np.arange(11.0), 5)
    assert check(ten_changes).flags == ()
    assert check(ten_changes[5:]).flags == ("not_assessable",)
    assert check(ten_changes[5:]).longest.score is None


def test_limits_come_from_the_settings() -> None:
    values = frozen(4_000, 500)
    assert check(values, stuck_min_seconds=10).flags == ()
    assert check(values, stuck_score=501, stuck_alone_score=501).flags == ()
    assert check(values, stuck_score=501, stuck_alone_lead=501).flags == ()
    assert check(values, stuck_strong_score=500).flags == ("strongly_suspected_stuck",)
    assert check(values, min_changes=100_000).flags == ("not_assessable",)


# Awkward freezes


@pytest.mark.parametrize("first", [0, 11_000])
def test_freeze_at_the_start_or_end_of_the_file(first: int) -> None:
    assert rows(check(frozen(first, 1_000))) == [(first, first + 999)]


def test_two_freezes_are_both_found() -> None:
    values = frozen(2_000, 300)
    values[8_000:9_500] = values[8_000]
    faults = check(values)
    assert rows(faults) == [(2_000, 2_299), (8_000, 9_499)]
    assert [stretch.level for stretch in faults.stuck] == ["suspected", "strongly_suspected"]
    assert faults.flags == ("strongly_suspected_stuck",)


def test_a_freeze_during_most_of_the_recording() -> None:
    assert rows(check(frozen(1_000, 10_500))) == [(1_000, 11_499)]


def test_blanks_and_errors_do_not_split_a_freeze() -> None:
    errors, blanks = np.arange(4_100, 4_900, 20), np.arange(4_110, 4_900, 20)
    faults = check(frozen(4_000, 1_000), errors, blanks)
    assert rows(faults) == [(4_000, 4_999)]
    assert faults.stuck[0].repeats == 920
    assert not faults.stuck[0].after_error


def test_healthy_coarse_sensor_is_not_flagged_but_its_longest_stretch_is_shown() -> None:
    values = np.round(5 * np.arange(12_000) / 12_000 + 0.2 * noise())
    faults = check(values)
    assert (faults.flags, faults.stuck) == ((), ())
    assert faults.longest.level is None
    assert faults.longest.repeats == find_runs(values)[1].max()
    assert 1 < faults.longest.score < 100


def test_valve_that_switches_often_is_not_flagged() -> None:
    times = np.cumsum(np.random.default_rng(0).uniform(100, 1_000, 20))
    assert check(np.searchsorted(times, np.arange(12_000)) % 2).flags == ()


# Channels without enough readings


def test_dead_channel() -> None:
    faults = check(np.full(1_000, 101.33))
    assert faults.flags == ("dead",)
    assert (faults.longest.first_row, faults.longest.last_row, faults.longest.value) == (0, 999, 101.33)


def test_channels_without_readings() -> None:
    nothing = np.full(100, np.nan)
    assert check(nothing) == Faults(("empty",))
    assert check(nothing, errors=slice(None)) == Faults(("not_numeric",))
    one = nothing.copy()
    one[50] = 3
    assert check(one).flags == ("not_assessable",)
    assert check(one, errors=slice(0, 10)).flags == ("not_assessable",)


# Errors


@pytest.mark.parametrize(
    ("error_row", "linked"), [(3_997, False), (3_998, True), (3_999, True), (4_002, True), (4_003, False)]
)
def test_freeze_is_linked_to_an_error_within_two_steps(error_row: int, linked: bool) -> None:
    faults = check(frozen(4_000, 500), errors=error_row)
    assert faults.stuck[0].after_error == linked
    assert ("froze_after_error" in faults.flags) == linked


def test_error_link_uses_the_channel_rate() -> None:
    # Read every 10 rows, so two steps are 20 rows.
    slow = np.arange(12_000) % 10 != 0
    values = np.repeat(frozen(400, 300, 1_200), 10)
    slow[3_985] = False
    assert check(values, errors=3_985, blanks=slow).flags == ("suspected_stuck", "froze_after_error")


def test_stop_after_an_error() -> None:
    faults = check(noise(), errors=8_000, blanks=slice(8_001, None))
    assert faults.flags == ("stopped_after_error",)
    (silence,) = faults.silences
    assert (silence.first_row, silence.last_row, silence.after_error) == (8_000, 11_999, True)
    assert silence.duration_s == pytest.approx(40)


def test_silence_that_recovers_or_begins_with_the_file() -> None:
    recovers = check(noise(), errors=slice(8_000, 8_500)).silences
    assert [(silence.first_row, silence.last_row) for silence in recovers] == [(8_000, 8_499)]
    (late,) = check(noise(), errors=slice(0, 3_000)).silences
    assert (late.first_row, late.last_row, late.duration_s, late.after_error) == (0, 2_999, 30, True)


@pytest.mark.parametrize("blanks", [slice(0, 3_000), slice(5_000, 8_000), slice(9_000, None)])
def test_silence_without_an_error(blanks: slice) -> None:
    faults = check(noise(), blanks=blanks)
    assert faults.flags == ("silent",)
    first, last, _ = blanks.indices(12_000)
    assert [(silence.first_row, silence.last_row) for silence in faults.silences] == [(first, last - 1)]


@pytest.mark.parametrize("error_row", [7_000, 8_500])
def test_silence_is_not_linked_to_an_error_before_or_far_inside(error_row: int) -> None:
    faults = check(noise(), errors=error_row, blanks=slice(8_000, 9_000))
    assert faults.flags == ("silent",)
    assert not faults.silences[0].after_error


def test_both_kinds_of_silence_are_flagged() -> None:
    faults = check(noise(), errors=slice(2_000, 3_000), blanks=slice(8_000, 9_000))
    assert faults.flags == ("stopped_after_error", "silent")


@pytest.mark.parametrize(
    ("rate_hz", "silent", "flagged"),
    [(1_000, 998, False), (1_000, 999, True), (1, 98, False), (1, 99, True)],
)
def test_limits_on_a_silence(rate_hz: float, silent: int, flagged: bool) -> None:
    # A wait of 1 s at 1,000 Hz, and of 100 steps at 1 Hz.
    blanks = slice(5_000, 5_000 + silent)
    assert bool(check(noise(), blanks=blanks, rate_hz=rate_hz).silences) == flagged
    assert not check(noise(), blanks=blanks, rate_hz=rate_hz, silence_min_steps=1_001).silences
    assert not check(noise(), blanks=blanks, rate_hz=rate_hz, silence_min_seconds=101).silences


def test_slow_channel_is_not_silent_between_its_readings() -> None:
    # One reading every 200 rows is slow, not silent. Without readings for 100 of those steps, it is.
    slow = np.arange(60_000) % 200 != 0
    assert check(noise(60_000), blanks=slow).flags == ()
    slow[20_000:40_000] = True
    assert check(noise(60_000), blanks=slow).flags == ("silent",)


def test_pause_of_the_whole_recording_is_not_a_silent_channel() -> None:
    times = np.arange(1_000) * SECOND // 100
    times[500:] += 3_600 * SECOND
    values = noise(1_000)
    nothing = np.zeros(1_000, dtype=bool)
    assert find_faults(times, Cells(values, nothing, {}, {})).flags == ()
    values[495:505] = np.nan  # a few blanks next to the pause
    assert find_faults(times, Cells(values, nothing, {}, {})).flags == ()


def test_error_at_the_same_time_as_the_last_reading_does_not_explain_a_silence() -> None:
    times = np.arange(1_000) * SECOND // 100
    times[500] = times[499]
    values, is_error = noise(1_000), np.zeros(1_000, dtype=bool)
    is_error[499], values[499], values[501:800] = True, np.nan, np.nan
    assert find_faults(times, Cells(values, is_error, {}, {})).flags == ("silent",)


def test_scattered_errors_are_not_faults() -> None:
    assert check(noise(), errors=np.arange(50, 12_000, 100)).flags == ()


def test_evidence_uses_plain_numbers() -> None:
    faults = check(frozen(4_000, 500), errors=slice(8_000, 9_000))
    for item in (faults.longest, *faults.stuck, *faults.silences):
        assert {type(number) for number in vars(item).values()} <= {int, float, bool, str, type(None)}
