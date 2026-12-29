"""Check the statistics against values worked out by hand, and on the synthetic recording."""

import statistics
from pathlib import Path

import numpy as np
import pytest
from synthetic import DUPLICATE_ROWS, GAP_ROW, ROWS, write_csv

from sift.load import load_csv, parse_cells
from sift.settings import Settings
from sift.stats import BasicStats, Entropy, Texture, Timing, basic_stats, entropy, texture, timing

# Any warning from NumPy means a case was not handled.
pytestmark = pytest.mark.filterwarnings("error")

BINS, USUAL = Settings().entropy_bins, Settings().usual_percentiles
MS = 10**6
SECOND = 10**9


def bits(values: np.ndarray) -> float | None:
    return entropy(np.asarray(values, dtype=float), BINS, USUAL).bits


def roughness(values: np.ndarray) -> float | None:
    return texture(np.asarray(values, dtype=float), USUAL).roughness


def noise(size: int = 10_000) -> np.ndarray:
    return np.random.default_rng(0).normal(size=size)


def clock(rate_hz: float, size: int = 10_000) -> np.ndarray:
    return np.round(np.arange(size) * SECOND / rate_hz).astype(np.int64)


def timing_of(times_ns: np.ndarray) -> Timing:
    return timing(times_ns, times_ns[0], times_ns[-1])


# Timing


def test_timing_by_hand() -> None:
    times = np.array([0, 10, 20, 20, 32, 100]) * MS
    # Steps are 10, 10, 0, 12 and 68 ms. Their distances from 10 are 0, 0, 10, 2 and 58.
    assert timing(times, 0, 100 * MS) == Timing(100.0, 50.0, 0.002, 0.068, 1)


def test_largest_gap_includes_the_start_and_end_of_the_file() -> None:
    times = np.array([5, 6, 7]) * SECOND
    assert timing(times, 0, 9 * SECOND).largest_gap_s == 5
    assert timing(times, 4 * SECOND, 17 * SECOND).largest_gap_s == 10


def test_gaps_and_missing_rows_change_only_the_average_rate() -> None:
    with_gap = clock(100)
    with_gap[5_000:] += 60 * SECOND
    missing_rows = clock(100)[np.random.default_rng(0).random(10_000) > 0.1]
    for times, average in ((with_gap, 62.5), (missing_rows, 90)):
        assert timing_of(times).typical_rate_hz == 100
        assert timing_of(times).average_rate_hz == pytest.approx(average, rel=0.01)


def test_rounded_times_change_only_the_typical_rate() -> None:
    rounded = np.round(clock(700) / MS).astype(np.int64) * MS
    assert timing_of(rounded).typical_rate_hz == 1000
    assert timing_of(rounded).average_rate_hz == pytest.approx(700, rel=0.001)


def test_timing_without_enough_readings() -> None:
    none = np.array([], dtype=np.int64)
    assert timing(none, 0, 3 * SECOND) == Timing(largest_gap_s=3)
    assert timing(np.array([SECOND]), 0, 3 * SECOND) == Timing(largest_gap_s=2)
    same_time = np.full(4, SECOND)
    assert timing_of(same_time) == Timing(None, None, 0, 0, 3)


# Basic statistics


def test_basic_stats_by_hand() -> None:
    # The mean is 5 and the squared distances add up to 32, divided by n - 1 = 7.
    result = basic_stats(np.array([2.0, 4, 4, 4, 5, 5, 7, 9]))
    assert (result.min, result.max, result.mean, result.median) == (2, 9, 5, 4.5)
    assert result.std == pytest.approx((32 / 7) ** 0.5)


@pytest.mark.parametrize("offset", [0, 200, 1e9])
def test_basic_stats_match_exact_arithmetic(offset: float) -> None:
    values = noise(2_000) + offset
    result = basic_stats(values)
    # Python's statistics module uses exact fractions.
    assert result.mean == pytest.approx(statistics.mean(values.tolist()), rel=1e-14, abs=1e-14)
    assert result.std == pytest.approx(statistics.stdev(values.tolist()), rel=1e-12)
    assert result.median == statistics.median(values.tolist())


def test_constant_channel_has_exactly_zero_std() -> None:
    for value in np.round(np.random.default_rng(0).uniform(-5_000, 5_000, 200), 2):
        assert basic_stats(np.full(12_000, value)) == BasicStats(value, value, value, value, 0)


def test_spikes_move_the_mean_but_not_the_median() -> None:
    values = 200 + noise()
    spiky = values.copy()
    spiky[::500] = 5_000
    assert basic_stats(spiky).mean - basic_stats(values).mean > 9
    assert abs(basic_stats(spiky).median - basic_stats(values).median) < 0.01


# Entropy


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.full(1_000, 101.33), 0),
        (np.repeat([0, 1], 500), 1),
        (np.repeat([0, 1, 2, 3], 250), 2),
        (np.repeat(np.arange(64), 100), 6),
        # 0.5% of readings differ, which is outside the usual range: it uses min to max instead.
        (np.repeat([0, 1], [995, 5]), 0.0454),
    ],
)
def test_entropy_by_hand(values: np.ndarray, expected: float) -> None:
    assert bits(values) == pytest.approx(expected, abs=0.0001)


def test_entropy_reports_the_range_it_used() -> None:
    assert entropy(np.arange(101.0), BINS, USUAL) == Entropy(pytest.approx(6, abs=0.1), 1, 99)
    assert entropy(np.repeat([0.0, 7.0], [995, 5]), BINS, USUAL).high == 7
    assert entropy(np.full(10, 3.0), BINS, USUAL) == Entropy(0, 3, 3)


def test_entropy_uses_the_settings() -> None:
    values = np.repeat(np.arange(64.0), 100)
    assert entropy(values, 2, USUAL).bits == 1
    assert entropy(np.arange(101.0), BINS, (10, 90)).low == 10


# Texture


def test_texture_by_hand() -> None:
    # Two of the five changes are zero.
    result = texture(np.array([1.0, 1, 2, 3, 3, 1]), USUAL)
    assert (result.distinct, result.unchanged) == (3, 0.4)


def test_roughness_scale() -> None:
    assert roughness(np.arange(10_000)) == pytest.approx(0, abs=0.01)
    assert roughness(noise()) == pytest.approx(2**0.5, rel=0.02)
    assert roughness(np.tile([0, 1], 5_000)) == pytest.approx(2, rel=0.001)


# Entropy and texture together


@pytest.mark.parametrize(("factor", "offset"), [(0.0689476, 0), (1.8, 32), (-1, 0), (1e-9, 0), (1e9, -5e9)])
def test_units_do_not_matter(factor: float, offset: float) -> None:
    values = np.round(200 + noise(), 2)
    converted = values * factor + offset
    # Rounding can move a few readings to the next bin.
    assert bits(converted) == pytest.approx(bits(values), abs=0.005)
    assert roughness(converted) == pytest.approx(roughness(values), rel=1e-6)
    assert texture(converted, USUAL).distinct == texture(values, USUAL).distinct
    assert texture(converted, USUAL).unchanged == texture(values, USUAL).unchanged


def test_a_few_spikes_hardly_matter() -> None:
    spiky = noise()
    spiky[::500] = 5_000
    assert bits(spiky) == pytest.approx(bits(noise()), abs=0.05)
    assert roughness(spiky) == pytest.approx(roughness(noise()), rel=0.01)


# Awkward channels


def test_channels_with_very_few_readings() -> None:
    none, one, two = np.array([]), np.array([4.0]), np.array([4.0, 6.0])
    assert basic_stats(none) == BasicStats()
    assert entropy(none, BINS, USUAL) == Entropy()
    assert texture(none, USUAL) == Texture()
    assert basic_stats(one) == BasicStats(4, 4, 4, 4, None)
    assert entropy(one, BINS, USUAL) == Entropy(0, 4, 4)
    assert texture(one, USUAL) == Texture(1)
    assert basic_stats(two).std == pytest.approx(2**0.5)
    assert texture(two, USUAL) == Texture(2, 0)


def test_constant_channel_has_no_roughness() -> None:
    assert texture(np.full(100, 101.33), USUAL) == Texture(1, 1, None)


@pytest.mark.parametrize(
    "values",
    [
        [1e16, 1e16 + 2, 1e16 + 4],  # huge values, tiny range
        [0, 5e-324, 0, 5e-324],  # smallest range possible
        [1e200, -1e200, 1e200],  # squares are too large
        [1.7e308, -1.7e308, 1.7e308],  # even the range is too large
    ],
)
def test_extreme_values_give_a_number_or_none(values: list[float]) -> None:
    array = np.array(values)
    for result in (basic_stats(array), entropy(array, BINS, USUAL), texture(array, USUAL)):
        for number in vars(result).values():
            assert number is None or (type(number) in (int, float) and np.isfinite(number))


def test_std_too_large_to_calculate_is_none() -> None:
    result = basic_stats(np.array([1e200, -1e200]))
    assert (result.min, result.max, result.std) == (-1e200, 1e200, None)


# The synthetic recording, read from its CSV file


@pytest.fixture(scope="module")
def channels(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Timing, np.ndarray]]:
    """Timing and valid readings of every channel that has numbers."""
    path = tmp_path_factory.mktemp("stats") / "synthetic.csv"
    write_csv(path)
    recording = load_csv(path)
    times = recording.time_ns
    result = {}
    for column in recording.channels:
        values = parse_cells(column).values
        valid = ~np.isnan(values)
        if valid.any():
            result[column.name] = timing(times[valid], times[0], times[-1]), values[valid]
    return result


def test_synthetic_timing(channels: dict) -> None:
    fast, slow, stopped = (channels[name][0] for name in ("PT-101", "TT-202", "FT-402"))
    assert fast.typical_rate_hz == pytest.approx(100, rel=0.005)
    assert slow.typical_rate_hz == pytest.approx(10, rel=0.005)
    # The 3 s gap makes 120 s of readings last 123 s.
    assert fast.average_rate_hz == pytest.approx(100 * 120 / 123, rel=0.001)
    assert fast.largest_gap_s == pytest.approx(3.01, abs=0.003)
    assert 0.0004 < fast.jitter_s < 0.0008
    assert fast.duplicates == len(DUPLICATE_ROWS)
    # Silent from row 8,000 to the end, including the 3 s gap.
    assert 8_000 < GAP_ROW < ROWS
    assert stopped.largest_gap_s == pytest.approx(43, abs=0.02)


def test_synthetic_values(channels: dict) -> None:
    healthy = basic_stats(channels["PT-101"][1])
    assert healthy.mean == pytest.approx(200, abs=0.02)
    assert healthy.std == pytest.approx(0.5, rel=0.03)
    spiky = basic_stats(channels["PT-102"][1])
    assert (spiky.max, round(spiky.median)) == (5_000, 200)
    dead = channels["PT-103"][1]
    assert basic_stats(dead) == BasicStats(101.33, 101.33, 101.33, 101.33, 0)
    assert bits(dead) == 0


def test_synthetic_texture(channels: dict) -> None:
    of = {name: texture(values, USUAL) for name, (_, values) in channels.items()}
    assert of["XV-301"].distinct == 2
    assert of["XV-301"].unchanged == pytest.approx(1 - 6 / (ROWS - 1))
    assert of["TT-201"].distinct < 10 < 100 < of["PT-101"].distinct
    # 999 of the 11,999 changes are zero because of the freeze.
    assert of["PT-104B"].unchanged - of["PT-101"].unchanged == pytest.approx(999 / 11_999, abs=0.01)
