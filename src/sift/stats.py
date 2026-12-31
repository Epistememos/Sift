"""Statistics of one channel: timing, basic values, entropy and texture.

Every function takes valid readings only, without NaN. None means "cannot be calculated".
"""

from dataclasses import dataclass

import numpy as np

NS_PER_S = 1e9


@dataclass(frozen=True)
class Timing:
    typical_rate_hz: float | None = None  # from the median step: ignores gaps
    average_rate_hz: float | None = None  # readings over time: right when the file rounds its times
    jitter_s: float | None = None  # how far a step usually is from the median step
    largest_gap_s: float | None = None
    duplicates: int = 0  # readings with the same time as the one before


@dataclass(frozen=True)
class BasicStats:
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None


@dataclass(frozen=True)
class Entropy:
    bits: float | None = None
    low: float | None = None  # range the bins cover
    high: float | None = None


@dataclass(frozen=True)
class Texture:
    distinct: int = 0
    unchanged: float | None = None  # share of readings equal to the one before
    roughness: float | None = None  # 0 is smooth, 1.41 is random noise, 2 flips at every reading


def timing(times_ns: np.ndarray, start_ns: int, end_ns: int) -> Timing:
    """Measure when a channel was read. `start_ns` and `end_ns` are those of the whole file."""
    steps = np.diff(times_ns)
    # Includes the wait before the first reading and after the last one.
    largest_gap_s = float(np.diff(times_ns, prepend=start_ns, append=end_ns).max() / NS_PER_S)
    if not steps.size:
        return Timing(largest_gap_s=largest_gap_s)
    typical = np.median(steps)
    duration = steps.sum()
    return Timing(
        typical_rate_hz=float(NS_PER_S / typical) if typical else None,
        average_rate_hz=float(steps.size * NS_PER_S / duration) if duration else None,
        jitter_s=float(np.median(np.abs(steps - typical)) / NS_PER_S),
        largest_gap_s=largest_gap_s,
        duplicates=int(np.count_nonzero(steps == 0)),
    )


@np.errstate(over="ignore", invalid="ignore")
def basic_stats(values: np.ndarray) -> BasicStats:
    if not values.size:
        return BasicStats()
    median = np.median(values)
    # Without this, rounding gives many constant channels a tiny std instead of exactly 0.
    centered = values - median
    return BasicStats(
        min=finite(values.min()),
        max=finite(values.max()),
        mean=finite(median + centered.mean()),
        median=finite(median),
        std=finite(centered.std(ddof=1)) if values.size > 1 else None,
    )


@np.errstate(over="ignore", invalid="ignore")
def entropy(values: np.ndarray, bins: int, percentiles: tuple[float, float]) -> Entropy:
    """Shannon entropy in bits: how evenly the readings spread over equal bins."""
    if not values.size:
        return Entropy()
    low, high = usual_range(values, percentiles)
    if low == high:
        return Entropy(0.0, float(low), float(high))
    if not np.isfinite(high - low):
        return Entropy()
    # Exactly 1 belongs to the last bin.
    bin_numbers = np.minimum((rescale(values, low, high) * bins).astype(np.intp), bins - 1)
    counts = np.bincount(bin_numbers)
    shares = counts[counts > 0] / values.size
    return Entropy(float(-(shares * np.log2(shares)).sum()), float(low), float(high))


@np.errstate(over="ignore", invalid="ignore")
def texture(values: np.ndarray, percentiles: tuple[float, float]) -> Texture:
    """Describe how readings follow each other, in numbers that do not depend on the unit."""
    distinct = int(np.unique(values).size)
    if values.size < 2:
        return Texture(distinct)
    unchanged = float(np.mean(values[1:] == values[:-1]))
    low, high = usual_range(values, percentiles)
    if values.size < 3 or low == high or not np.isfinite(high - low):
        return Texture(distinct, unchanged)
    scaled = rescale(values, low, high)
    return Texture(distinct, unchanged, float(np.diff(scaled).std() / scaled.std()))


@np.errstate(over="ignore", invalid="ignore")
def channel_kind(values: np.ndarray, distinct: int) -> str | None:
    """Tell what kind of channel this is, from its values only. `distinct` is how many different ones it has."""
    if distinct < 2:
        return "constant" if distinct else None
    if distinct == 2:
        return "on_off"
    if distinct == values.size:
        steps = np.diff(values)
        # Such as a row number: it goes on whatever happens to the machine.
        if np.allclose(steps, steps[0], rtol=1e-6, atol=0):
            return "counter"
    return "measurement"


def usual_range(values: np.ndarray, percentiles: tuple[float, float]) -> tuple[np.float64, np.float64]:
    """Range that holds most readings, so that a few spikes do not decide the result."""
    low, high = np.percentile(values, percentiles)
    if low == high:  # almost every reading is the same
        low, high = values.min(), values.max()
    return low, high


def rescale(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map low..high to 0..1. Readings outside go to the nearest end."""
    return np.clip((values - low) / (high - low), 0, 1)


def finite(number: float) -> float | None:
    """Return a plain number, or None if it went over the largest one a computer can hold."""
    return float(number) if np.isfinite(number) else None
