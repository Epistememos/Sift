"""Find where a channel really begins to change, before it reaches its new level."""

import numpy as np

NOISE_BAND = 3  # times the usual noise: what stays inside is not a move
PRECISION = 1e-6  # share of the range that can come from calculating with decimals


def find_onset(values: np.ndarray, start: int, row: int, still_rows: int, max_share: float) -> int:
    """Return the row where a channel begins to leave the level it had from row `start` until `row`.

    It is the first reading that leaves the noise of the last still moment. Without one, or if the
    move takes more than `max_share` of the time at the old level, `row` itself is returned.
    """
    if start == row:
        return row
    # A longer move has its last still moment before these rows.
    first = max(start, row - int(max_share * (row - start)) - still_rows)
    rows = np.flatnonzero(~np.isnan(values[first:row])) + first
    readings = values[rows]
    # A slow channel has fewer readings in the same time.
    window = max(2, int(np.ceil(still_rows * rows.size / (row - first))))
    # Most changes are a jump from a constant value, so these skip the rest.
    if rows.size < window or readings.min() == readings.max():
        return row
    noise, rounding = usual_noise(readings), PRECISION * np.ptp(readings)
    end = last_still(readings, window, noise, rounding)
    if end is None:
        return row
    moved = readings - np.median(readings[end - window : end])
    if values[row] < readings[end - 1]:
        moved = -moved
    inside = np.flatnonzero(moved <= NOISE_BAND * noise + rounding)
    after = int(inside[-1]) + 1
    return int(rows[after]) if after < rows.size else row


def usual_noise(readings: np.ndarray) -> float:
    """Return the noise as a standard deviation, from the steps between readings, so that a slope does not count."""
    steps = np.diff(readings)
    # 1.4826 turns a median distance into a standard deviation, and a step has the noise of two readings.
    return float(1.4826 * np.median(np.abs(steps - np.median(steps))) / np.sqrt(2))


def last_still(readings: np.ndarray, window: int, noise: float, rounding: float) -> int | None:
    """Return the end of the last window whose two halves have the same mean, apart from noise."""
    half = window // 2
    sums = np.cumsum(np.r_[0, readings])
    means = (sums[half:] - sums[:-half]) / half
    # Each window is compared by the mean of its first and of its last `half` readings.
    change = np.abs(means[window - half :] - means[: means.size - window + half])
    still = np.flatnonzero(change <= NOISE_BAND * noise * np.sqrt(2 / half) + rounding)
    return int(still[-1]) + window if still.size else None
