"""Profile a whole recording: run every calculation on every channel."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl

from sift.faults import Faults, find_faults
from sift.load import Recording, parse_cells
from sift.settings import Settings
from sift.stats import BasicStats, Entropy, Texture, Timing, basic_stats, entropy, texture, timing

# More is a little faster, but each one needs about 0.1 GB of memory per million rows.
CHANNELS_AT_ONCE = 4


@dataclass(frozen=True)
class ChannelProfile:
    name: str
    readings: int
    missing: dict[str, int]
    errors: dict[str, int]
    timing: Timing
    values: BasicStats
    entropy: Entropy
    texture: Texture
    faults: Faults


@dataclass(frozen=True)
class Profile:
    timing: Timing  # of the rows of the file, whatever they contain
    channels: tuple[ChannelProfile, ...]  # in the order of the file


def profile_recording(
    recording: Recording, settings: Settings = Settings(), channels_at_once: int = CHANNELS_AT_ONCE
) -> Profile:
    times = recording.time_ns
    # Threads are enough: NumPy and Polars let several run at the same time.
    with ThreadPoolExecutor(channels_at_once) as pool:
        channels = pool.map(lambda text: profile_channel(times, text, settings), recording.channels)
        return Profile(timing(times, times[0], times[-1]), tuple(channels))


def profile_channel(time_ns: np.ndarray, text: pl.Series, settings: Settings) -> ChannelProfile:
    cells = parse_cells(text, settings)
    is_valid = ~np.isnan(cells.values)
    values = cells.values[is_valid]
    return ChannelProfile(
        name=text.name,
        readings=values.size,
        missing=cells.missing,
        errors=cells.errors,
        timing=timing(time_ns[is_valid], time_ns[0], time_ns[-1]),
        values=basic_stats(values),
        entropy=entropy(values, settings.entropy_bins, settings.usual_percentiles),
        texture=texture(values, settings.usual_percentiles),
        faults=find_faults(time_ns, cells, settings),
    )
