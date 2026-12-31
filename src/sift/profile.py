"""Profile a whole recording: run every calculation on every channel."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl

from sift.faults import Faults, find_faults
from sift.load import Recording, parse_cells
from sift.settings import Settings
from sift.shared import ChannelTrace, SharedFreeze, find_shared_freezes, trace_changes
from sift.stats import (
    BasicStats,
    Entropy,
    Texture,
    Timing,
    basic_stats,
    channel_kind,
    entropy,
    texture,
    timing,
)

# More is a little faster, but each one needs about 0.1 GB of memory per million rows.
CHANNELS_AT_ONCE = 4


@dataclass(frozen=True)
class ChannelProfile:
    name: str
    kind: str | None  # measurement, on_off, counter or constant
    readings: int
    missing: dict[str, int]
    errors: dict[str, int]
    timing: Timing
    values: BasicStats
    entropy: Entropy
    texture: Texture
    faults: Faults
    changes: np.ndarray  # for each row, whether there was a reading and whether it changed


@dataclass(frozen=True)
class Profile:
    timing: Timing  # of the rows of the file, whatever they contain
    channels: tuple[ChannelProfile, ...]  # in the order of the file
    shared_freezes: tuple[SharedFreeze, ...]  # in time order


def profile_recording(
    recording: Recording, settings: Settings = Settings(), channels_at_once: int = CHANNELS_AT_ONCE
) -> Profile:
    times = recording.time_ns
    # Threads are enough: NumPy and Polars let several run at the same time.
    with ThreadPoolExecutor(channels_at_once) as pool:
        channels = tuple(pool.map(lambda text: profile_channel(times, text, settings), recording.channels))
    traces = tuple(ChannelTrace(channel.name, channel.kind, channel.changes, channel.faults) for channel in channels)
    return Profile(timing(times, times[0], times[-1]), channels, find_shared_freezes(times, traces, settings))


def profile_channel(time_ns: np.ndarray, text: pl.Series, settings: Settings) -> ChannelProfile:
    cells = parse_cells(text, settings)
    is_valid = ~np.isnan(cells.values)
    values = cells.values[is_valid]
    shape = texture(values, settings.usual_percentiles)
    return ChannelProfile(
        name=text.name,
        kind=channel_kind(values, shape.distinct),
        readings=values.size,
        missing=cells.missing,
        errors=cells.errors,
        timing=timing(time_ns[is_valid], time_ns[0], time_ns[-1]),
        values=basic_stats(values),
        entropy=entropy(values, settings.entropy_bins, settings.usual_percentiles),
        texture=shape,
        faults=find_faults(time_ns, cells, settings),
        changes=trace_changes(cells.values),
    )
