"""Find the channels that froze together, and what every other channel did meanwhile.

This is only an observation: many causes look the same, so nothing here picks one.
"""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from sift.faults import Faults, Stretch
from sift.settings import Settings
from sift.stats import NS_PER_S


@dataclass(frozen=True)
class ChannelTrace:
    """What is needed from one channel."""

    name: str
    kind: str | None
    changes: np.ndarray  # from trace_changes
    faults: Faults


@dataclass(frozen=True)
class Group:
    """What the channels of one kind did during a shared freeze."""

    flagged: tuple[str, ...]  # stuck, and part of this freeze
    also_held: tuple[str, ...]  # held one value too, without being flagged for it
    changed: dict[str, int]  # number of value changes
    not_judged: tuple[str, ...]  # too few readings, or holding a value that long is normal

    @property
    def share_held(self) -> float | None:
        held = len(self.flagged) + len(self.also_held)
        judged = held + len(self.changed)
        return held / judged if judged else None


@dataclass(frozen=True)
class SharedFreeze:
    first_row: int  # from here to last_row, all the flagged channels are frozen
    last_row: int
    duration_s: float
    start_spread_rows: int  # between the first and the last channel to freeze
    end_spread_rows: int
    measurements: Group
    on_off: Group
    stretches: dict[str, Stretch]  # the evidence, by channel


def find_shared_freezes(
    time_ns: np.ndarray, channels: tuple[ChannelTrace, ...], settings: Settings = Settings()
) -> tuple[SharedFreeze, ...]:
    """Group the stuck stretches of all channels, then check what the other channels did."""
    names = [channel.name for channel in channels for _ in channel.faults.stuck]
    stretches = [stretch for channel in channels for stretch in channel.faults.stuck]
    first_rows = np.array([stretch.first_row for stretch in stretches], dtype=np.int64)
    last_rows = np.array([stretch.last_row for stretch in stretches], dtype=np.int64)

    freezes = []
    for group in group_stretches(first_rows, last_rows, settings.together_max_difference):
        first, last = int(first_rows[group].max()), int(last_rows[group].min())
        members = {names[i]: stretches[i] for i in group}
        measurements, on_off = (
            sort_channels(
                [channel for channel in channels if channel.kind == kind],
                members.keys(),
                (first, last),
                settings.stuck_alone_score,
            )
            for kind in ("measurement", "on_off")
        )
        freezes.append(
            SharedFreeze(
                first_row=first,
                last_row=last,
                duration_s=float((time_ns[last] - time_ns[first]) / NS_PER_S),
                start_spread_rows=int(np.ptp(first_rows[group])),
                end_spread_rows=int(np.ptp(last_rows[group])),
                measurements=measurements,
                on_off=on_off,
                stretches=members,
            )
        )
    return tuple(sorted(freezes, key=lambda freeze: (freeze.first_row, freeze.last_row)))


def group_stretches(first_rows: np.ndarray, last_rows: np.ndarray, max_difference: float) -> list[np.ndarray]:
    """Return the positions of the stretches that start and end together, one array for each group.

    `max_difference` is a share of the shorter stretch. Below 0.5, two stretches of the same
    channel can never be in the same group.
    """
    lengths = last_rows - first_rows + 1
    by_start = np.argsort(first_rows, kind="stable")
    starts = first_rows[by_start]

    def find_matches(i: int) -> np.ndarray:
        # Looking only at stretches that start nearby keeps this fast with thousands of them.
        reach = max_difference * lengths[i]
        left = np.searchsorted(starts, first_rows[i] - reach)
        right = np.searchsorted(starts, first_rows[i] + reach, side="right")
        near = by_start[left:right]
        allowed = max_difference * np.minimum(lengths[near], lengths[i])
        starts_together = np.abs(first_rows[near] - first_rows[i]) <= allowed
        ends_together = np.abs(last_rows[near] - last_rows[i]) <= allowed
        return near[starts_together & ends_together]

    # Each group is built around the stretch with the most matches, and compared only with that one.
    # Going from neighbour to neighbour could chain freezes that have little in common.
    counts = np.array([find_matches(i).size for i in range(first_rows.size)], dtype=np.int64)
    is_free = np.ones(first_rows.size, dtype=bool)
    groups = []
    for i in np.lexsort((first_rows, -counts)):
        members = find_matches(i)
        members = members[is_free[members]]
        if is_free[i] and members.size > 1:
            is_free[members] = False
            groups.append(np.sort(members))
    return groups


def sort_channels(
    channels: list[ChannelTrace], flagged: Collection[str], rows: tuple[int, int], min_score: float
) -> Group:
    """Say what each channel did between two rows, both included."""
    also_held, changed, not_judged = [], {}, []
    for channel in channels:
        if channel.name in flagged:
            continue
        readings, changes = count_changes(channel.changes[rows[0] : rows[1] + 1])
        # Switches often stay the same for long, so for them holding is reported without judging it.
        usual = usual_length(channel.faults) if channel.kind == "measurement" else 0
        if changes:
            changed[channel.name] = changes
        elif readings > 1 and readings >= min_score * usual:
            also_held.append(channel.name)
        else:
            not_judged.append(channel.name)
    in_order = tuple(channel.name for channel in channels if channel.name in flagged)
    return Group(in_order, tuple(also_held), changed, tuple(not_judged))


def usual_length(faults: Faults) -> float:
    """Number of readings in the channel's typical stretch. Unknown counts as endless: holding says nothing."""
    longest = faults.longest
    return longest.repeats / longest.score if longest and longest.score else np.inf


def trace_changes(values: np.ndarray) -> np.ndarray:
    """Return for each row 0 without a reading, 1 if it equals the reading before, or 2 if it differs."""
    rows = np.flatnonzero(~np.isnan(values))
    readings = values[rows]
    changes = np.zeros(values.size, dtype=np.uint8)
    changes[rows] = np.r_[False, readings[1:] != readings[:-1]][: rows.size] + 1
    return changes


def count_changes(changes: np.ndarray) -> tuple[int, int]:
    """Count the readings and the value changes in a part of what `trace_changes` returns."""
    readings = changes[changes > 0]
    # The first reading is compared with one from before this part.
    return readings.size, int(np.count_nonzero(readings[1:] == 2))
