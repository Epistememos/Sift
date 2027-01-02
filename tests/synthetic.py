"""Synthetic test recordings with known faults, and their answer keys.

Run `uv run python tests/synthetic.py` to write the file and look at it.
"""

import argparse
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

RATE_HZ = 100
ROWS = 120 * RATE_HZ
TIME_COLUMN = "time_s"

JITTER_US = 1_000
GAP_ROW, GAP_US = 9_000, 3_000_000
DUPLICATE_ROWS = (1_500, 2_500, 10_500)


@dataclass(frozen=True)
class Truth:
    """What Sift should report for a channel, and the first and last row it applies to."""

    findings: tuple[str, ...] = ()
    rows: tuple[int, int] | None = None


def make_time(rng: np.random.Generator) -> np.ndarray:
    """Return times as text in seconds, with jitter, one gap and a few duplicates."""
    step_us = 1_000_000 // RATE_HZ
    # Whole microseconds, so the text is exact.
    time_us = np.arange(ROWS, dtype=np.int64) * step_us
    # Row 0 stays at 0, and jitter is far below one step, so time never goes backwards.
    time_us[1:] += rng.integers(-JITTER_US, JITTER_US, ROWS - 1, endpoint=True)
    time_us[GAP_ROW:] += GAP_US
    for row in DUPLICATE_ROWS:
        time_us[row] = time_us[row - 1]
    return np.array([f"{t // 1_000_000}.{t % 1_000_000:06d}" for t in time_us.tolist()], dtype=object)


def freeze(values: np.ndarray, first: int, last: int) -> np.ndarray:
    """Hold the value of row `first` up to and including row `last`."""
    frozen = values.copy()
    frozen[first : last + 1] = frozen[first]
    return frozen


def to_cells(values: np.ndarray) -> np.ndarray:
    """Format numbers as CSV cells. Object cells can then hold None (blank) or error text."""
    return np.char.mod("%.2f", values).astype(object)


def make_stream(seed: int, name: str) -> np.random.Generator:
    # Seeded by name, so adding a channel does not change the others.
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def make_dataset(seed: int = 0) -> tuple[pl.DataFrame, dict[str, Truth]]:
    """Return the recording as text cells, and the answer key by channel name."""

    def stream(name: str) -> np.random.Generator:
        return make_stream(seed, name)

    def noisy(name: str, level: float) -> np.ndarray:
        return level + stream(name).normal(0, 0.5, ROWS)

    row = np.arange(ROWS)
    cells: dict[str, np.ndarray] = {TIME_COLUMN: make_time(stream(TIME_COLUMN))}
    truth: dict[str, Truth] = {}

    # Healthy channels
    cells["PT-101"] = to_cells(noisy("PT-101", 200))
    truth["PT-101"] = Truth()

    spiky = noisy("PT-102", 200)
    spiky[stream("PT-102 spikes").choice(ROWS, ROWS // 500, replace=False)] = 5_000
    cells["PT-102"] = to_cells(spiky)
    truth["PT-102"] = Truth()

    # Drifts by 5 sensor steps of 0.25, with noise of 0.2 steps: long repeats are normal here.
    drift = 5 * row / ROWS + stream("TT-201").normal(0, 0.2, ROWS)
    cells["TT-201"] = to_cells(20 + 0.25 * np.round(drift))
    truth["TT-201"] = Truth()

    slow = to_cells(noisy("TT-202", 350))
    slow[row % 10 != 0] = None
    cells["TT-202"] = slow
    truth["TT-202"] = Truth()

    scattered = to_cells(noisy("FT-403", 12))
    scattered[stream("FT-403 errors").random(ROWS) < 0.01] = "ERR"
    cells["FT-403"] = scattered
    truth["FT-403"] = Truth()

    # Channels that cannot be judged
    switches = [1_000, 2_500, 4_000, 7_000, 8_000, 11_000]
    cells["XV-301"] = to_cells(np.searchsorted(switches, row, side="right") % 2)
    truth["XV-301"] = Truth(("not_assessable",))

    cells["XV-302"] = to_cells(row >= ROWS - RATE_HZ // 2)
    truth["XV-302"] = Truth(("not_assessable",))

    cells["ST-501"] = np.where(row < ROWS // 2, "CLOSED", "OPEN").astype(object)
    truth["ST-501"] = Truth(("not_numeric",))

    # Faulty channels
    cells["PT-103"] = to_cells(np.full(ROWS, 101.33))
    truth["PT-103"] = Truth(("dead",), (0, ROWS - 1))

    cells["PT-104A"] = to_cells(freeze(noisy("PT-104A", 200), 5_000, 5_199))
    truth["PT-104A"] = Truth(("suspected_stuck",), (5_000, 5_199))

    cells["PT-104B"] = to_cells(freeze(noisy("PT-104B", 200), 4_000, 4_999))
    truth["PT-104B"] = Truth(("strongly_suspected_stuck",), (4_000, 4_999))

    # Healthy but flagged: one channel alone cannot tell this from a freeze.
    active = noisy("PT-105", 10) + 0.01 * (row - ROWS // 2)
    cells["PT-105"] = to_cells(np.where(row < ROWS // 2, 0, active))
    truth["PT-105"] = Truth(("strongly_suspected_stuck",), (0, ROWS // 2 - 1))

    froze = to_cells(freeze(noisy("FT-401", 12), 6_001, 7_000))
    froze[6_000] = "ERR"
    cells["FT-401"] = froze
    truth["FT-401"] = Truth(("strongly_suspected_stuck", "froze_after_error"), (6_001, 7_000))

    stopped = to_cells(noisy("FT-402", 12))
    stopped[8_000] = "ERR"
    stopped[8_001:] = None
    cells["FT-402"] = stopped
    truth["FT-402"] = Truth(("stopped_after_error",), (8_000, ROWS - 1))

    silent = to_cells(noisy("FT-404", 12))
    silent[3_000:6_000] = None
    cells["FT-404"] = silent
    truth["FT-404"] = Truth(("silent",), (3_000, 5_999))

    return pl.DataFrame(cells, schema=dict.fromkeys(cells, pl.String)), truth


@dataclass(frozen=True)
class SharedTruth:
    """What Sift should report for a shared freeze, and the rows where all its channels are frozen."""

    rows: tuple[int, int]
    flagged: set[str]
    also_held: set[str] = field(default_factory=set)
    share_held: float = 0  # among the measurements


def make_shared_dataset(seed: int = 0) -> tuple[pl.DataFrame, list[SharedTruth]]:
    """Return a recording where channels freeze together, and the answer key in time order."""
    row = np.arange(ROWS)
    pressures = [f"PT-{i}" for i in range(1, 9)]
    values = {name: 200 + make_stream(seed, name).normal(0, 0.5, ROWS) for name in pressures}
    # A coarse sensor: it changes every 20 rows, so it is never flagged for a freeze of 1,000 rows.
    values["TT-1"] = 20.0 + make_stream(seed, "TT-1").permutation(ROWS)[row // 20 * 20] / 100
    switches = {name: (row // period % 2).astype(float) for name, period in (("XV-1", 4), ("XV-2", 5), ("XV-3", 6))}

    # Everything that is measured freezes, not exactly at the same row. The switches go on.
    for i, name in enumerate(pressures):
        values[name] = freeze(values[name], 2_000 + 5 * i, 2_999 + 5 * i)
    values["TT-1"] = freeze(values["TT-1"], 1_980, 3_059)
    # Three channels freeze, such as those of one module.
    for i, name in enumerate(pressures[:3]):
        values[name] = freeze(values[name], 5_000 + 10 * i, 5_999 - 10 * i)
    # Two freezes that overlap by half, with nothing in common.
    values["PT-4"] = freeze(values["PT-4"], 8_000, 8_999)
    values["PT-5"] = freeze(values["PT-5"], 8_500, 9_499)
    # Two switches stay the same for much longer than usual, then change a few rows later.
    for name in ("XV-1", "XV-2"):
        switches[name] = freeze(switches[name], 10_000, 10_999)
    # Keeps the long hold of TT-1 from standing out alone.
    values["TT-1"] = freeze(values["TT-1"], 11_000, 11_999)

    cells = {
        TIME_COLUMN: make_time(make_stream(seed, TIME_COLUMN)),
        "row": row.astype(str).astype(object),
        **{name: to_cells(channel) for name, channel in (values | switches).items()},
        "PT-9": to_cells(np.full(ROWS, 101.33)),
    }
    truth = [
        SharedTruth((2_035, 2_999), set(pressures), {"TT-1"}, share_held=1),
        SharedTruth((5_020, 5_979), set(pressures[:3]), share_held=3 / 9),
        SharedTruth((10_000, 11_003), {"XV-1", "XV-2"}),
    ]
    return pl.DataFrame(cells, schema=dict.fromkeys(cells, pl.String)), truth


@dataclass(frozen=True)
class Period:
    """A stretch of the recording. Periods with the same letter have the same pattern."""

    rows: tuple[int, int]
    letter: str | None  # None: every measurement is frozen


@dataclass(frozen=True)
class PhasedTruth:
    """How Sift should split the recording, and what it should leave alone."""

    periods: tuple[Period, ...]
    levels: dict[str, dict[str, int]]  # by channel, then letter: 0 is the lowest level
    no_say: set[str]  # too slow or too noisy to have levels
    same_signal: tuple[str, str]
    alone: dict[str, tuple[int, ...]]  # rows where nothing else changes
    glitch: tuple[str, tuple[int, int]]
    partly_frozen: tuple[set[str], tuple[int, int]]
    ramps: dict[str, int]  # rows that a slow channel needs to reach its new level


PERIODS = (
    Period((0, 1_999), "A"),
    Period((2_000, 3_499), "B"),
    Period((3_500, 4_999), "C"),
    Period((5_000, 5_999), "D"),
    Period((6_000, 6_999), "A"),
    Period((7_000, 7_029), "B"),  # 0.3 s
    Period((7_030, 7_999), "A"),
    Period((8_000, 8_599), None),
    Period((8_600, GAP_ROW - 1), "A"),
    Period((GAP_ROW, 9_499), "A"),  # the recording pauses just before
    Period((9_500, 10_499), "E"),  # a firing: its thrust falls all the way
    Period((10_500, 10_799), "A"),
    Period((10_800, 11_599), "F"),  # only slow channels change
    Period((11_600, ROWS - 1), "A"),
)
# Value in each pattern, and in F the same as in A. The currents climb like a staircase.
STEADY = {
    "IT-1": dict(A=0, B=1, C=4, D=8, E=0),
    "IT-2": dict(A=0, B=0, C=2, D=3, E=0),
    "PT-1": dict(A=0, B=5, C=5, D=9, E=0),
    "PT-2": dict(A=2, B=6, C=6, D=6, E=2),
    "XV-1": dict(A=0, B=1, C=1, D=1, E=0),
    "XV-2": dict(A=1, B=0, C=0, D=0, E=1),
    "XV-3": dict(A=1, B=1, C=1, D=1, E=0),
}
FALLING = {"FT-1": (1_000, 600), "PC-1": (60, 40)}  # first and last value in the firing, 0 elsewhere
RAMPS = {"RT-1": (60, 10), "RT-2": (80, 50)}  # rows to reach the value it has in F, 0 elsewhere
# A text column, which changes at the exact row. It has blank cells, and a glitch of 4 rows.
MODE = dict(A="Idle", B="Ramp up", C="Half power", D="Full power", E="Firing", F="Heating")
MODE_GLITCH = (4_000, 4_003)
NOISY = [f"NT-{i}" for i in range(1, 21)]
MAX_LAG = 8  # rows between the start of a period and the last channel to follow


def make_phased_dataset(seed: int = 0) -> tuple[pl.DataFrame, PhasedTruth]:
    """Return a recording with known phases, and the answer key."""
    row = np.arange(ROWS)
    # A frozen period keeps the pattern from before it.
    letters = [period.letter or "A" for period in PERIODS]
    starts = np.array([period.rows[0] for period in PERIODS])

    def lagged(name: str) -> np.ndarray:
        """Return the period each row belongs to, as this channel sees it."""
        lag = make_stream(seed, name + " lag").integers(0, MAX_LAG, endpoint=True)
        return np.searchsorted(starts, np.maximum(row - lag, 0), side="right") - 1

    def noise(name: str, size: float = 0.02) -> np.ndarray:
        return make_stream(seed, name).normal(0, size, ROWS)

    patterns = {name: steady | {"F": steady["A"]} for name, steady in STEADY.items()}
    values = {name: np.array([steady[x] for x in letters], float)[lagged(name)] for name, steady in patterns.items()}
    firing_first, firing_last = next(period.rows for period in PERIODS if period.letter == "E")
    for name, ends in FALLING.items():
        fires = np.array(letters)[lagged(name)] == "E"
        values[name] = np.where(fires, np.interp(row, (firing_first, firing_last), ends), 0)

    for name, (rows, value) in RAMPS.items():
        target = np.where(np.array(letters)[lagged(name)] == "F", value, 0)
        values[name] = np.convolve(target, np.full(rows, 1 / rows))[:ROWS]

    # Changes in one signal only, which start nothing.
    values["VT-9"] = np.where((row >= 6_300) & (row < 6_700), 7.0, 5.0)
    values["LT-1 (cm)"] = np.where((row >= 1_200) & (row < 1_500), 20.0, 10.0)
    values["PT-1"][1_000:1_005] = 20

    # Goes up and down without staying anywhere.
    values["TE-1"] = np.interp(row % 5_000, (0, 2_500, 5_000), (20, 80, 20))
    values |= dict.fromkeys(NOISY, np.full(ROWS, 100.0))

    switches = {name for name in values if name.startswith("XV")}
    for name in values.keys() - switches:
        values[name] = values[name] + noise(name, 1 if name == "FT-1" else 0.02)

    partly_frozen = {"PT-1", "PT-2"}, (4_500, 5_299)
    for name in partly_frozen[0]:
        values[name] = freeze(values[name], *partly_frozen[1])
    frozen_first, frozen_last = next(period.rows for period in PERIODS if period.letter is None)
    for name in values.keys() - switches:
        values[name] = freeze(values[name], frozen_first, frozen_last)
    # The switches drop out together while everything else is frozen.
    for name in ("XV-2", "XV-3"):
        for first in (8_100, 8_300):
            values[name][first : first + 100] = 0
    values["LT-1 (in)"] = values["LT-1 (cm)"] / 2.54

    levels = {
        name: {x: sorted(set(steady.values())).index(v) for x, v in steady.items()} for name, steady in patterns.items()
    }
    levels |= {name: {x: int(x == "E") for x in "ABCDEF"} for name in FALLING}
    levels |= {name: {x: int(x == "F") for x in "ABCDEF"} for name in RAMPS}
    truth = PhasedTruth(
        periods=PERIODS,
        levels=levels,
        no_say={"TE-1", *NOISY},
        same_signal=("LT-1 (cm)", "LT-1 (in)"),
        # PT-1 missed the change at row 5,000 and jumps when it comes back.
        alone={"VT-9": (6_300, 6_700), "LT-1 (cm)": (1_200, 1_500), "LT-1 (in)": (1_200, 1_500), "PT-1": (5_300,)},
        glitch=("PT-1", (1_000, 1_004)),
        partly_frozen=partly_frozen,
        ramps={name: rows for name, (rows, _) in RAMPS.items()},
    )
    mode = np.array([MODE[x] for x in letters], object)[np.searchsorted(starts, row, side="right") - 1]
    mode[MODE_GLITCH[0] : MODE_GLITCH[1] + 1] = "Idle"
    mode[2_500:2_600] = None
    cells = {TIME_COLUMN: make_time(make_stream(seed, TIME_COLUMN))} | {k: to_cells(v) for k, v in values.items()}
    cells["MODE"] = mode
    return pl.DataFrame(cells, schema=dict.fromkeys(cells, pl.String)), truth


def write_csv(path: Path, seed: int = 0, make: Callable = make_dataset) -> None:
    # Fixed line ending, so the file is identical on every operating system.
    make(seed)[0].write_csv(path, line_terminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the synthetic recording to a CSV file.")
    parser.add_argument("path", nargs="?", type=Path, default=Path("synthetic.csv"))
    parser.add_argument("--seed", type=int, default=0)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--shared", action="store_true", help="write the recording where channels freeze together")
    kind.add_argument("--phases", action="store_true", help="write the recording with known phases")
    args = parser.parse_args()
    make = make_shared_dataset if args.shared else make_phased_dataset if args.phases else make_dataset
    write_csv(args.path, args.seed, make)
    print(f"Wrote {args.path}")
