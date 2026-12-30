"""Synthetic test recording with known faults, and the answer key for each channel.

Run `uv run python tests/synthetic.py` to write the file and look at it.
"""

import argparse
import zlib
from dataclasses import dataclass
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


def make_dataset(seed: int = 0) -> tuple[pl.DataFrame, dict[str, Truth]]:
    """Return the recording as text cells, and the answer key by channel name."""

    def stream(name: str) -> np.random.Generator:
        # Seeded by name, so adding a channel does not change the others.
        return np.random.default_rng([seed, zlib.crc32(name.encode())])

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


def write_csv(path: Path, seed: int = 0) -> None:
    # Fixed line ending, so the file is identical on every operating system.
    make_dataset(seed)[0].write_csv(path, line_terminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the synthetic recording to a CSV file.")
    parser.add_argument("path", nargs="?", type=Path, default=Path("synthetic.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    write_csv(args.path, args.seed)
    print(f"Wrote {args.path}")
