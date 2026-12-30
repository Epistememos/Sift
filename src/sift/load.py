"""Read a CSV recording: exact times, and cells sorted into readings, missing and errors."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from sift.settings import Settings

NS_PER_UNIT = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
# 19 digits before the point: enough for any int64, and x 10**9 still fits in Polars' 38 digits.
EXACT_NUMBER = pl.Decimal(28, 9)
ISO_DATE = r"^(\d{4}-\d{2}-\d{2}.*)$"


class LoadError(ValueError):
    """The file cannot be read safely. The message says what is wrong and where."""


@dataclass(frozen=True)
class Recording:
    time_ns: np.ndarray  # int64
    time_text: pl.Series  # as written in the file, to quote as evidence
    channels: pl.DataFrame  # every cell as text


@dataclass(frozen=True)
class Cells:
    values: np.ndarray  # float64, NaN where there is no valid reading
    is_error: np.ndarray
    missing: dict[str, int]  # how many times each marker appears, most frequent first
    errors: dict[str, int]


def load_csv(path: Path, settings: Settings = Settings()) -> Recording:
    table = split_columns(read_text(path, settings.encoding))
    name = settings.time_column or table.columns[0]
    if name not in table.columns:
        raise LoadError(f"there is no column named {name!r}. The first one is {table.columns[0]!r}")
    time_text = table[name]
    return Recording(to_nanoseconds(time_text, settings.time_unit), time_text, table.drop(name))


def read_text(path: Path, encoding: str) -> str:
    try:
        return path.read_text(encoding=encoding)
    except UnicodeError:
        name = "UTF-8" if encoding == Settings.encoding else encoding
        raise LoadError(
            f"the file is not saved as {name}. For files from older Windows tools, try --encoding cp1252"
        ) from None
    except LookupError:
        raise LoadError(f"unknown encoding {encoding!r}") from None


def split_columns(text: str) -> pl.DataFrame:
    """Split the text into named columns, and stop if any line was lost or misread."""
    # Blank lines at the end are harmless. Excel can also leave rows made only of commas.
    # The last line with content keeps its commas: they stand for blank cells.
    end = text.find("\n", len(text.rstrip(", \t\n")))
    text = text if end == -1 else text[:end]
    if not text:
        raise LoadError("the file is empty")
    lines = text.count("\n") + 1
    header = text[: text.find("\n")] if lines > 1 else text
    written = [name.strip() for name in next(csv.reader([header]), [])]
    if len(written) < 2:
        raise LoadError("line 1: found only one column. Sift expects commas between columns")
    if lines == 1:
        raise LoadError("the file has no readings")
    names = [name or f"unnamed_{i}" for i, name in enumerate(written, 1)]
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        raise LoadError(f"line 1: more than one column is named {repeated[0]!r}")

    try:
        table = pl.read_csv(
            text.encode(), has_header=False, skip_lines=1, schema=dict.fromkeys(names, pl.String)
        )
    except pl.exceptions.PolarsError:
        raise LoadError(describe_bad_line(text, len(names))) from None
    # A stray quote mark can merge several lines into one cell without any error.
    if table.height != lines - 1:
        raise LoadError(describe_bad_line(text, len(names)))

    # A comma at the end of every line makes an extra column with no name and no content.
    empty = [n for n, name in zip(names, written) if not name and (stripped(table[n]) == "").all()]
    return table.drop(empty)


def describe_bad_line(text: str, width: int) -> str:
    """Find the first line that explains why the file could not be split into columns."""
    for number, line in enumerate(text.split("\n"), 1):
        if line.count('"') % 2:
            return f"line {number}: unmatched quote mark"
        found = len(next(csv.reader([line]), []))
        if found > width:
            return f"line {number}: {found} values, but the header has {width} columns"
    return "the file could not be split into columns. Check its quote marks"


def to_nanoseconds(text: pl.Series, unit: str = "s") -> np.ndarray:
    """Convert times to whole nanoseconds, without going through rounded decimals."""
    text = stripped(text)
    numbers = text.cast(EXACT_NUMBER, strict=False)
    if numbers[0] is not None:
        times = (numbers * NS_PER_UNIT[unit]).round(0).cast(pl.Int64, strict=False)
        expected = "a number, like the first time"
    else:
        # Polars also accepts 01/02/2026, which could be January or February. Only ISO is safe.
        dates = text.str.extract(ISO_DATE)
        times = dates.str.to_datetime(time_unit="ns", strict=False).cast(pl.Int64)
        expected = "a number or an ISO date such as 2026-12-28T14:03:00"

    if times.null_count():
        row = times.is_null().arg_true()[0]
        problem = f"the time {text[row][:40]!r} is not {expected}" if text[row] else "the time is missing"
        raise LoadError(f"line {line_number(row)}: {problem}")
    time_ns = times.to_numpy()
    backwards = np.flatnonzero(np.diff(time_ns) < 0)
    if backwards.size:
        row = int(backwards[0]) + 1
        raise LoadError(f"line {line_number(row)}: time goes backwards, from {text[row - 1]} to {text[row]}")
    return time_ns


def parse_cells(text: pl.Series, settings: Settings = Settings()) -> Cells:
    """Sort the cells of one channel into readings, missing cells and errors."""
    text = stripped(text)
    numbers = text.cast(pl.Float64, strict=False)
    not_number = ~numbers.is_finite().fill_null(False)
    # Usually there are few of these, so comparing only them with the markers is much faster.
    words = pl.select(pl.when(not_number).then(text)).to_series().str.to_lowercase()
    is_error = matches(words, numbers, settings.error_values)
    is_missing = matches(words, numbers, settings.missing_values) & ~is_error
    # Anything else that is not a finite number is an error too.
    is_error |= not_number & ~is_missing

    values = numbers.to_numpy(writable=True)
    values[(is_error | is_missing).to_numpy()] = np.nan
    return Cells(values, is_error.to_numpy(), count_markers(text, is_missing), count_markers(text, is_error))


def matches(words: pl.Series, numbers: pl.Series, markers: tuple[str, ...]) -> pl.Series:
    """Tell which cells equal a marker, by text or by value (-9999 also matches -9999.00)."""
    marker_text = pl.Series(markers, dtype=pl.String).str.to_lowercase()
    marker_numbers = marker_text.cast(pl.Float64, strict=False)
    marker_numbers = marker_numbers.filter(marker_numbers.is_finite().fill_null(False))
    by_text = words.is_in(marker_text.to_list()).fill_null(False)
    return by_text | numbers.is_in(marker_numbers.to_list()).fill_null(False)


def count_markers(text: pl.Series, mask: pl.Series) -> dict[str, int]:
    counts = text.rename("marker").filter(mask).value_counts()
    # Sorted by name as well, so that equal counts always come out in the same order.
    return dict(counts.sort(["count", "marker"], descending=[True, False]).iter_rows())


def stripped(text: pl.Series) -> pl.Series:
    return text.fill_null("").str.strip_chars()


def line_number(row: int) -> int:
    """Line in the file as a text editor shows it: the header is line 1."""
    return row + 2
