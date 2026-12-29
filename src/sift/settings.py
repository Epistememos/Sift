"""Every option and threshold, with its default value."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Reading the file
    time_column: str | None = None  # None means the first column
    time_unit: str = "s"  # s, ms, us or ns; not used when times are dates
    encoding: str = "utf-8-sig"  # UTF-8, with or without the mark Excel puts at the start

    # Cells that hold no reading. Upper and lower case are the same, and numbers match by value.
    # A marker in both lists counts as an error.
    missing_values: tuple[str, ...] = ("", "nan", "na", "n/a", "#n/a", "null")
    error_values: tuple[str, ...] = ()

    # Statistics. A few spikes outside these percentiles do not decide the entropy or the roughness.
    usual_percentiles: tuple[float, float] = (1, 99)
    entropy_bins: int = 64
