"""Every option and threshold, with its default value."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Reading the file
    time_column: str | None = None  # None means the first column
    time_unit: str = "s"  # s, ms, us or ns; not used when times are dates
    rate_hz: float | None = None  # for files without times: rows per second, to calculate them
    encoding: str = "utf-8-sig"  # UTF-8, with or without the mark Excel puts at the start

    # Cells that hold no reading. Upper and lower case are the same, and numbers match by value.
    # A marker in both lists counts as an error.
    missing_values: tuple[str, ...] = ("", "nan", "na", "n/a", "#n/a", "null")
    error_values: tuple[str, ...] = ()

    # Statistics. A few spikes outside these percentiles do not decide the entropy or the roughness.
    usual_percentiles: tuple[float, float] = (1, 99)
    entropy_bins: int = 64

    # Dead and stuck channels. The score is how long a value was held, compared with what is
    # typical for the channel. The lead compares it with the channel's longest other stretch.
    min_changes: int = 10  # with fewer value changes, nothing is typical: not assessable
    stuck_min_seconds: float = 1
    stuck_score: float = 100
    stuck_strong_score: float = 1_000
    # A lower score is enough when no other stretch comes close. Slow sensors need this.
    stuck_alone_score: float = 20
    stuck_alone_lead: float = 4

    # Channels that freeze together: how much their starts and ends may differ, as a share of the
    # shorter freeze. It must stay below 0.5.
    together_max_difference: float = 0.1

    # Errors. Steps are the channel's typical time between readings.
    error_link_steps: float = 2  # how close an error must be to a freeze or a silence

    # Silent channels: no valid reading for a long time, whether an error came first or not
    silence_min_seconds: float = 1
    silence_min_steps: float = 100

    # Report
    max_markers: int = 20  # a text column can hold thousands of different words
