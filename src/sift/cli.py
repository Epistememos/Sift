"""The `sift` command: profile a CSV file, save the JSON file and print a summary."""

import argparse
import math
import re
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

from sift.load import ISO_DATE, NS_PER_UNIT, LoadError, load_csv
from sift.profile import profile_recording
from sift.report import build_report, write_report
from sift.settings import Settings

# Settings that --set can change. The others have their own option.
LIMITS = {field.name: field for field in fields(Settings) if field.type in (int, float, tuple[float, float])}
NOT_CHECKED = {"not_assessable", "not_numeric", "empty"}
MAX_SHOWN = 3  # stretches or silences per channel in the summary
MAX_FREEZES = 5  # shared freezes in the summary
MAX_NAMES = 10  # channels named for each shared freeze
WIDTH = 100  # of the lists of names


def main(arguments: list[str] | None = None) -> None:
    options = read_options(arguments)
    settings = make_settings(options)
    output = options.output or Path(f"{options.file.stem}.profile.json")
    try:
        check_output(output, options.file)
        recording = load_csv(options.file, settings)
        report = build_report(options.file, recording, profile_recording(recording, settings), settings)
        write_report(report, output)
    except LoadError as error:
        sys.exit(f"sift: {options.file}: {error}")
    except OSError as error:
        sys.exit(f"sift: {error.filename or options.file}: {error.strerror or error}")
    except MemoryError:
        sys.exit(f"sift: {options.file}: not enough memory. Sift needs up to 8 times the size of the file")
    # Some terminals cannot show every character of a channel name. Print "?" instead of failing.
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(summarize(report, options.all)))
    print(f"\nFull profile saved in {output}")


# Options


def read_options(arguments: list[str] | None) -> argparse.Namespace:
    defaults = ", ".join(f"{name}={format_limit(field.default)}" for name, field in LIMITS.items())
    parser = argparse.ArgumentParser(
        prog="sift",
        description="Profile the channels of a CSV recording, and flag the ones that look dead, stuck or silent.",
        epilog=f"Limits for --set, with their default values: {defaults}",
        allow_abbrev=False,
    )
    add = parser.add_argument
    add("file", type=Path, help="CSV file with one time column and one column per channel")
    add("--all", action="store_true", help="also show the statistics of every channel")
    add("--output", type=Path, metavar="FILE", help="JSON file to write (default: <file name>.profile.json, here)")
    add("--time-column", metavar="NAME", help="column with the times (default: the first one)")
    add("--time-unit", choices=NS_PER_UNIT, default="s", help="unit of times that are not dates (default: s)")
    add("--rate", type=read_rate, metavar="HZ", help="for a file without times: how many rows per second it has")
    add("--encoding", default=Settings.encoding, help="how the text is saved, such as cp1252 (default: UTF-8)")
    add("--missing-value", action="append", default=[], metavar="TEXT", help="also count this as a missing cell")
    add("--error-value", action="append", default=[], metavar="TEXT", help="count this as an error, such as -9999")
    add("--set", action="append", default=[], type=read_limit, metavar="NAME=VALUE", help="change a limit")
    options = parser.parse_args(arguments)
    if options.rate and (options.time_column or options.time_unit != "s"):
        parser.error("--rate is for files without times: it cannot be used with --time-column or --time-unit")
    return options


def read_rate(text: str) -> float:
    try:
        rate = float(text)
    except ValueError:
        rate = 0
    if not 0 < rate < math.inf:
        raise argparse.ArgumentTypeError("it needs a number above 0, such as 1000")
    return rate


def read_limit(text: str) -> tuple[str, object]:
    """Read one NAME=VALUE. Every limit is a number above 0, except the pair of percentiles."""
    name, _, value = (part.strip() for part in text.partition("="))
    if name not in LIMITS:
        raise argparse.ArgumentTypeError(f"there is no limit named {name!r}. Choose from: {', '.join(LIMITS)}")
    try:
        numbers = [float(part) for part in value.split(",")]
    except ValueError:
        numbers = []
    # Whole numbers are saved like the defaults: 100, not 100.0.
    numbers = [int(number) if number.is_integer() else number for number in numbers]
    kind = LIMITS[name].type
    if kind not in (int, float):
        if len(numbers) != 2 or not 0 <= numbers[0] < numbers[1] <= 100:
            raise argparse.ArgumentTypeError(f"{name} needs two numbers from 0 to 100, such as 1,99")
        return name, tuple(numbers)
    if name == "together_max_difference" and numbers and numbers[0] >= 0.5:
        raise argparse.ArgumentTypeError(f"{name} needs a number above 0 and below 0.5")
    if len(numbers) != 1 or not 0 < numbers[0] < math.inf or (kind is int and not isinstance(numbers[0], int)):
        raise argparse.ArgumentTypeError(f"{name} needs a {'whole ' if kind is int else ''}number above 0")
    return name, numbers[0]


def format_limit(value: object) -> str:
    return ",".join(map(str, value)) if isinstance(value, tuple) else str(value)


def make_settings(options: argparse.Namespace) -> Settings:
    return Settings(
        time_column=options.time_column,
        time_unit=options.time_unit,
        rate_hz=options.rate,
        encoding=options.encoding,
        missing_values=(*Settings.missing_values, *options.missing_value),
        error_values=(*Settings.error_values, *options.error_value),
        **dict(options.set),
    )


def check_output(output: Path, source: Path) -> None:
    """Stop before any work if the JSON file could replace a recording or cannot be saved."""
    if output.suffix.lower() != ".json":
        sys.exit(f"sift: {output}: the output file must end in .json")
    if output.exists() and source.exists() and output.samefile(source):
        sys.exit(f"sift: {output}: the output file is the recording itself")
    if not output.parent.is_dir():
        sys.exit(f"sift: {output.parent}: this folder does not exist")


# Summary. It only uses the content of the JSON file, so the two cannot disagree.


def summarize(report: dict, show_all: bool) -> Iterator[str]:
    recording, channels = report["recording"], report["channels"]
    yield f"{report['input']['name']}: {len(channels)} channels, {recording['rows']:,} rows"
    yield from describe_times(recording, report["settings"])
    problems, constant, unchecked = {}, {}, {}
    for name, channel in channels.items():
        flags = set(channel["flags"])
        if flags - NOT_CHECKED - {"dead"}:
            # A freeze shared with other channels is listed once, as a shared freeze.
            if list_own_stretches(channel) or channel["silences"]:
                problems[name] = channel
        elif "dead" in flags:
            constant[name] = channel
        elif flags:
            unchecked[name] = channel
    freezes = report["shared_freezes"]
    yield from list_freezes(freezes)
    title = "with another possible problem" if freezes else "with a possible problem"
    yield from list_channels(title, problems, report["settings"])
    yield from list_constant(constant)
    yield from list_channels("that could not be checked", unchecked, report["settings"])
    if show_all:
        yield from make_table(channels)


def describe_times(recording: dict, settings: dict) -> Iterator[str]:
    timing, duration = recording["timing"], time_in_words(recording["duration_s"])
    if recording["time_column"] is None:
        yield f"Time: calculated from the row number, at {settings['rate_hz']:,.10g} rows per second"
        yield f"      from 0 to {recording['end']} s, lasts {duration}. Gaps in the recording cannot be seen"
        return
    unit = "dates" if re.match(ISO_DATE, recording["start"].strip()) else f"in {settings['time_unit']}"
    yield f"Time: {recording['time_column']} ({unit}), from {recording['start']} to {recording['end']}"
    yield (
        f"      lasts {duration}, "
        f"{rate_in_words(timing['typical_rate_hz'])}, "
        f"largest gap {time_in_words(timing['largest_gap_s'])}, {timing['duplicates']:,} duplicate times"
    )


def list_freezes(freezes: list[dict]) -> Iterator[str]:
    """Describe the longest shared freezes. The possible causes stay apart from what was observed."""
    yield f"\n{len(freezes)} shared freeze{'' if len(freezes) == 1 else 's'}{':' if freezes else ''}"
    longest = sorted(freezes, key=lambda freeze: -freeze["observation"]["duration_s"])
    for freeze in longest[:MAX_FREEZES]:
        seen = freeze["observation"]
        number, duration = freeze["number"], time_in_words(seen["duration_s"])
        yield f"  #{number}: {duration}, from {seen['start']} to {seen['end']}"
        measurements, on_off = seen["measurements"], seen["on_off"]
        # For a measurement, holding always counts as unusual here. Switches often stay the same for long.
        named = [*measurements["flagged"], *measurements["also_held"]]
        for title, group, unusual in (("measurements", measurements, named), ("on/off", on_off, on_off["flagged"])):
            if line := describe_group(group, unusual):
                yield from wrap(f"      {title}: {line}", indent=8)
        *others, last = freeze["possible_causes"]
        yield from wrap(f"      possible causes: {', '.join(others)} or {last}", indent=8)
    if len(freezes) > MAX_FREEZES:
        yield f"  and {len(freezes) - MAX_FREEZES:,} more, listed in the JSON file"


def describe_group(group: dict, unusual: list[str]) -> str:
    """Say how many channels held their value, and name the unusual ones unless every channel held."""
    held, changed = len(group["flagged"]) + len(group["also_held"]), len(group["changed"])
    if not held + changed:
        return ""
    text = f"{held} of {held + changed} held their value"
    if unusual and changed:
        hidden = len(unusual) - MAX_NAMES
        names = ", ".join(unusual[:MAX_NAMES]) + (f" and {hidden:,} more" if hidden > 0 else "")
        text += f" ({names})" if len(unusual) == held else f", unusually long for {names}"
    text += f", {changed} kept changing" if changed else ""
    unknown = len(group["not_judged"])
    return text + (f", {unknown} could not be judged" if unknown else "")


def list_channels(title: str, channels: dict[str, dict], settings: dict) -> Iterator[str]:
    yield count_channels(title, channels)
    width = max(map(len, channels), default=0)
    for name, channel in channels.items():
        for i, line in enumerate(explain(channel, settings)):
            yield f"  {name if i == 0 else '':{width}}  {line}"


def list_constant(channels: dict[str, dict]) -> Iterator[str]:
    """Group the channels that never changed by value. Most are normal, such as switches that never moved."""
    yield count_channels("that never changed", channels)
    names: dict[float, list[str]] = {}
    for name, channel in channels.items():
        names.setdefault(channel["longest_stretch"]["value"], []).append(name)
    # The rarest values first, because they are the most likely to be a dead sensor.
    for value, group in sorted(names.items(), key=lambda item: len(item[1])):
        yield from wrap(f"  always {value:.10g}: {', '.join(group)}", indent=4)


def wrap(line: str, indent: int) -> list[str]:
    return textwrap.wrap(
        line, WIDTH, subsequent_indent=" " * indent, break_long_words=False, break_on_hyphens=False
    )


def count_channels(title: str, channels: dict[str, dict]) -> str:
    return f"\n{len(channels)} channel{'' if len(channels) == 1 else 's'} {title}{':' if channels else ''}"


def list_own_stretches(channel: dict) -> list[dict]:
    """Leave out the shared freezes, unless an error came first: that is specific to the channel."""
    return [stretch for stretch in channel["stuck"] if stretch["shared_freeze"] is None or stretch["after_error"]]


def explain(channel: dict, settings: dict) -> Iterator[str]:
    """Say in plain words why a channel is flagged, with the evidence."""
    flags = channel["flags"]
    if "dead" in flags:
        yield f"dead: always {channel['longest_stretch']['value']:.10g}"
    if "not_assessable" in flags:
        yield f"not assessable: fewer than {settings['min_changes']} value changes"
    if "not_numeric" in flags:
        yield f"not numeric: contains {', '.join(list(channel['errors']['markers'])[:MAX_SHOWN])}"
    if "empty" in flags:
        yield "empty: only missing cells"

    # With many errors, a link can be a coincidence.
    share = f"errors are {100 * (channel['errors']['share'] or 0):.2g}% of its filled cells"
    stuck = sorted(list_own_stretches(channel), key=lambda stretch: -stretch["repeats"])
    for stretch in stuck[:MAX_SHOWN]:
        yield (
            f"{stretch['level'].replace('_', ' ')} stuck: held {stretch['value']:.10g} "
            f"for {time_in_words(stretch['duration_s'])}, from {stretch['start']} to {stretch['end']} "
            f"(score {stretch['score']:,.0f}){f', after an error ({share})' if stretch['after_error'] else ''}"
        )
    silences = sorted(channel["silences"], key=lambda silence: -silence["duration_s"])
    for silence in silences[:MAX_SHOWN]:
        yield (
            f"{'stopped after an error' if silence['after_error'] else 'silent'}: "
            f"no reading for {time_in_words(silence['duration_s'])}, "
            f"from {silence['start']} to {silence['end']}"
            f"{f' ({share})' if silence['after_error'] else ''}"
        )
    hidden = len(stuck[MAX_SHOWN:]) + len(silences[MAX_SHOWN:])
    if hidden:
        yield f"and {hidden:,} more, listed in the JSON file"


def make_table(channels: dict[str, dict]) -> Iterator[str]:
    """Show the main statistics of every channel."""
    titles = ("readings", "missing", "errors", "rate Hz", "min", "max", "mean", "median", "std", "entropy")
    width = max(len("channel"), *map(len, channels))
    yield "\nAll channels:"
    yield f"  {'channel':{width}}" + "".join(f"{title:>12}" for title in titles)
    for name, channel in channels.items():
        values = channel["values"]
        counts = (channel["readings"], channel["missing"]["count"], channel["errors"]["count"])
        numbers = (
            channel["timing"]["typical_rate_hz"],
            *(values[key] for key in ("min", "max", "mean", "median", "std")),
            channel["entropy"]["bits"],
        )
        cells = [f"{count:,}" for count in counts] + ["-" if n is None else f"{n:.5g}" for n in numbers]
        yield f"  {name:{width}}" + "".join(f"{cell:>12}" for cell in cells)


def time_in_words(seconds: float) -> str:
    """Write a duration with its two largest units: 9.99 s, 2 min 3 s, 20 h 28 min, 150 days 22 h."""
    # Rounded before choosing the units, so that 59.999 s becomes 1 min and not 60 s.
    if float(f"{seconds:.3g}") < 60:
        return f"{seconds:.3g} s"
    if round(seconds) < 3600:
        large, small, units = *divmod(round(seconds), 60), ("min", "s")
    elif round(seconds / 60) < 24 * 60:
        large, small, units = *divmod(round(seconds / 60), 60), ("h", "min")
    else:
        large, small, units = *divmod(round(seconds / 3600), 24), ("days", "h")
    if (large, units[0]) == (1, "days"):
        units = ("day", "h")
    return f"{large:,} {units[0]}" + (f" {small} {units[1]}" if small else "")


def rate_in_words(rate_hz: float | None) -> str:
    if rate_hz is None:
        return "unknown sample rate"
    if rate_hz <= 1:
        return f"about one row every {time_in_words(1 / rate_hz)}"
    return f"about {rate_hz:,.0f} rows per second" if rate_hz >= 100 else f"about {rate_hz:.3g} rows per second"
