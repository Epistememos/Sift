"""Check that files load exactly, or stop with an error that names the right line."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synthetic import ROWS, TIME_COLUMN, make_dataset, write_csv

from sift.load import LoadError, Recording, load_csv, parse_cells, to_nanoseconds, write_seconds
from sift.settings import Settings


def load(folder: Path, content: str | bytes, **options: object) -> Recording:
    path = folder / "test.csv"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return load_csv(path, Settings(**options))


def cells(*text: str | None, **options: object):
    return parse_cells(pl.Series(text, dtype=pl.String), Settings(**options))


# The synthetic recording


def test_synthetic_recording_loads_exactly(tmp_path: Path) -> None:
    write_csv(tmp_path / "synthetic.csv")
    recording = load_csv(tmp_path / "synthetic.csv")
    data, truth = make_dataset()
    # The file has 6 decimals: without the point, the text is a whole number of microseconds.
    expected = [int(t.replace(".", "")) * 1000 for t in data[TIME_COLUMN]]
    assert recording.time_ns.tolist() == expected
    assert recording.time_text.to_list() == data[TIME_COLUMN].to_list()
    assert recording.channels.columns == list(truth)
    for name in truth:
        parsed = parse_cells(recording.channels[name])
        blanks, errors = data[name].null_count(), (data[name] == "ERR").sum()
        if name != "ST-501":
            assert parsed.missing == ({"": blanks} if blanks else {})
            assert parsed.errors == ({"ERR": errors} if errors else {})
            assert np.isfinite(parsed.values).sum() == ROWS - blanks - errors


@pytest.mark.parametrize("ending", ["", "\n", "\n\n", "\n,,\n , ,\n"])
@pytest.mark.parametrize("row", ["5,1,", "5,,", "5,,2"])
def test_only_row_can_end_with_blank_cells(tmp_path: Path, row: str, ending: str) -> None:
    recording = load(tmp_path, f"t,a,b\n{row}{ending}")
    assert recording.time_text.to_list() == ["5"]
    assert recording.channels.rows() == [tuple(cell or None for cell in row.split(",")[1:])]


# Times


@pytest.mark.parametrize("step", [100_000, 1_000, 1])
def test_fast_clock_is_exact(step: int) -> None:
    expected = 1_798_466_580_123_456_789 + step * np.arange(1000)
    text = pl.Series([f"{t // 10**9}.{t % 10**9:09d}" for t in expected.tolist()])
    assert np.array_equal(to_nanoseconds(text), expected)


@pytest.mark.parametrize(
    ("unit", "text", "expected"),
    [
        ("s", ["0", " 0.5", "1.5e1"], [0, 500_000_000, 15_000_000_000]),
        ("s", ["-1", "0.30000000000000004"], [-1_000_000_000, 300_000_000]),
        ("ms", ["0", "12.5"], [0, 12_500_000]),
        ("us", ["0", "12.5"], [0, 12_500]),
        ("ns", ["1798466580123456789"], [1_798_466_580_123_456_789]),
        ("s", ["1970-01-01T00:00:01", "1970-01-01T00:00:01.250000001"], [10**9, 1_250_000_001]),
        ("s", ["1970-01-01 02:00:00+02:00", "1970-01-01 01:00:01+01:00"], [0, 10**9]),
        ("s", ["1970-01-01T00:00:01Z", "1970-01-01T00:00:01.5Z"], [10**9, 1_500_000_000]),
    ],
)
def test_time_formats(unit: str, text: list[str], expected: list[int]) -> None:
    assert to_nanoseconds(pl.Series(text), unit).tolist() == expected


@pytest.mark.parametrize(
    ("times", "message"),
    [
        (["0", "", "2"], "line 3: the time is missing"),
        (["0", "1", "x"], "line 4: the time 'x' is not a number"),
        (["0", "1", "nan"], "line 4: the time 'nan' is not a number"),
        (["0", "1e25"], "line 3: the time '1e25' is not a number"),
        (["0", "2", "1.5"], "line 4: time goes backwards, from 2 to 1.5"),
        (["01/02/2026 14:03:00", "02/02/2026 14:03:00"], "line 2: the time '01/02/2026 14:03:00' is not"),
        (["2026-12-28", "2026-13-40"], "line 3: the time '2026-13-40' is not"),
        (["2026-12-28T00:00:00", "5"], "line 3: the time '5' is not"),
    ],
)
def test_bad_time_names_the_line(times: list[str], message: str) -> None:
    with pytest.raises(LoadError) as error:
        to_nanoseconds(pl.Series(times))
    assert str(error.value).startswith(message)


# Files that must stop


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "the file is empty"),
        ("\n,,\n", "the file is empty"),
        ("t,a\n", "the file has no readings"),
        ("t;a\n0;1,5\n", "line 1: found only one column"),
        ("t\ta\n0\t1\n", "line 1: found only one column"),
        ("t,a,a\n0,1,2\n", "line 1: more than one column is named 'a'"),
        ("t,a, a\n0,1,2\n", "line 1: more than one column is named 'a'"),
        ("t,a\n0,1\n1,2,3\n", "line 3: 3 values, but the header has 2 columns"),
        ('t,"5 pipe,b\n0,1,1\n1,2,2\n', "line 1: unmatched quote mark"),
        ('t,a\n0,5" x\n1,2\n', "line 2: unmatched quote mark"),
        ('t,a,b\n0,1,1\n1,"2,2\n2,3,3\n', "line 3: unmatched quote mark"),
        ('t,a,b\n0,"1,1\n1,2,2\n2,3",3\n3,4,4\n', "line 2: unmatched quote mark"),
        ("t,a,b\n0,1\n1,2\n", "line 1: the header has 3 names, but no line has values for more than 2 of them"),
        ("t,a,b,c\n0,1\n1,2,3\n2\n", "line 1: the header has 4 names, but no line has values for more than 3"),
        ('t,a,b\n0,"1,5"\n1,2\n', "line 1: the header has 3 names, but no line has values for more than 2"),
        ("t,a,b\n0,1\n", "line 1: the header has 3 names"),
        ("t,a,b\n0,1\n1,2,3,4\n", "line 3: 4 values, but the header has 3 columns"),
        ("t,a\n\n0,1\n", "line 2: the time is missing"),
        ("t,a\ns,bar\n0,1\n", "line 2: the time 's' is not"),
        ("Test,12\nDate,today\nt,a\n0,1\n", "line 2: the time 'Date' is not"),
        ("t,a\n0,1\n\n2,3\n", "line 3: the time is missing"),
        (b"t,a\n0,1\n1,2\n\x00\x00\x00", "line 4: the time '\\x00\\x00\\x00' is not"),
        ("t,T [°C]\n0,1\n".encode("cp1252"), "the file is not saved as UTF-8"),
        ("t,a\n0,1\n".encode("utf-16"), "the file is not saved as UTF-8"),
    ],
)
def test_bad_file_stops_with_a_clear_error(tmp_path: Path, content: str | bytes, message: str) -> None:
    with pytest.raises(LoadError) as error:
        load(tmp_path, content)
    assert str(error.value).startswith(message)


def test_unknown_time_column_or_encoding_stops(tmp_path: Path) -> None:
    with pytest.raises(LoadError, match="no column named 'x'"):
        load(tmp_path, "t,a\n0,1\n", time_column="x")
    with pytest.raises(LoadError, match="unknown encoding"):
        load(tmp_path, "t,a\n0,1\n", encoding="klingon")


# Files without times


@pytest.mark.parametrize(
    ("rate_hz", "times", "text"),
    [
        (1_000, [0, 10**6, 2 * 10**6], ["0", "0.001", "0.002"]),
        (0.5, [0, 2 * 10**9, 4 * 10**9], ["0", "2", "4"]),
        (3, [0, 333_333_333, 666_666_667], ["0", "0.333333333", "0.666666667"]),
    ],
)
def test_times_calculated_from_the_rate(tmp_path: Path, rate_hz: float, times: list[int], text: list[str]) -> None:
    # The first column goes down, so it is not a time.
    recording = load(tmp_path, "a,b\n9,1\n8,2\n7,3\n", rate_hz=rate_hz)
    assert recording.time_ns.tolist() == times
    assert (recording.time_text.to_list(), recording.time_text.name) == (text, "")
    assert recording.channels.to_dict(as_series=False) == {"a": ["9", "8", "7"], "b": ["1", "2", "3"]}


def test_calculated_times_are_written_exactly() -> None:
    times = np.array([0, 1, 10, 999_999_999, 10**9, 10 * 10**9, 12_345_000_000, 3_600 * 10**9 + 20])
    text = write_seconds(times)
    assert text.to_list() == ["0", "0.000000001", "0.00000001", "0.999999999", "1", "10", "12.345", "3600.00000002"]
    assert to_nanoseconds(text).tolist() == times.tolist()


def test_one_channel_without_times(tmp_path: Path) -> None:
    recording = load(tmp_path, "a\n5\n\n7\n", rate_hz=10)
    assert recording.channels["a"].to_list() == ["5", None, "7"]
    for header in ("a;b", "a\tb"):
        with pytest.raises(LoadError, match="only one column"):
            load(tmp_path, f"{header}\n1\n", rate_hz=10)


def test_the_column_used_as_time_is_named(tmp_path: Path) -> None:
    with pytest.raises(LoadError) as error:
        load(tmp_path, "Force (N),b\n9.5,1\n8.5,2\n")
    assert str(error.value) == (
        "line 3: time goes backwards, from 9.5 to 8.5, in the column 'Force (N)'. If these are not "
        "the times, use --time-column, or --rate for a file without times"
    )


# Files that must load


@pytest.mark.parametrize(
    "lines",
    [
        ["0,1", "1,2,3", "2,4"],  # blank cells left out, also in the first line
        ["0", "1,2,3", "2,4"],
        ["0,1", "1,2", "2,4,"],  # one line shows that the last cell is blank
    ],
)
def test_blank_cells_can_be_left_out_at_the_end_of_a_line(tmp_path: Path, lines: list[str]) -> None:
    recording = load(tmp_path, "\n".join(["t,a,b", *lines]) + "\n")
    expected = [[*(cell or None for cell in line.split(",")), None, None][1:3] for line in lines]
    assert recording.time_text.to_list() == ["0", "1", "2"]
    assert [list(row) for row in recording.channels.rows()] == expected


def test_comma_only_at_the_end_of_the_header(tmp_path: Path) -> None:
    recording = load(tmp_path, "t,a,\n0,1\n1,2\n")
    assert recording.channels.to_dict(as_series=False) == {"a": ["1", "2"]}


@pytest.mark.parametrize(
    "content",
    [
        "t,a\n0,1\n1,2",
        "t,a\r\n0,1\r\n1,2\r\n",
        "t,a\r0,1\r1,2\r",
        b"\xef\xbb\xbft,a\n0,1\n1,2\n",
        "t,a\n0,1\n1,2\n\n\n",
        "t,a\n0,1\n1,2\n,\n,\n",
        "t,a,\n0,1,\n1,2,\n",
        " t , a \n0, 1\n1, 2\n",
        't,"a"\n0,"1"\n"1",2\n',
    ],
)
def test_harmless_differences_give_the_same_result(tmp_path: Path, content: str | bytes) -> None:
    recording = load(tmp_path, content)
    assert recording.time_ns.tolist() == [0, 10**9]
    assert recording.channels.columns == ["a"]
    assert parse_cells(recording.channels["a"]).values.tolist() == [1, 2]


def test_other_encoding_time_column_and_names(tmp_path: Path) -> None:
    recording = load(tmp_path, "T [°C],t\n5,0\n".encode("cp1252"), encoding="cp1252", time_column="t")
    assert recording.channels.columns == ["T [°C]"]
    # Read by Polars alone, this name would swallow the lines after it.
    recording = load(tmp_path, 't,5" pipe,b\n0,1,1\n1,2,2\n')
    assert recording.channels.rows() == [("1", "1"), ("2", "2")]
    assert recording.channels.columns == ['5" pipe', "b"]
    # A column with readings but no name is kept. Saving from pandas leaves the first one unnamed.
    recording = load(tmp_path, ",a,\n0,1,7\n")
    assert recording.time_text.name == "unnamed_1"
    assert recording.channels.columns == ["a", "unnamed_3"]


# Cells


def test_missing_and_errors_are_counted_apart() -> None:
    result = cells("1.5", None, "", "ERR", "NaN", "nan", " ERR ", "inf", "#N/A", " 2 ", "1,234.5")
    assert result.missing == {"": 2, "#N/A": 1, "NaN": 1, "nan": 1}
    assert result.errors == {"ERR": 2, "1,234.5": 1, "inf": 1}
    assert np.flatnonzero(np.isfinite(result.values)).tolist() == [0, 9]
    assert np.flatnonzero(result.is_error).tolist() == [3, 6, 7, 10]


def test_markers_can_be_changed() -> None:
    text = ("1", "-9999.00", "NaN", "off")
    assert cells(*text).errors == {"off": 1}
    result = cells(*text, missing_values=("-9999", "OFF"), error_values=("nan",))
    assert result.missing == {"-9999.00": 1, "off": 1}
    assert result.errors == {"NaN": 1}
    # In both lists: the error wins.
    assert cells("-9999", missing_values=("-9999",), error_values=("-9999",)).errors == {"-9999": 1}
