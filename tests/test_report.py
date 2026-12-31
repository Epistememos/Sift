"""Check the JSON file from start to end: CSV file in, report out, evidence found again in the CSV file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from synthetic import GAP_US, ROWS, make_dataset, make_shared_dataset, write_csv

from sift.load import load_csv
from sift.profile import profile_recording
from sift.report import ALL_HELD, ONLY_ON_OFF, SOME_HELD, build_report, write_report
from sift.settings import Settings

pytestmark = pytest.mark.filterwarnings("error")


def run(path: Path, channels_at_once: int = 4, **options: object) -> bytes:
    """Do everything from the CSV file to the JSON file, and return its content."""
    settings = Settings(**options)
    recording = load_csv(path, settings)
    profile = profile_recording(recording, settings, channels_at_once)
    output = path.with_suffix(".profile.json")
    write_report(build_report(path, recording, profile, settings), output)
    return output.read_bytes()


def refuse(constant: str) -> None:
    raise ValueError(f"{constant} is not valid JSON")


def report_of(path: Path, **options: object) -> dict:
    return json.loads(run(path, **options), parse_constant=refuse)


def report_on(folder: Path, content: str, **options: object) -> dict:
    path = folder / "test.csv"
    path.write_text(content, encoding="utf-8", newline="\n")
    return report_of(path, **options)


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("report") / "synthetic.csv"
    write_csv(path)
    return path


@pytest.fixture(scope="module")
def report(csv_path: Path) -> dict:
    return report_of(csv_path)


# The synthetic recording


def test_every_channel_matches_the_answer_key(report: dict) -> None:
    truth = make_dataset()[1]
    assert list(report["channels"]) == list(truth)
    for name, expected in truth.items():
        channel = report["channels"][name]
        assert set(channel["flags"]) == set(expected.findings), name
        if expected.rows:
            evidence = [*channel["stuck"], *channel["silences"]] or [channel["longest_stretch"]]
            lines = [(item["first_line"], item["last_line"]) for item in evidence]
            assert lines == [(expected.rows[0] + 2, expected.rows[1] + 2)], name


def test_evidence_can_be_found_in_the_csv_file(report: dict, csv_path: Path) -> None:
    lines = csv_path.read_text(encoding="utf-8").split("\n")
    header = lines[0].split(",")
    checked = 0
    for name, channel in report["channels"].items():
        column = header.index(name)
        for item in [channel["longest_stretch"], *channel["stuck"]]:
            if item is None:
                continue
            first, last = item["first_line"], item["last_line"]
            # Line 1 of a text editor is the first item of the list.
            cells = [line.split(",") for line in lines[first - 1 : last]]
            assert (cells[0][0], cells[-1][0]) == (item["start"], item["end"])
            held = [float(row[column]) for row in cells if row[column] not in ("", "ERR")]
            assert held == [item["value"]] * item["repeats"], name
            checked += 1
        for item in channel["silences"]:
            cells = [line.split(",")[column] for line in lines[item["first_line"] - 1 : item["last_line"]]]
            assert set(cells) <= {"", "ERR"}
            assert (cells[0] == "ERR") == item["after_error"]
            checked += 1
    assert checked == 20  # 14 longest stretches, 4 stuck and 2 silences


def test_every_cell_is_counted_once(report: dict) -> None:
    for name, channel in report["channels"].items():
        assert channel["readings"] + channel["missing"]["count"] + channel["errors"]["count"] == ROWS, name
    slow, scattered, text = (report["channels"][name] for name in ("TT-202", "FT-403", "ST-501"))
    assert slow["missing"] == {"count": 10_800, "markers": {"": 10_800}, "other_markers": 0}
    assert slow["errors"] == {"share": 0, "count": 0, "markers": {}, "other_markers": 0}
    assert scattered["errors"]["share"] == pytest.approx(0.01, abs=0.003)
    assert text["errors"]["markers"] == {"CLOSED": 6_000, "OPEN": 6_000}


def test_recording_section(report: dict, csv_path: Path) -> None:
    first, *_, last = (line.split(",")[0] for line in csv_path.read_text().splitlines()[1:])
    recording = report["recording"]
    assert (recording["rows"], recording["time_column"]) == (ROWS, "time_s")
    assert (recording["start"], recording["end"]) == (first, last)
    assert recording["duration_s"] == pytest.approx(float(last) - float(first))
    assert recording["timing"]["largest_gap_s"] == pytest.approx(GAP_US / 1e6, abs=0.02)
    assert recording["timing"]["duplicates"] == 3
    # FT-402 is silent for its last 43 s, up to the end of the file.
    assert report["channels"]["FT-402"]["timing"]["largest_gap_s"] == pytest.approx(43, abs=0.02)


def test_what_cannot_be_calculated_is_null(report: dict) -> None:
    text, dead, valve = (report["channels"][name] for name in ("ST-501", "PT-103", "XV-301"))
    assert set(text["values"].values()) == set(text["entropy"].values()) == {None}
    assert text["longest_stretch"] is None
    assert (dead["values"]["std"], dead["texture"]["roughness"]) == (0, None)
    assert (valve["longest_stretch"]["score"], valve["longest_stretch"]["level"]) == (None, None)


# Shared freezes


@pytest.fixture(scope="module")
def shared_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("report") / "shared.csv"
    write_csv(path, make=make_shared_dataset)
    return path


def test_shared_freezes_can_be_found_in_the_csv_file(shared_path: Path) -> None:
    freezes = report_of(shared_path)["shared_freezes"]
    lines = [line.split(",") for line in shared_path.read_text(encoding="utf-8").split("\n")]
    assert [freeze["number"] for freeze in freezes] == [1, 2, 3]
    for freeze, expected in zip(freezes, make_shared_dataset()[1]):
        seen = freeze["observation"]
        assert (seen["first_line"], seen["last_line"]) == (expected.rows[0] + 2, expected.rows[1] + 2)
        rows = lines[seen["first_line"] - 1 : seen["last_line"]]
        assert (rows[0][0], rows[-1][0]) == (seen["start"], seen["end"])
        for group in (seen["measurements"], seen["on_off"]):
            for name in [*group["flagged"], *group["also_held"]]:
                assert len({row[lines[0].index(name)] for row in rows}) == 1
            for name in group["changed"]:
                assert len({row[lines[0].index(name)] for row in rows}) > 1
    assert freezes[0]["observation"]["measurements"]["share_held"] == 1
    assert freezes[1]["observation"]["measurements"]["share_held"] == pytest.approx(1 / 3)


def test_possible_causes_are_kept_apart_from_the_observation(shared_path: Path) -> None:
    freezes = report_of(shared_path)["shared_freezes"]
    assert all(set(freeze) == {"number", "observation", "possible_causes"} for freeze in freezes)
    assert set(freezes[0]["observation"]) == {
        *("start", "end", "first_line", "last_line", "duration_s"),
        *("start_spread_rows", "end_spread_rows", "measurements", "on_off"),
    }
    assert [freeze["possible_causes"] for freeze in freezes] == [list(ALL_HELD), list(SOME_HELD), list(ONLY_ON_OFF)]


def test_channels_keep_their_flags_and_point_to_the_shared_freeze(shared_path: Path) -> None:
    report = report_of(shared_path)
    numbers = {name: [s["shared_freeze"] for s in c["stuck"]] for name, c in report["channels"].items()}
    assert {name: found for name, found in numbers.items() if found} == {
        **{f"PT-{i}": [1, 2] for i in (1, 2, 3)},
        "PT-4": [1, None],
        "PT-5": [1, None],
        **{f"PT-{i}": [1] for i in (6, 7, 8)},
        "XV-1": [3],
        "XV-2": [3],
    }
    apart = report_of(shared_path, together_max_difference=0.0001)
    assert apart["shared_freezes"] == []
    for name, channel in report["channels"].items():
        assert channel["flags"] == apart["channels"][name]["flags"]
        assert len(channel["stuck"]) == len(apart["channels"][name]["stuck"])


def test_kind_is_saved(report: dict) -> None:
    kinds = {name: channel["kind"] for name, channel in report["channels"].items()}
    assert kinds.pop("XV-301") == kinds.pop("XV-302") == "on_off"
    assert (kinds.pop("PT-103"), kinds.pop("ST-501")) == ("constant", None)
    assert set(kinds.values()) == {"measurement"}
    assert report["shared_freezes"] == []


# Same data and settings, same file


@pytest.mark.parametrize("name", ["csv_path", "shared_path"])
def test_same_file_every_time_and_with_any_number_of_channels_at_once(
    name: str, request: pytest.FixtureRequest
) -> None:
    path = request.getfixturevalue(name)
    first = run(path)
    assert run(path) == first
    assert run(path, channels_at_once=1) == first
    assert run(path, channels_at_once=8) == first
    assert b"\r" not in first  # Windows would otherwise write other line endings


def test_report_does_not_depend_on_the_folder(tmp_path: Path, csv_path: Path) -> None:
    copy = tmp_path / csv_path.name
    copy.write_bytes(csv_path.read_bytes())
    assert run(copy) == run(csv_path)


def test_input_and_settings_are_recorded(report: dict, csv_path: Path) -> None:
    assert report["input"] == {
        "name": "synthetic.csv",
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    assert set(report["settings"]) == set(vars(Settings()))
    changed = report_of(csv_path, stuck_strong_score=100, missing_values=("", "err"))
    assert changed["settings"]["stuck_strong_score"] == 100
    assert changed["settings"]["missing_values"] == ["", "err"]
    # The settings are not only saved but used.
    assert changed["channels"]["PT-104A"]["flags"] == ["strongly_suspected_stuck"]
    assert changed["channels"]["FT-403"]["errors"]["count"] == 0


def test_statistics_use_the_settings(report: dict, csv_path: Path) -> None:
    changed = report_of(csv_path, entropy_bins=2, usual_percentiles=(25, 75))["channels"]["PT-101"]
    default = report["channels"]["PT-101"]
    assert changed["entropy"]["bits"] <= 1 < default["entropy"]["bits"]
    assert changed["entropy"]["low"] > default["entropy"]["low"]
    assert changed["texture"]["roughness"] != default["texture"]["roughness"]


# Small files, by hand


def test_small_file_by_hand(tmp_path: Path) -> None:
    channel = report_on(tmp_path, "t,a\n0,1\n1,\n2,4\n3,ERR\n4,1\n")["channels"]["a"]
    assert channel["flags"] == ["not_assessable"]
    assert channel["readings"] == 3
    assert channel["missing"] == {"count": 1, "markers": {"": 1}, "other_markers": 0}
    assert channel["errors"] == {"share": 0.25, "count": 1, "markers": {"ERR": 1}, "other_markers": 0}
    assert channel["values"] == {"min": 1, "max": 4, "mean": 2, "median": 1, "std": pytest.approx(3**0.5)}
    assert channel["timing"]["typical_rate_hz"] == 0.5
    assert (channel["texture"]["distinct"], channel["texture"]["unchanged"]) == (2, 0)
    stretch = channel["longest_stretch"]
    assert (stretch["start"], stretch["first_line"], stretch["repeats"]) == ("0", 2, 1)


def test_file_with_one_row(tmp_path: Path) -> None:
    result = report_on(tmp_path, "t,a,b\n5,1,\n")
    assert result["recording"]["duration_s"] == 0
    assert result["channels"]["a"]["flags"] == ["not_assessable"]
    assert result["channels"]["b"]["flags"] == ["empty"]
    assert result["channels"]["b"]["errors"]["share"] is None


def test_dates_are_quoted_as_written(tmp_path: Path) -> None:
    rows = "\n".join(f"2026-12-29 10:00:{second:02d}+01:00,3" for second in range(30))
    result = report_on(tmp_path, f"when,a\n{rows}\n")
    assert result["recording"]["start"] == "2026-12-29 10:00:00+01:00"
    assert result["channels"]["a"]["longest_stretch"]["end"] == "2026-12-29 10:00:29+01:00"


def test_names_are_kept_as_written(tmp_path: Path) -> None:
    result = report_on(tmp_path, 't,Température °C,"a, ""b"""\n0,1,2\n1,1,2\n')
    assert list(result["channels"]) == ["Température °C", 'a, "b"']
    assert "Température °C" in (tmp_path / "test.profile.json").read_text(encoding="utf-8")


def test_long_lists_of_words_are_cut(tmp_path: Path) -> None:
    words = ["often"] * 3 + [f"word{i:03d}" for i in range(97)]
    rows = "\n".join(f"{i},{word}" for i, word in enumerate(words))
    errors = report_on(tmp_path, f"t,comment\n{rows}\n")["channels"]["comment"]["errors"]
    assert (errors["count"], len(errors["markers"]), errors["other_markers"]) == (100, 20, 78)
    assert next(iter(errors["markers"])) == "often"


def test_a_value_that_is_not_valid_json_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_report({"value": np.nan}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
