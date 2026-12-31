"""Check the `sift` command: what it prints, what it saves, and how it refuses."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from synthetic import make_dataset, make_shared_dataset, write_csv

from sift.cli import NOT_CHECKED, main, rate_in_words, time_in_words
from sift.load import load_csv
from sift.profile import profile_recording
from sift.report import build_report
from sift.settings import Settings

SMALL = "t,a\n0,1\n1,-9999\n2,4\n3,ERR\n4,1\n"


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run every test in its own empty folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write(content: str, name: str = "test.csv") -> str:
    Path(name).write_text(content, encoding="utf-8", newline="\n")
    return name


def saved(name: str = "test.profile.json") -> dict:
    return json.loads(Path(name).read_text(encoding="utf-8"))


def refusal(capsys: pytest.CaptureFixture, *arguments: str) -> str:
    """Run a command that must fail, and return its message."""
    with pytest.raises(SystemExit) as stop:
        main(list(arguments))
    # Python prints a text given to sys.exit, and exits with code 1.
    message = stop.value.code if isinstance(stop.value.code, str) else capsys.readouterr().err
    assert stop.value.code not in (0, None)
    assert not list(Path().glob("*.json"))
    return message


# The synthetic recording


def test_summary_names_every_flagged_channel(capsys: pytest.CaptureFixture) -> None:
    write_csv(Path("synthetic.csv"))
    main(["synthetic.csv"])
    printed = capsys.readouterr().out
    assert "synthetic.csv: 15 channels, 12,000 rows" in printed
    assert "time_s (in s), from 0.000000 to 122.989086" in printed
    problems, rest = printed.split("1 channel that never changed:")
    constant, unchecked = rest.split("3 channels that could not be checked:")
    assert "6 channels with a possible problem:" in problems
    assert constant.split() == ["always", "101.33:", "PT-103"]
    for name, truth in make_dataset()[1].items():
        findings = set(truth.findings)
        assert (f"  {name} " in problems) == bool(findings - NOT_CHECKED - {"dead"}), name
        assert (f"  {name} " in unchecked) == bool(findings & NOT_CHECKED), name


def test_evidence_in_the_summary(capsys: pytest.CaptureFixture) -> None:
    write_csv(Path("synthetic.csv"))
    main(["synthetic.csv"])
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    for expected in (
        "always 101.33: PT-103",
        "FT-404 silent: no reading for 30 s, from 29.999989 to 59.989163",
        "PT-104A suspected stuck: held 199.88 for 1.99 s, from 50.000392 to 51.989643 (score 200)",
        "FT-401 strongly suspected stuck: held 11.89 for 9.99 s, from 60.009917 to 69.999489 "
        "(score 1,000), after an error (errors are 0.0083% of its filled cells)",
        "FT-402 stopped after an error: no reading for 43 s, from 80.000652 to 122.989086 "
        "(errors are 0.012% of its filled cells)",
        "XV-301 not assessable: fewer than 10 value changes",
        "ST-501 not numeric: contains CLOSED, OPEN",
    ):
        assert expected in lines


def test_saved_file_is_the_same_as_from_python(capsys: pytest.CaptureFixture) -> None:
    path = Path("synthetic.csv")
    write_csv(path)
    main([str(path)])
    recording = load_csv(path)
    report = build_report(path, recording, profile_recording(recording), Settings())
    assert saved("synthetic.profile.json") == json.loads(json.dumps(report))
    assert "saved in synthetic.profile.json" in capsys.readouterr().out


def test_all_shows_every_channel(capsys: pytest.CaptureFixture) -> None:
    write(SMALL)
    main(["test.csv"])
    printed = capsys.readouterr().out
    assert "All channels" not in printed
    assert "lasts 4 s, about one row every 1 s" in printed
    main(["test.csv", "--time-unit", "us"])
    assert "lasts 4e-06 s, about 1,000,000 rows per second" in capsys.readouterr().out
    main(["test.csv", "--all"])
    row = capsys.readouterr().out.split("All channels:")[1].splitlines()[2].split()
    assert row == ["a", "4", "0", "1", "1", "-9999", "4", "-2498.2", "1", "5000.5", "0.81128"]


# Shared freezes


def frozen_channels(count: int, *freezes: tuple[int, int], size: int = 4_000) -> dict[str, np.ndarray]:
    """Noisy channels that all hold their value from the first row to the last row of each freeze."""
    channels = {f"P{i:02d}": np.random.default_rng(i).normal(size=size) for i in range(count)}
    for values in channels.values():
        for first, last in freezes:
            values[first : last + 1] = values[first]
    return channels


def write_channels(channels: dict[str, np.ndarray]) -> None:
    """Write readings at 100 Hz. A channel can also hold text."""
    size = len(next(iter(channels.values())))
    lines = [",".join(["t", *channels])]
    lines += [",".join([f"{i / 100}", *(str(values[i]) for values in channels.values())]) for i in range(size)]
    write("\n".join(lines))


def test_summary_of_shared_freezes(capsys: pytest.CaptureFixture) -> None:
    write_csv(Path("shared.csv"), make=make_shared_dataset)
    main(["shared.csv"])
    printed = capsys.readouterr().out
    freezes, problems = printed.split("3 shared freezes:\n")[1].split("2 channels with another possible problem:")
    assert freezes.split("\n\n")[0].splitlines() == [
        "  #3: 10 s, from 103.000927 to 113.029738",
        "      measurements: 0 of 9 held their value, 9 kept changing",
        "      on/off: 2 of 3 held their value (XV-1, XV-2), 1 kept changing",
        "      possible causes: the machine stayed in the same state or a shared module, cable or power",
        "        supply failed",
        "  #1: 9.64 s, from 20.349622 to 29.989738",
        "      measurements: 9 of 9 held their value",
        "      on/off: 0 of 3 held their value, 3 kept changing",
        "      possible causes: the recording stopped updating, gaps were filled with the last value or the",
        "        machine was off",
        "  #2: 9.59 s, from 50.200966 to 59.789518",
        "      measurements: 3 of 9 held their value (PT-1, PT-2, PT-3), 6 kept changing",
        "      on/off: 0 of 3 held their value, 3 kept changing",
        "      possible causes: a shared module, cable or power supply failed, a part of the machine was off",
        "        or a coincidence",
    ]
    # What is already told by the shared freezes is not repeated.
    assert [line.split()[0] for line in problems.split("\n\n")[0].splitlines()[1:]] == ["PT-4", "PT-5"]
    assert problems.count("held") == 2


def test_only_the_longest_freezes_are_shown(capsys: pytest.CaptureFixture) -> None:
    write_channels(frozen_channels(2, *((500 * i, 500 * i + 150 + 10 * i) for i in range(7))))
    main(["test.csv"])
    printed = capsys.readouterr().out
    assert "7 shared freezes:" in printed
    assert [line[3] for line in printed.splitlines() if line.startswith("  #")] == ["7", "6", "5", "4", "3"]
    assert "  and 2 more, listed in the JSON file" in printed
    assert "0 channels with another possible problem\n" in printed


def test_names_in_a_large_freeze_are_cut(capsys: pytest.CaptureFixture) -> None:
    channels = frozen_channels(14, (1_000, 1_999))
    channels |= {"other": np.random.default_rng(99).normal(size=4_000)}
    channels |= {"slow": np.repeat(np.random.default_rng(98).normal(size=20), 200)}
    channels["slow"][1_000:2_000] = channels["slow"][1_000]
    write_channels(channels)
    main(["test.csv"])
    printed = " ".join(capsys.readouterr().out.split())
    assert "1 shared freeze: #1: 9.99 s, from 10.0 to 19.99" in printed
    assert "measurements: 14 of 15 held their value (P00, P01," in printed
    assert "P08, P09 and 4 more), 1 kept changing, 1 could not be judged possible causes" in printed


def test_channel_that_held_without_being_flagged_is_named(capsys: pytest.CaptureFixture) -> None:
    channels = frozen_channels(2, (1_000, 1_999))
    channels |= {"moves": np.random.default_rng(99).normal(size=4_000)}
    # It changes every 20 rows, and also holds for 400 rows later on.
    channels |= {"coarse": np.repeat(np.random.default_rng(98).normal(size=200), 20)}
    for first, last in ((1_000, 1_999), (3_000, 3_399)):
        channels["coarse"][first : last + 1] = channels["coarse"][first]
    write_channels(channels)
    main(["test.csv"])
    assert saved()["channels"]["coarse"]["flags"] == []
    assert "3 of 4 held their value (P00, P01, coarse), 1 kept changing" in capsys.readouterr().out


def test_switches_that_hold_as_usual_are_not_named(capsys: pytest.CaptureFixture) -> None:
    row = np.arange(4_000)
    channels = frozen_channels(2, (1_000, 1_999))
    channels |= {"often": row // 5 % 2, "rarely": row // 2_500, "moves": row // 5 % 2}
    channels["often"] = np.where((row >= 1_000) & (row <= 1_999), 0, channels["often"])
    write_channels(channels)
    main(["test.csv"])
    printed = capsys.readouterr().out
    assert "on/off: 2 of 3 held their value, unusually long for often, 1 kept changing" in printed


def test_a_shared_freeze_after_an_error_is_still_explained(capsys: pytest.CaptureFixture) -> None:
    channels = frozen_channels(3, (1_000, 1_999))
    channels["P01"] = channels["P01"].astype(object)
    channels["P01"][999] = "ERR"
    write_channels(channels)
    main(["test.csv"])
    problems = capsys.readouterr().out.split("1 channel with another possible problem:")[1]
    assert problems.splitlines()[1].startswith("  P01  strongly suspected stuck")
    assert "after an error" in problems


# Options


def test_marker_options() -> None:
    write(SMALL)
    main(["test.csv", "--error-value", "-9999", "--missing-value", "err"])
    channel = saved()["channels"]["a"]
    assert (channel["errors"]["markers"], channel["missing"]["markers"]) == ({"-9999": 1}, {"ERR": 1})
    # The usual markers still count.
    assert saved()["settings"]["missing_values"] == [*Settings.missing_values, "err"]


def test_time_options() -> None:
    write("a,clock\n1,0\n2,500\n3,1000\n")
    main(["test.csv", "--time-column", "clock", "--time-unit", "ms"])
    assert saved()["recording"]["time_column"] == "clock"
    assert saved()["recording"]["duration_s"] == 1


def test_rate_option_for_files_without_times(capsys: pytest.CaptureFixture) -> None:
    write("a,b\n" + "".join(f"{9 - i},{i % 2}\n" for i in range(9)))
    main(["test.csv", "--rate", "2.5"])
    recording = saved()["recording"]
    assert (recording["time_column"], recording["start"], recording["end"]) == (None, "0", "3.2")
    assert recording["duration_s"] == pytest.approx(3.2)
    assert saved()["settings"]["rate_hz"] == 2.5
    assert list(saved()["channels"]) == ["a", "b"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:3] == [
        "Time: calculated from the row number, at 2.5 rows per second",
        "      from 0 to 3.2 s, lasts 3.2 s. Gaps in the recording cannot be seen",
    ]


def test_calculated_times_give_the_same_flags_as_written_ones() -> None:
    values = np.random.default_rng(0).normal(size=3_000)
    values[500:900] = values[500]
    rows = [f"{value}\n" for value in values.tolist()]
    write("a\n" + "".join(rows), "without.csv")
    write("t,a\n" + "".join(f"{i // 100}.{i % 100:02d},{row}" for i, row in enumerate(rows)), "with.csv")
    main(["without.csv", "--rate", "100"])
    main(["with.csv"])
    calculated, written = (saved(f"{name}.profile.json")["channels"]["a"] for name in ("without", "with"))
    assert calculated["flags"] == ["suspected_stuck"]
    for channel in (calculated, written):  # 8.99 and 8.990 are the same time
        for item in [channel["longest_stretch"], *channel["stuck"]]:
            item["start"], item["end"] = float(item["start"]), float(item["end"])
    assert calculated == written


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--rate", "0"], "needs a number above 0"),
        (["--rate", "-5"], "needs a number above 0"),
        (["--rate", "nan"], "needs a number above 0"),
        (["--rate", "inf"], "needs a number above 0"),
        (["--rate", "fast"], "needs a number above 0"),
        (["--rate", "10", "--time-column", "t"], "cannot be used with --time-column or --time-unit"),
        (["--rate", "10", "--time-unit", "ms"], "cannot be used with --time-column or --time-unit"),
    ],
)
def test_wrong_rates_are_refused(capsys: pytest.CaptureFixture, arguments: list[str], message: str) -> None:
    write(SMALL)
    assert message in " ".join(refusal(capsys, "test.csv", *arguments).split())


def test_encoding_and_output_options(folder: Path) -> None:
    Path("old.csv").write_bytes("t,Débit\n0,1\n1,2\n".encode("cp1252"))
    (folder / "results").mkdir()
    main(["old.csv", "--encoding", "cp1252", "--output", "results/flow.json"])
    assert list(saved("results/flow.json")["channels"]) == ["Débit"]
    assert not Path("old.profile.json").exists()


def test_set_changes_a_limit() -> None:
    values = np.random.default_rng(0).normal(size=2_000)
    values[500:800] = values[500]
    write("t,a\n" + "".join(f"{i / 100},{value}\n" for i, value in enumerate(values.tolist())))
    main(["test.csv"])
    assert saved()["channels"]["a"]["flags"] == ["suspected_stuck"]
    main(["test.csv", "--set", "stuck_strong_score=299.5", "--set", "usual_percentiles=5, 95"])
    assert saved()["channels"]["a"]["flags"] == ["strongly_suspected_stuck"]
    assert saved()["settings"]["stuck_strong_score"] == 299.5
    assert saved()["settings"]["usual_percentiles"] == [5, 95]


@pytest.mark.parametrize("same", ["100", "100.0", "1e2"])
def test_setting_a_default_value_changes_nothing(same: str) -> None:
    write(SMALL)
    main(["test.csv"])
    before = Path("test.profile.json").read_bytes()
    main(["test.csv", "--set", f"stuck_score={same}"])
    assert Path("test.profile.json").read_bytes() == before


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("stuck_scor=50", "no limit named 'stuck_scor'. Choose from: usual_percentiles, entropy_bins"),
        ("time_unit=ms", "no limit named 'time_unit'"),
        ("stuck_score", "needs a number above 0"),
        ("stuck_score=high", "needs a number above 0"),
        ("stuck_score=0", "needs a number above 0"),
        ("stuck_score=nan", "needs a number above 0"),
        ("stuck_score=inf", "needs a number above 0"),
        ("stuck_score=1,5", "needs a number above 0"),
        ("together_max_difference=0.5", "needs a number above 0 and below 0.5"),
        ("together_max_difference=0", "needs a number above 0"),
        ("entropy_bins=2.5", "needs a whole number above 0"),
        ("usual_percentiles=1", "needs two numbers from 0 to 100"),
        ("usual_percentiles=99,1", "needs two numbers from 0 to 100"),
        ("usual_percentiles=1,101", "needs two numbers from 0 to 100"),
    ],
)
def test_wrong_limits_are_refused(capsys: pytest.CaptureFixture, text: str, message: str) -> None:
    write(SMALL)
    assert message in " ".join(refusal(capsys, "test.csv", "--set", text).split())


# Refusals


def test_files_that_cannot_be_read(capsys: pytest.CaptureFixture) -> None:
    assert refusal(capsys, "nowhere.csv") == "sift: nowhere.csv: No such file or directory"
    write("t,a\n0,1\n2,1\n1,1\n")
    assert "sift: test.csv: line 4: time goes backwards, from 2 to 1, in the column 't'" in refusal(capsys, "test.csv")
    write(SMALL)
    assert "no column named 'time'" in refusal(capsys, "test.csv", "--time-column", "time")


def test_recordings_are_never_replaced(capsys: pytest.CaptureFixture) -> None:
    write(SMALL)
    write(SMALL, "other.csv")
    assert "must end in .json" in refusal(capsys, "test.csv", "--output", "other.csv")
    assert "does not exist" in refusal(capsys, "test.csv", "--output", "nowhere/test.json")
    assert Path("other.csv").read_text() == SMALL
    write(SMALL, "data.json")
    with pytest.raises(SystemExit, match="is the recording itself"):
        main(["data.json", "--output", "./data.json"])
    assert Path("data.json").read_text() == SMALL


# Unusual recordings


def test_summary_without_problems(capsys: pytest.CaptureFixture) -> None:
    write("when,a\n" + "".join(f"2026-12-29T10:00:{i:02d},{i % 7}\n" for i in range(30)))
    main(["test.csv"])
    printed = capsys.readouterr().out
    assert "when (dates), from 2026-12-29T10:00:00 to 2026-12-29T10:00:29" in printed
    assert "0 shared freezes\n" in printed
    assert "0 channels with a possible problem\n" in printed
    assert "0 channels that never changed\n" in printed
    assert "0 channels that could not be checked\n" in printed


def test_summary_of_one_row(capsys: pytest.CaptureFixture) -> None:
    write("t,a,b\n5,1,\n")
    main(["test.csv", "--all"])
    printed = capsys.readouterr().out
    assert "unknown sample rate" in printed
    assert "empty: only missing cells" in printed


def test_long_lists_are_cut_and_the_longest_come_first(capsys: pytest.CaptureFixture) -> None:
    values = np.random.default_rng(0).normal(size=6_000)
    for i in range(5):
        values[1_000 * i : 1_000 * i + 200 + 50 * i] = i
    write("t,a\n" + "".join(f"{i / 100},{value}\n" for i, value in enumerate(values.tolist())))
    main(["test.csv"])
    printed = capsys.readouterr().out
    assert [line.split("held ")[1][0] for line in printed.splitlines() if "held" in line] == ["4", "3", "2"]
    assert "and 2 more, listed in the JSON file" in printed


def test_channels_that_never_changed_are_grouped_by_value(capsys: pytest.CaptureFixture) -> None:
    names = [f"SW-{i:02d}" for i in range(40)]
    row = ",".join(["0"] * 39 + ["7.5"])
    write(f"t,{','.join(names)}\n" + "".join(f"{i},{row}\n" for i in range(5)))
    main(["test.csv"])
    lines = capsys.readouterr().out.split("40 channels that never changed:\n")[1].split("\n\n")[0].splitlines()
    assert lines[0] == "  always 7.5: SW-39"  # the rarest value first
    assert lines[1].startswith("  always 0: SW-00, SW-01")
    assert max(map(len, lines)) <= 100
    assert " ".join(lines[1:]).replace(",", "").split()[2:] == names[:39]


def test_constant_channel_with_a_silence_is_a_problem(capsys: pytest.CaptureFixture) -> None:
    write("t,a\n" + "".join(f"{i},{'' if 100 <= i < 300 else 5}\n" for i in range(400)))
    main(["test.csv"])
    problems, rest = capsys.readouterr().out.split("0 channels that never changed")
    assert "dead: always 5" in problems
    assert "silent: no reading for 3 min 21 s, from 100 to 299" in problems


@pytest.mark.parametrize(
    ("seconds", "words"),
    [
        (0, "0 s"),
        (0.01234, "0.0123 s"),
        (9.989, "9.99 s"),
        (59.94, "59.9 s"),
        (59.999, "1 min"),
        (60, "1 min"),
        (123, "2 min 3 s"),
        (3_599.4, "59 min 59 s"),
        (3_599.7, "1 h"),
        (3_600, "1 h"),
        (73_665, "20 h 28 min"),
        (86_399, "1 day"),
        (90_000, "1 day 1 h"),
        (172_918, "2 days"),
        (223_344, "2 days 14 h"),
        (13_039_200, "150 days 22 h"),
        (200_000_000, "2,314 days 20 h"),
    ],
)
def test_time_in_words(seconds: float, words: str) -> None:
    assert time_in_words(seconds) == words


@pytest.mark.parametrize(
    ("rate_hz", "words"),
    [
        (None, "unknown sample rate"),
        (99_940.2, "about 99,940 rows per second"),
        (99.94, "about 99.9 rows per second"),
        (0.1, "about one row every 10 s"),
        (1 / 360, "about one row every 6 min"),
        (1 / 3_600, "about one row every 1 h"),
    ],
)
def test_rate_in_words(rate_hz: float | None, words: str) -> None:
    assert rate_in_words(rate_hz) == words


def test_real_command_with_characters_the_terminal_cannot_show() -> None:
    write("t,Résistance Ω\n0,1\n1,1\n")
    command = Path(sys.executable).with_name("sift")
    result = subprocess.run(
        [command, "test.csv"], capture_output=True, env=os.environ | {"PYTHONIOENCODING": "cp1252"}
    )
    assert (result.returncode, result.stderr) == (0, b"")
    assert "always 1: Résistance ?" in result.stdout.decode("cp1252")
    assert list(saved()["channels"]) == ["Résistance Ω"]


def test_real_command_fails_without_a_page_of_errors() -> None:
    command = Path(sys.executable).with_name("sift")
    result = subprocess.run([command, "nowhere.csv"], capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == "sift: nowhere.csv: No such file or directory\n"
