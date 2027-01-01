"""Check the reader of NASA's answer key. The real files are not in this repository."""

from pathlib import Path

import pytest
from nasa import Event, read_events

FILES = sorted((Path(__file__).parents[1] / "data/nasa_adapt/original").glob("Exp_*.txt"))
DAY = "2008-03-21 14:54"
SAMPLE = f"""ExperimentControl\t1\tStartTime = Mar 21, 2008 14:54:30.679
SensorData\tTime\tE135
AntagonistData\t{DAY}:31.500 GMT-07:00\t25.3
FaultInject\t{DAY}:50.000 GMT-07:00\tEY160\tRelay
UserCommand\t{DAY}:45.750 GMT-07:00\tEY141_CL\t1\t\t
AntagonistCommand\t{DAY}:45.750 GMT-07:00\tEY141_CL\t1
AntagonistData\t{DAY}:46.000 GMT-07:00\t25.3
"""


def test_events_are_timed_from_the_first_reading(tmp_path: Path) -> None:
    path = tmp_path / "run.txt"
    path.write_text(SAMPLE, "utf-8")
    assert read_events(path) == [Event(14.25, "command", "EY141_CL", "1"), Event(18.5, "fault", "EY160", "Relay")]


@pytest.mark.skipif(not FILES, reason="needs NASA's files")
def test_all_real_runs_are_read() -> None:
    runs = [read_events(path) for path in FILES]
    kinds = [event.kind for run in runs for event in run]
    assert (len(runs), kinds.count("command"), kinds.count("fault")) == (16, 95, 28)
    assert all(event.seconds > 0 for run in runs for event in run)
