"""Turn a profile into a JSON file that anyone can check against the original recording.

The same data and settings always give the same file, so it holds no creation date.
"""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import polars as pl

from sift.faults import Silence, Stretch
from sift.load import Recording, line_number
from sift.profile import ChannelProfile, Profile
from sift.settings import Settings
from sift.stats import NS_PER_S


def build_report(path: Path, recording: Recording, profile: Profile, settings: Settings) -> dict:
    """Gather everything. `path` is the file that the recording was loaded from."""
    times, time_text = recording.time_ns, recording.time_text
    return {
        "sift_version": version("sift"),
        "input": {"name": path.name, "sha256": fingerprint(path)},
        "settings": asdict(settings),
        "recording": {
            "rows": times.size,
            "time_column": time_text.name,
            "start": time_text[0],
            "end": time_text[-1],
            "duration_s": float((times[-1] - times[0]) / NS_PER_S),
            "timing": asdict(profile.timing),
        },
        "channels": {
            channel.name: describe_channel(channel, time_text, settings.max_markers)
            for channel in profile.channels
        },
    }


def describe_channel(channel: ChannelProfile, time_text: pl.Series, max_markers: int) -> dict:
    faults = channel.faults
    error_count = sum(channel.errors.values())
    # Missing cells are left out: a slow sensor in a fast file is mostly blank.
    filled = channel.readings + error_count
    return {
        "flags": faults.flags,
        "readings": channel.readings,
        "missing": describe_markers(channel.missing, max_markers),
        "errors": {
            "share": error_count / filled if filled else None,
            **describe_markers(channel.errors, max_markers),
        },
        "timing": asdict(channel.timing),
        "values": asdict(channel.values),
        "entropy": asdict(channel.entropy),
        "texture": asdict(channel.texture),
        "longest_stretch": locate(faults.longest, time_text) if faults.longest else None,
        "stuck": [locate(stretch, time_text) for stretch in faults.stuck],
        "silences": [locate(silence, time_text) for silence in faults.silences],
    }


def describe_markers(counts: dict[str, int], max_markers: int) -> dict:
    """Count all the markers, but list only the most frequent ones."""
    listed = dict(list(counts.items())[:max_markers])
    return {"count": sum(counts.values()), "markers": listed, "other_markers": len(counts) - len(listed)}


def locate(evidence: Stretch | Silence, time_text: pl.Series) -> dict:
    """Replace row numbers by what a person can look up: times as written, and lines in the file."""
    fields = asdict(evidence)
    first, last = fields.pop("first_row"), fields.pop("last_row")
    return {
        "start": time_text[first],
        "end": time_text[last],
        "first_line": line_number(first),
        "last_line": line_number(last),
        **fields,
    }


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_report(report: dict, path: Path) -> None:
    # NaN is not valid JSON, so stop rather than write a file that other programs cannot read.
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
