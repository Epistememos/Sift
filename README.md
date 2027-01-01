# Sift

Sift helps engineers find out what is really in a hardware test recording. Test files often hold thousands of channels with cryptic names (`PT-104B`), dead or frozen sensors, and gaps. Picking the wrong channel gives an analysis that is mathematically correct and physically wrong.

Sift uses statistics only, with no AI or machine learning models. The same data and settings always give the same result, and every flag comes with the evidence behind it.

## Status

**First version: it profiles a CSV file, flags dead, stuck and silent channels, and groups the ones that froze together.** It has been tested on simulated recordings and on [real public ones](#real-recordings) ([results](progress.md)).

Sift:

- loads a CSV file with one time column and one column per channel, keeping the exact times. For a file without times, it can calculate them from the sample rate
- measures each channel: readings, missing cells, errors, sample rate, minimum, maximum, mean, median, standard deviation and entropy
- describes how each signal behaves, whatever its unit: distinct values, share of unchanged readings and roughness
- flags channels that are dead (constant), suspected stuck (frozen for part of the test), silent (no readings for a long time) or stopped after an error
- groups channels that froze together, and says what the other channels did meanwhile
- prints a summary and saves everything in a JSON file

[progress.md](progress.md) records what is done and the reasoning behind each design decision.

## Install

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 if you don't have it.

```
git clone https://github.com/Epistememos/Sift.git
cd Sift
uv sync
```

## Run

```
uv run sift recording.csv
```

This prints the flagged channels with the evidence, and saves the full profile in `recording.profile.json`, in the current folder:

```
0 shared freezes

6 channels with a possible problem:
  PT-104A  suspected stuck: held 199.88 for 1.99 s, from 50.000392 to 51.989643 (score 200)
  FT-404   silent: no reading for 30 s, from 29.999989 to 59.989163
  ...

1 channel that never changed:
  always 101.33: PT-103
```

The score is how long the value was held, compared with how long that channel usually holds a value. Times are quoted as written in the file, and the JSON file also gives the line numbers. Channels that never changed are listed apart, because most of them are switches that nobody moved. Look for sensors among them: those are dead.

When several channels freeze together, Sift reports it once, as a shared freeze:

```
3 shared freezes:
  #1: 9.64 s, from 20.349622 to 29.989738
      measurements: 9 of 9 held their value
      on/off: 0 of 3 held their value, 3 kept changing
      possible causes: the recording stopped updating, gaps were filled with the last value or the
        machine was off
  ...
```

- "Together" means that the starts and the ends each differ by at most 10% of the shorter freeze (`together_max_difference`).
- On/off channels, which have only two values, are counted apart. Switches often stay the same for long.
- The possible causes are a fixed list. Sift never picks one: check them against the drawings, the wiring and the test log.
- In the JSON file, every channel keeps its own flags and evidence, with the number of its shared freeze.

| Option | Use |
|---|---|
| `--all` | also show the statistics of every channel |
| `--output results.json` | choose where to save the profile |
| `--time-column NAME` | when the times are not in the first column |
| `--time-unit ms` | when the times are not in seconds (`s`, `ms`, `us` or `ns`) |
| `--rate 1000` | when the file has no times: how many rows per second it has |
| `--encoding cp1252` | when the file is not UTF-8, such as files from older Windows tools |
| `--missing-value TEXT` | count this text or number as a missing cell |
| `--error-value=-9999` | count this text or number as an error |
| `--set stuck_score=50` | change a limit; `uv run sift --help` lists them all |

To flag only longer freezes, raise `stuck_min_seconds`. Raising `stuck_score` alone is not enough, because a freeze that stands out from the rest of its channel needs a lower score (`stuck_alone_score`).

`--missing-value`, `--error-value` and `--set` can be used several times. Times can also be ISO dates, such as `2026-12-29T14:03:00`.

To try it on a synthetic recording with known faults:

```
uv run python tests/synthetic.py
uv run sift synthetic.csv
```

Add `--shared` to the first command to get a recording where channels freeze together.

## Test

```
uv run pytest
```

The tests use synthetic recordings of 2 minutes at 100 Hz, each with an answer key saying what Sift should report. One has 15 channels, some healthy and some with planted faults. In the second, channels freeze together. The third has known phases, for a feature that does not exist yet. They also check broken files, the exact limits of each rule, and the `sift` command itself.

The same seed always gives the same recording. Use `uv run python tests/synthetic.py --seed 1` to get a different one.

## Real recordings

Sift was also tested on these public recordings. They are not in this repository.

| Recording | Source | License |
|---|---|---|
| Firings of a small rocket engine | [Netzel et al., Mendeley Data](https://data.mendeley.com/datasets/c2w7759sd3/2) | CC BY-NC 4.0: no commercial use |
| Compressor of a metro train | [MetroPT-3, UCI](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) | CC BY 4.0 |
| Spacecraft power test bench | [NASA ADAPT](https://catalog.data.gov/dataset/adapt-dataset) | See the source |
| Water level at Kotzebue, Alaska | [Alaska Ocean Observing System](https://erddap.aoos.org/erddap/) | See the source |
| Water level at tide stations | [NOAA CO-OPS](https://api.tidesandcurrents.noaa.gov/) | See the source |

## Known limits

- Files must have commas between columns, a decimal point, and channel names on the first line. Lines of information or units around the names have to be removed by hand.
- If the header has more names than there are values, Sift stops, because it cannot tell which name is wrong. The header has to be corrected by hand.
- With `--rate`, gaps in the recording cannot be seen, and all durations depend on the rate given.
- Sift cannot tell if the times use another unit than the one given. Check the duration and sample rate at the top of the summary.
- Memory: 6 to 8 times the file size in our tests, on files of 150 to 200 MB.
- Whole numbers above about 9 million billion lose their last digits.
- A last line cut off in the middle of a number cannot be detected.
- "Stuck" describes the signal, not the cause. The value stopped changing: this can come from the sensor, its wiring, its power, or something that really was constant. To find out, compare it with related channels and with other tests.
- Freezes that both last until the end of the recording end together by definition, so only their starts link them. Unrelated freezes at the same time cannot be told from a shared one.
- A healthy sensor that stays quiet for a long time before the test can be flagged too.
- Sift does not look for short dropouts, sudden jumps, slow drifts or wrong units yet.
- A freeze shorter than 1 second or 20 readings is never flagged, and one in a slow, coarse sensor can be missed.
- Entropy and roughness ignore a few spikes, but not when more than 1% of readings are spikes on the same side.
- Python 3.13 only. ruptures, a library planned for a later step, does not support 3.14 yet.
