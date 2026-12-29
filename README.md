# Sift

Sift helps engineers find out what is really in a hardware test recording. Test files often hold thousands of channels with cryptic names (`PT-104B`), dead or frozen sensors, and gaps. Picking the wrong channel gives an analysis that is mathematically correct and physically wrong.

Sift uses statistics only, with no AI or machine learning models. The same data and settings always give the same result, and every flag comes with the evidence behind it.

## Status

**Early development: nothing is profiled yet.** The project is set up, with a synthetic test recording that contains known faults.

The first version is being built. It will:

- load a CSV file with one time column and one column per channel
- measure each channel: sample count, missing values, errors, sample rate, minimum, maximum, mean, standard deviation and entropy
- flag dead channels (constant) and suspected stuck channels (frozen for part of the test)
- print a summary and write a JSON file

[progress.md](progress.md) records what is done and the reasoning behind each design decision.

## Install

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 if you don't have it.

```
git clone https://github.com/Epistememos/Sift.git
cd Sift
uv sync
```

## Run

There is no command to run yet.

## Test

```
uv run pytest
```

The tests use a synthetic recording: 2 minutes at 100 Hz with 14 channels, some healthy and some with planted faults, plus an answer key saying what Sift should report for each one. For now, the tests only check that the recording itself is correct.

To write the recording to `synthetic.csv` and look at it:

```
uv run python tests/synthetic.py
```

The same seed always gives the same file. Use `--seed` to get a different one.

## Known limits

- Python 3.13 only. ruptures, a library planned for a later step, does not support 3.14 yet.
