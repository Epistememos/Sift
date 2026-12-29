# Sift

Sift helps engineers find out what is really in a hardware test recording. Test files often hold thousands of channels with cryptic names (`PT-104B`), dead or frozen sensors, and gaps. Picking the wrong channel gives an analysis that is mathematically correct and physically wrong.

Sift uses statistics only, with no AI or machine learning models. The same data and settings always give the same result, and every flag comes with the evidence behind it.

## Status

**Early development: nothing is profiled yet.** Sift can load a CSV file from Python code, with exact times, and sort its cells into readings, missing cells and errors.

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

The tests use a synthetic recording: 2 minutes at 100 Hz with 14 channels, some healthy and some with planted faults, plus an answer key saying what Sift should report for each one. For now, the tests check the recording itself and the loading of files, including broken ones.

To write the recording to `synthetic.csv` and look at it:

```
uv run python tests/synthetic.py
```

The same seed always gives the same file. Use `--seed` to get a different one.

## Known limits

- Files must have commas between columns, a decimal point, and channel names on the first line. Lines of information or units around the names have to be removed by hand.
- Loading needs memory of about 4 times the file size.
- Whole numbers above about 9 million billion lose their last digits.
- A last line cut off in the middle of a number cannot be detected.
- Python 3.13 only. ruptures, a library planned for a later step, does not support 3.14 yet.
