# Progress

Most recent first.

## Log

### 2026-12-29: channel profiles and JSON file (step 6 of 7)

- **Changed:** `profile.py` runs every calculation on every channel. `report.py` writes the JSON file, with times as written in the input and line numbers.
- **Why:** each piece handled a single channel. This makes a complete profile that can be checked against the original file.
- **Fixed:** the loader refused a file with a single row ending in a blank cell.
- **Tests:** 171 pass (27 new, 12 of them for that fix), and they fail on 19 deliberately broken versions.
- **Speed:** a 197 MB file with 24 channels takes 2.3 s. 3,000 channels of 5,000 rows take 9 s, because each channel has a fixed cost of about 3 ms.
- **Next:** step 7, the `sift` command and its summary.

### 2026-12-29: dead, stuck and stopped channels (step 5 of 7)

- **Changed:** `faults.py` flags channels and gives the evidence: rows, duration, held value, repeats and score. `settings.py` holds the limits.
- **Why:** this is the main purpose of the first version.
- **Tests:** 144 pass (43 new), and they fail on 19 deliberately broken versions. Every channel matches the answer key on 5 seeds.
- **Added while building:** a column of blanks only is called "empty" instead of "not numeric".
- **Next:** step 6, channel profiles and the JSON file.

### 2026-12-29: statistics (step 4 of 7)

- **Changed:** `stats.py` has four functions: `timing`, `basic_stats`, `entropy` and `texture`. `settings.py` holds the bins and percentiles.
- **Why:** these are the numbers in each channel's profile, and step 5 builds on them.
- **Tests:** 101 pass (36 new), and they fail on 14 deliberately broken versions.
- **Found:** NumPy alone gave 234 of 504 constant channels a wrong mean or a non-zero standard deviation. Subtracting the median first fixes it.
- **Next:** step 5, dead and stuck channels.

### 2026-12-29: loading CSV files (step 3 of 7)

- **Changed:** `load.py` reads exact times and sorts cells into readings, missing and errors. `settings.py` holds the options.
- **Why:** everything after this trusts the loaded data, and Polars alone can lose lines, rename channels or misread dates without an error.
- **Tests:** 65 pass (50 new), and they fail on 8 deliberately broken loaders.
- **Speed:** a 237 MB file loads in under a second. Memory peaks at 4.3 times the file size, of which Polars alone takes 3.
- **Next:** step 4, statistics.

### 2026-12-29: project setup and synthetic dataset (steps 1 and 2 of 7)

- **Changed:** Python 3.13 project locked with uv, and a seeded generator with 14 channels and an answer key.
- **Why:** the right answers are fixed before any detection code exists.
- **Tests:** 15 pass, and they fail on 5 deliberately broken generators.
- **Next:** step 3, loading the CSV file.

## Design decisions

Figures come from one-off tests on synthetic signals, not included in this repository.

### Choices for the JSON file (2026-12-29)

- **Four channels at once.** 8 was faster on long channels (1.3 s against 1.4 to 2.2 s) but slower on short ones, and used 0.4 to 0.6 GB more memory on a 154 MB file.
- Numbers are saved in full. Turning off the processor's faster instructions changed none of 735 numbers. Other processors and systems are untested.
- At most 20 different missing or error texts are listed per channel, and the others are counted. A comment column could otherwise fill the file.
- The share of errors leaves blank cells out, because a slow sensor in a fast file is mostly blank.

### A stuck limit that adapts to the channel (2026-12-29)

- Changes the rule of 2026-12-28. A stretch is also suspected from a score of 20, if it is at least 4 times longer than the channel's next longest stretch.
- **Why:** the score counts readings, so a sensor at 1 Hz had to freeze for 100 s to be flagged. Now it takes 20 s.
- **Rejected:** adjusting the limit by sample rate. It wrongly flagged 52% of healthy 1 Hz sensors that are quiet and then active, against 18% before.
- **Why 4 times:** none of 12,000 healthy coarse sensors were flagged. 3 times flagged 3 of them, but found more freezes (93% instead of 72%).
- The longest stretch and its score are reported for every channel, so near misses stay visible.
- **Limits:** 18 to 28% of healthy sensors that are quiet and then active are flagged. Two similar freezes in a slow channel hide each other. All figures come from simulated signals.

### Which statistics (2026-12-29)

- Added to the first list: median, distinct values, unchanged share and roughness (size of the changes between readings, compared with the overall spread).
- **Why:** on 9 kinds of simulated sensor with random units, min, max, mean and standard deviation recognized 43%. Entropy and the three behavior measures recognized 99.6%, and removing any one made it worse. Real recordings still have to confirm this.
- **Median:** 0.2% spikes moved a mean of 200 by 9.6, and the median by 0.001.
- **Two sample rates:** the typical one is right with gaps, the average one is right when the file rounds its times.
- **Rejected:** skewness and kurtosis (10 spikes in 10,000 readings change them completely), the full catch22 list (chosen on short, aligned signals), and fixed time windows (test phases will be better ones).
- **Sources:** catch22 (arXiv 1901.10200) and Hong et al. on sensor types in buildings (arXiv 1509.00498).

### Checks around Polars (2026-12-29)

- Polars only reads the file. NumPy does all the calculations, because the two treat blanks and standard deviation differently.
- **Stops with the line number:** lost lines (stray quote marks), lines that are too long, repeated names. A file that is not UTF-8 stops too, unless `--encoding` is given.
- **Accepted:** spaces around cells, blank lines at the end, a comma at the end of every line. A column with readings but no name becomes `unnamed_1`, `unnamed_2` and so on.
- Only ISO dates are accepted. Polars reads `01/02/2026` as 1 February without asking.

### Smaller choices (2026-12-29)

- Commas and decimal points only. A semicolon file or duplicate column names stop with an error.
- Standard deviation uses n - 1. Jitter is the median distance from the typical time step.
- Blank or error cells do not split a frozen stretch.
- Results go to `<input name>.profile.json`, or to `--output`.
- The whole file has to fit in memory.

### Missing values and errors (2026-12-29)

- Blank, `NaN`, `NA`, `N/A`, `#N/A` and `null` are missing. Other text and infinite values are errors. Each marker is counted by its exact text, and `--missing-value` and `--error-value` change the groups.
- Cells are read as text first. Reading them as numbers turns `ERR` into a blank or fails.
- A channel is flagged if it freezes or stops within 2 time steps of an error. "Stopped" means no valid reading for at least 1 second and 100 time steps.
- The flag says "after an error", not "caused by". With 5% random errors, 71 of 300 freezes were linked by coincidence.
- Columns without numbers are listed but not profiled. The largest gap includes the start and end of the file.
- **Rejected:** stopping at the first bad cell, and converting text such as `OPEN` to numbers.

### Timestamp column and precision (2026-12-28)

- The first column, in seconds or ISO 8601 dates, unless `--time-column` or `--time-unit` says otherwise. Nothing is guessed.
- Times are stored as whole nanoseconds. Ordinary decimals read a 1,000,000 Hz clock as 1,048,576 Hz.
- **Limit:** a millisecond file read without `--time-unit ms` is misread. The summary shows the unit and sample rate so it can be spotted.

### Output (2026-12-28)

- A terminal summary of flagged channels (`--all` for every channel) and one JSON file with everything.
- The same data and settings give an identical file. A value that cannot be calculated is `null`.
- **Rejected:** a Markdown report and JSON Lines, as extra formats with no need yet.

### Dead and stuck channels (2026-12-28)

- **Dead:** every reading is the same.
- **Stuck:** one value held for at least 1 second and 100 times longer than is typical for that channel. The typical run is the sample-weighted median, without the longest run. Suspected from 100, strongly suspected from 1,000.
- **Not assessable:** fewer than 10 value changes, such as a valve. This cutoff is untested.
- **Why:** channels are unlabeled, so each one sets its own reference. Freezes scored 100 or more, healthy channels 50 or less.
- Never called "definite": a healthy sensor idle at 0 for 60 s scored 6,000, more than a real 10 s freeze.
- **Rejected:** a fixed time limit and a sliding window. Both wrongly flagged valves and setpoints.
- **Limits:** misses a frozen sensor that still carries noise, and a channel frozen several times for most of the test.

### Entropy (2026-12-28)

- 64 equal bins from the 1st to the 99th percentile, with outliers counted in the edge bins. If that range is zero, min to max.
- **Why:** min to max collapses with a few spikes (4.97 to 0.02 bits). Bins sized from the data (Freedman-Diaconis) make longer recordings score higher. A 0.1 to 99.9 range failed at 0.2% spikes.
- Never used to flag a channel: a 10 s burn in a one-hour recording scored about the same as an idle channel.
- **Limits:** fails above 1% spikes on one side, and reads slightly low below 1,000 samples.

### Irregular timestamps (2026-12-28)

- Raw timestamps are kept and the irregularity is measured. Resampling would invent values and hide gaps.
- Sample rate is 1 / median time step, over each channel's own readings.
- A backwards, missing or unreadable time stops with an error naming the row. Duplicates are counted.

### Python and dependencies (2026-12-28)

- Python 3.13, because ruptures (planned for splitting tests into phases) does not support 3.14.
- Polars for loading, NumPy for calculations, pytest for development only. SciPy will come with spectra.
- Numeric functions take arrays and return results, so a slow one can be moved to Numba or Rust.
