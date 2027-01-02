# Progress

Most recent first.

## Log

### 2027-01-01: split on named columns (Segment, new step 2 of 6)

- **Changed:** `columns.py` reads the named columns (on/off, text, or a measurement with clear levels) and finds their changes. `phases.py` joins these with the freezes and pauses, and each phase keeps the changes that started it. The `sift` command does not use it yet.
- **A change inside a full freeze** starts nothing. One less than 0.1 s or 3 rows after a freeze or a pause belongs to it.
- **A named column that freezes with a few others** starts its phase when it moves again. Hiding it would lose the phase, so `hide_frozen` is gone.
- **Bug found on the compressor:** a measurement that changed during a pause made Sift crash. Fixed, with a test.
- **Tests:** 492 pass. All 42 deliberately broken versions of `columns.py` and `phases.py` are caught.
- **Synthetic recording:** the text column gives the answer key exactly, on 3 seeds.
- **Real recordings:** the NASA relay columns find 95 of 95 commands within 1 second, and 98 of 99 starts are near a logged event. Each rocket firing has one start and one end, with the thrust or the pressure. The compressor takes 0.7 s on one column.
- **Step numbers:** the first version merged close numbers without a warning. On the 80 pump tests, `State` changes 4,804 times and gave 2,529 phases. With the new rule (see the decisions) it gives 4,644, and the other 160 changes are too close to another one.
- **Limit:** a middle level held for less than about a quarter of the time at the levels around it counts as part of the move, without a warning. A move longer than that can start two phases instead of one.
- **Limit:** text in a column that also has numbers counts as an error, not as a state.
- **Next:** step 3, splitting from a log.

### 2027-01-01: automatic splitting removed (Segment, new step 1 of 6)

- **Changed:** `phases.py` only splits at shared freezes and pauses. The agreement between channels and the search for repeated signals are gone, with their 4 limits. `levels.py`, `edges.py` and the part of `breaks.py` that hides frozen channels stay for step 2, but nothing uses them yet.
- **Why:** it failed on recordings it had never seen (see the decisions).
- **Tests:** 438 pass. There were 502: most tests of the removed rules are gone. All 30 deliberately broken versions of `phases.py` and `breaks.py` are caught.
- **Real recordings:** the compressor still has its 9 freezes cut out and its 205 pauses, 3 of them exactly where a freeze ends. The 4 rocket firings and the 16 NASA runs stay in one piece.
- **Next:** step 2, splitting on the columns named by the user.

### 2027-01-01: trial of a ranking, and of columns named by the user

- **Changed:** this file only. Both trials are one-off scripts, and Sift is the same.
- **Ranking: stopped.** Keeping only the strongest changes, as many as the experts marked, had to give at least 60% real ones on both sources. Bosch gives 64% (luck 16%), the CNC mill 24% (luck 13%).
- **Named columns on NASA:** the 33 columns with the position of a relay or breaker find all 95 commands within 1 second, and 103 of their 104 changes are near a logged event. The best automatic result was 71 of 95.
- **Named columns on the CNC mill:** the program line number finds all 71 changes, but it changes 2,889 times. Such a column needs a person to say which lines belong together.
- **Limit of this trial:** a relay position follows its command almost by definition. It shows that such columns are enough, not that every recording has them.
- **Next:** decide how phases are split, then step 6.

### 2027-01-01: test on recordings Sift has never seen: failed

- **Changed:** this file only. Sift ran once on 1,191 new recordings with its limits unchanged, and without an error. The pass marks were written before (see the decisions).
- **Bosch pumps (80 tests): fail.** 42% of 4,804 labelled changes found (luck 12%), where under 50% is a fail. 69% of 3,225 starts are near a labelled change (luck 16%), just under the 70% needed.
- **CNC mill (9 runs): fail.** 85% of 71 changes found, but random starts find 65%, because Sift cuts far too often: only 17% of 724 starts are near a change (luck 11%).
- **UCI rig (1,102 cycles): fail.** 28% of neighbouring cycles have the same number of phases, where 90% was needed. Still, 95% of the starts have a match within 0.5 s in the next cycle.
- **Cause 1, one event cut several times:** while pressures settle after a change, they cross more levels. On the UCI rig, 39% of starts come less than 0.5 s after another one.
- **Cause 2, two columns for one thing:** the commanded and the actual position of a CNC axis count as two sensors that agree. That pair alone gives 178 of the 600 wrong starts.
- **Cause 3, small or lone changes:** of the 2,772 changes missed on the pumps, 843 cross a level in a single sensor, 1,247 move a sensor without crossing a level, and 549 show in no sensor. The last two come from a rough check.
- **Next:** fix the causes one at a time, before step 6. The sealed recordings stay closed.

### 2027-01-01: exact edges (Segment, step 5 of 7)

- **Changed:** `edges.py` finds where a channel really begins to change, and each phase now starts there. Each change that starts a phase keeps both rows: where it began, and where it reached its new level. `tests/synthetic.py --phases` has two more phases, which only slow ramps start. The `sift` command does not use it yet.
- **Why:** a slow channel reaches its new level long after it starts to move, so phases started too late.
- **Fixed in step 3:** two steady channels that differ clearly, but only for a few rows, counted as the same signal.
- **Tests:** 502 pass (48 new), and the phase tests fail on 90 deliberately broken versions. On 6 seeds, every phase starts at most 8 rows after the answer key, which is the lag of the channels.
- **On real data:** the 4 rocket ignitions move back by 28 to 407 rows (1 row is 1 ms), to where the force begins to rise. On NASA, 71 of 95 commands have a start within 1 second instead of 64, and still 80 within 1.5 seconds. Starts near no command or fault go from 29 to 27, of 111.
- **Speed:** the split of the compressor takes 8 s instead of 1 s, for its 21,500 phases.
- **Next:** step 6, names, JSON file, summary and README.

### 2027-01-01: freezes and pauses (Segment, step 4 of 7)

- **Changed:** `breaks.py` finds the pauses, and the rows where every measurement is frozen. `phases.py` cuts there, and each phase says why it starts: a change, a freeze, the end of a freeze, or a pause. The `sift` command does not use it yet.
- **Why:** a freeze looked like many small phases, and a phase could run across a pause of hours.
- **Tests:** 454 pass (30 new), and the phase tests fail on 72 deliberately broken versions. On 6 seeds, the phases are exactly those of the answer key.
- **On real data:** the 9 compressor freezes are cut out whole, where one of them alone gave 53 phases before. All 205 pauses are respected. The June air leak stays in. The rocket firings do not change.
- **NASA:** still 80 of 95 commands, but 111 starts instead of 107, and 29 near no command or fault instead of 26. In run 441, 5 sensors are frozen, so 2 of the 20 others are enough instead of 3. Three of the 4 new starts are tiny changes, of 1 to 5 steps of the last digit.
- **Next:** step 5, exact edges. Such tiny changes need a rule before step 7.

### 2027-01-01: phases (Segment, step 3 of 7)

- **Changed:** `phases.py` groups the level changes that are close in time, and starts a phase where enough channels agree. A signal recorded in two units counts once. Changes that start nothing are listed. The `sift` command does not use it yet.
- **Why:** this is the split itself. The next steps protect it from freezes and pauses, and make its edges exact.
- **Tests:** 424 pass (46 new), and the new ones fail on 40 deliberately broken versions. On 6 seeds, every phase of the answer key is found, and the only extra ones are inside the full freeze (step 4).
- **On real data:** each of the 4 rocket firings has one start and one end. On NASA, 80 of 95 commands are found. 26 of 107 starts are near no command or fault, but 14 of them are an inverter that switches on a few seconds after its relay. 3 are last-digit changes, and 9 are mostly slow temperatures and currents.
- **Speed:** under 1 s for the 21,798 phases of the compressor. Looking for repeated signals takes 9 s with 500 channels that all have a say, and grows with the square of their number.
- **Next:** step 4, freezes and pauses.

### 2027-01-01: levels of each channel (Segment, step 2 of 7)

- **Changed:** `levels.py` finds the separate values a channel stays at, and the level of every row. When there are none, it says why. The `sift` command does not use it yet.
- **Why:** phases will start where the levels of several channels change together.
- **Tests:** 378 pass (47 new), and the new ones fail on 29 deliberately broken versions. Every channel matches the answer key.
- **On real data, with a rough version of step 3:** each of the 4 rocket firings has one start and one end, 81 of NASA's 95 commands are found, and 26 of 107 phase starts are near no command or fault. The compressor's motor has its 3 levels.
- **Speed:** about 0.2 s per channel for 1.5 million rows.
- **Known limit:** at most 5 equally spaced levels. With 6, each gap is under 20% of the range and no level is found.
- **Next:** step 3, grouping the changes into phases.

### 2027-01-01: answer keys for the phases (Segment, step 1 of 7)

- **Changed:** `tests/synthetic.py --phases` writes a recording with 11 known phases and a full freeze. It also has traps: a glitch, a partial freeze, a pause, one signal in two units, and 21 slow or noisy channels. `tests/nasa.py` reads the commands and faults logged by NASA. Sift itself has not changed.
- **Why:** the right answers are fixed before the detection code exists. NASA's 95 commands also check it on a real system.
- **Design changed:** channels can have several levels instead of only high and low (see the decisions).
- **Tests:** 331 pass (23 new), and the new ones fail on 19 deliberately broken versions.
- **Next:** step 2, the levels of each channel.

### 2026-12-31: design of the Segment step, first three choices

- **Changed:** this file only. No Segment code exists yet.
- **Why:** the choices rest on trials with the 4 rocket firings and the compressor recording (see the decisions).
- **Next:** choose the shortest phase, how close in time channels must change to count as together, and how shared freezes are left out. Then split the work into steps.

### 2026-12-31: test on rocket engine data

- **Tested:** 8 files, with 4 engine firings and 4 noise tests at 1,000 Hz. All limits unchanged, no false alarm. No sensor is frozen in these files, so they say nothing about detection.
- **Fixed:** when the first line had fewer values than the header has names, the loader blamed quote marks that did not exist. Blank cells can now be left out in any line, and a header with too many names gets a clear message.
- **Added:** `--rate`, because 4 of the 8 files have no times. The JSON file has no time column in that case, so calculated times cannot pass for written ones.
- **Tests:** 308 pass (25 new), and they fail on 152 deliberately broken versions, old and new. On the 23 other real files, no flag changed.
- **Not seen by Sift:** a pressure dropout of 5 ms, a force that drifts from 13 to 37 N after a firing, and a pressure labelled MPa that reads 800 at rest.
- **Next:** design the Segment step.

### 2026-12-30: channels that freeze together

- **Changed:** `shared.py` groups the stuck stretches that start and end together. The summary lists them first, and each stretch in the JSON file points to its group. `tests/synthetic.py --shared` writes a recording to test this.
- **Why:** 63 of the 71 stuck stretches of the compressor came from 9 moments. They now read as 9 shared freezes, 1 event of on/off channels, and 5 single flags.
- **Tests:** 283 pass (49 new), and they fail on 125 deliberately broken versions, old and new. On the 23 real files, no flag changed.
- **Speed:** no difference on the compressor (6.4 s). The worst case tried, 3,000 channels all frozen 9 times, goes from 15 s to 20 s.
- **Corrected:** the compressor freezes do not prove a fault of the recorder (see the decisions).
- **Next:** test on rocket engine data.

### 2026-12-29: the `sift` command (step 7 of 7)

- **Changed:** `cli.py` adds the `sift` command, its options and the summary. The README now explains how to use it.
- **Changed after tests on real recordings:** channels without readings are flagged as silent, channels that never changed are listed apart, and times are written in days, hours and minutes.
- **Why:** using Sift no longer needs Python code. This completes the first version.
- **Tests:** 234 pass (63 new), and they fail on 73 deliberately broken versions, old and new. The packaged version, installed in a clean environment, gives the same JSON file.
- **Found:** on Windows, a symbol such as Ω stopped the command when its output was saved to a file. It now prints `?`, and the JSON file keeps the symbol.
- **Next:** decide what comes after the first version.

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

### Phases chosen by the user (2027-01-01)

Replaces the automatic splitting below.

- **Why:** the phases of a test depend on who reads it. Automatic splitting failed on all three new sources, and ranking the changes failed on one of two. On NASA, the relay columns alone found 95 of 95 commands.
- **How a recording is split:** where the columns named by the user change, or at the times of a log. Sift suggests the columns that look like commands or states. If nothing is named, it does not split.
- **On/off and text columns:** every change starts a phase, at that row. **Measurements with clear levels:** a change of level, moved back to where it begins. A measurement without clear levels is refused.
- **Step numbers:** in a column of whole numbers that changes in at most 10% of its rows, every change counts. Sift already used this 10% to tell that a channel seldom changes. Of the other whole-number columns in the NASA and CNC files, only a commanded feed rate is under it, and the nearest sensor is at 10.2%. A slow sensor in whole degrees would start a phase at every degree, if it is named.
- **Several columns:** a change in any of them starts a phase. Asking for all would miss a valve that moves alone.
- **Changes less than 0.1 s or 3 rows apart** count as one. A glitch that returns to the same values starts nothing.
- **Freezes and pauses** split as before.
- **Steps:** 1 remove the automatic splitting, 2 named columns, 3 log, 4 suggestions, 5 command, JSON file, summary and README, 6 final test.
- **Final test:** two new public sources with documented command or state columns, found before step 4. At least 90% of those that change must be suggested (under 70% is a fail), and at least half of the suggestions must be such columns (under 25% is a fail).
- **Sealed recordings:** kept for the steps that relate the sensors, because Bosch has no command column and the CNC mill only has its own labels.
- **Limits:** without commands or a log, a recording stays in one piece. Sift cannot tell if the wrong column was named.

### Test on recordings Sift has never seen (2027-01-01)

Written before downloading the data. The limits are those of commit `df06ece`.

- **Why:** the limits of the Segment step were chosen and checked on the same three sources, so their results say little about other machines.
- **Run now:** Bosch hydraulic pump tests V35 and V36 (80 tests), the odd runs of the Michigan CNC mill (9), and the first half of the cycles of the UCI hydraulic rig.
- **Sealed until the end of step 7:** the 320 other Bosch tests, the even CNC runs, and the second half of the UCI cycles. Nobody opens them or runs Sift on them before.
- **Bosch and CNC:** at least 70% of the labelled changes have a start close to them, and at least 70% of the starts are close to a labelled change. Close means 0.5 s for Bosch and 1 s for CNC. Under 50% is a fail.
- **UCI:** at least 90% of neighbouring cycles in the same condition have the same number of phases. Under 70% is a fail.
- **In between:** needs work, not a pass.
- **Luck:** the same number of starts, placed at random. Less than twice as good is a fail, whatever the score.
- **Hidden from Sift:** the labels, and the program line number of the CNC mill.
- **After the run:** a rule changes only if the cause of a failure is understood, and it must still pass all earlier tests.

### Automatic splitting (2026-12-31, abandoned 2027-01-01)

The levels, edges, freezes and pauses are still used. The agreement between channels and the repeated signals are gone.

- **What starts a phase:** several channels that change together. A change in a single channel is reported but starts nothing. Two columns with the same signal in different units count as one channel. The user can also name the channels to use.
- **How a change is found:** each channel has as many levels as it shows. Two levels are separated by a gap in the values that the channel only crosses. In trials, this found exactly one start and one end in each of the 4 rocket firings. Comparing the values just before and just after each row, or using the `ruptures` library, cut a firing into many pieces, because thrust falls all the way through it.
- **Why not only high and low (changed 2027-01-01):** on the NASA runs, 100 of 193 phase starts were near no command or fault, against 23 of 99 with several levels. A current that climbs like a staircase also showed only one of its steps.
- **How many must agree:** 10% of the channels with a say, and at least 2. With about 20 channels, two often change together by chance.
- **Close enough to be together:** 0.5 s or 5 rows, whichever is longer. Each channel counts once per change, or a short phase would lose its end.
- **Where a phase starts:** where the second channel of the group begins to change, so a lone one just before does not move it.
- **Where a channel begins to change:** the first reading outside the noise of its last still moment, which lasts at least 0.25 s and the shortest phase. If there is none, or if the move takes more than 25% of the time at the old level, the row where it reached the new level is kept.
- **Rejected for the edges:** comparing with the whole time at the old level. It went back to earlier, smaller steps, and only 69 of NASA's commands were found instead of 80. Without the 25% limit, the end of 3 firings moved 0.6 to 1.5 s too early, because thrust falls all the way.
- **Same signal:** one channel is the other times a number plus another, with no more difference than rounding explains. Two sensors that only follow each other, such as thrust and pressure, both count. So do on/off channels that always switch together, because their values cannot tell two valves from one recorded twice. Two sensors with noise under 0.2 of their last digit do count as one.
- **Shortest phase:** 0.1 s and 3 rows. A phase with too few rows for a calculation is marked as too short to study.
- **Freezes:** cut out if every measurement froze, and at least 2 did. If only some froze, they have no say meanwhile. An event of on/off channels only is kept, because it can be a real fault of the machine.
- **Edge of a freeze:** the rows where all its channels are frozen. A channel that recovers later has no say until then, and its jump is not a change.
- **Pauses:** a pause of at least 1 second and 100 usual steps ends a phase. What changed during it has no known time, so it is not listed as a change. A pause inside a full freeze does not split it.
- **Which channels count:** only those with clear levels, far apart compared with their noise. The others are cut into the same phases, and the report says why they had no say. If no channel qualifies, Sift says it cannot split the recording.
- **How much a channel may cross a gap:** 25% of the readings on its less used side. Anything from 15 to 30% gives all 4 firings. 10% misses one, and 35% cuts one in two.
- **Noise:** a gap must be 20 times the usual step, measured only on readings that differ. Counting the others made channels that flicker in their last digit look precise.
- **Known limits:** 15 of NASA's 95 commands are missed, some of them about 1 second apart. The settings were chosen on the same data, so new data may do worse.
- **Names:** a number for each phase and a letter for each pattern of levels, with the pattern written next to it. Sift never guesses a meaning such as "firing". Numbers alone would hide that the 21,491 phases found on the compressor follow only 14 patterns. Letters follow the order of appearance, so they cannot be compared between files.

### Files without times, and short lines (2026-12-31)

- **Calculated times:** only when the user gives the rate. Guessing it would make every duration wrong without a warning.
- **More names than values:** Sift stops. Dropping the last name would work for the rocket files, but in another file the missing one could be in the middle, and every channel after it would get the wrong name.
- **Dropouts, drifts and wrong units:** left for later. They need new rules, not other limits.

### Channels that freeze together (2026-12-30)

- **Observation and causes are kept apart.** The possible causes are a fixed list, and Sift never picks one. In the compressor data, the 8 on/off channels kept dropping to 0 together during the freezes, and never did elsewhere. This makes "the machine was off" less likely, but proves nothing about the recorder.
- **Together:** starts and ends each differ by at most 10% of the shorter freeze. On the 23 real files, any limit from 5% to 30% gives the same groups. Rows are counted instead of time, because a gap in the recording can turn 5 rows into 37 minutes.
- **One reference per group:** the stretch with the most matches. Going from neighbour to neighbour could chain freezes that have little in common.
- **On/off channels** (two values) are counted apart from the measurements. Constant channels and row counters are left out.
- **Channels that held without being flagged** count if they held for at least 20 times their usual stretch. A channel that changed always counts.
- **The 8 other flags of the compressor:** 5 are false alarms (motor current while the motor is off). 3 are on/off channels that show a real fault of the machine, the air leak of June. None is a sensor fault.

### Tests on real recordings (2026-12-29)

The recordings are public but not in this repository.

- **NASA ADAPT** (spacecraft power test bench, 16 runs, faults logged by NASA): 9 of 16 stuck sensors found, each from the exact line. One real miss: the light sensor of run 451, which had already been flat just before. The other 6 look normal when seen alone, or have too few value changes.
- **False alarms:** 16 among the 657 healthy channels that could be judged, one per run: circuits waiting to start, or almost switched off. 8 more alarms are real freezes caused by another fault.
- **Kotzebue, Alaska** (water level): found a freeze of 178 days, which holds 4,206 of the 4,210 readings marked "fail".
- **MetroPT-3** (train compressor, 208 MB): 7 s. All 7 measurements froze together 9 times.
- **NOAA** (tide stations): a station without data for 28 days had no flag. This led to the silent rule.
- **Kept:** the stuck rule. Catching run 451 would add 6 alarms, and ignoring channels with few values would hide a real compressor failure.
- **Silent:** no reading for at least 1 second and 100 of the channel's usual steps, counted in rows, so that a pause of the whole recording is not blamed on one channel.
- **Ideas for later:** flag sudden jumps, compare a sensor with its earlier tests.

### Options of the command (2026-12-29)

- `--set NAME=VALUE` changes any limit. **Rejected:** one option per limit (12 more on the help page) and a settings file.
- `--missing-value` and `--error-value` add to the usual markers instead of replacing them.
- The summary shows at most 3 freezes and 3 stops per channel, the longest first. The JSON file has them all.
- The output must end in `.json` and cannot be the recording itself, so a mistyped name never replaces data.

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
- A channel is flagged if it freezes or stops within 2 time steps of an error. Since the tests on real recordings, a silence without an error is flagged too.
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
