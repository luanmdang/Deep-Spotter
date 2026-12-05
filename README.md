# Deep-Spotter

This is the codebase for the paper "Deep-Spotter: When Does a Second Device Help? Few-Shot Enrollment of New Gym Exercises with a Smartwatch and Earbuds".

Deep-Spotter adds a new gym exercise from one five-second motion clip. Each device has a one dimensional convolutional network that turns its motion data into a 128-value vector. This system stores vectors as references for the exercise.

To classify a clip, it compares the new vectors with the stored references. It then combines the watch and earbud similarity scores using weights fitted on validation data and predicts the exercise with the highest score.

We trained the networks on the MM-Fit dataset, which uses a smartwatch and eSense earbuds. We evaluated the method on MM-Fit and
on our Apple Watch and AirPods recordings.

## Main results

The watch column shows the better results from the two watch-only rules. One rule uses whitening to reduce the influence of high-variance directions in the vectors, while the both column reports results after combining the watch and earbud scores. We calculate the gains from these results before rounding our results.

The AirPods rows report results for B/C and A/D, in that order. Within each pair, the system classifies one person's clips using examples from the other. During training, we rotate the earbud data up to the angles shown in the table. The 45-degree limit reflects the variation in AirPods orientation across our recordings.

| Setting | Watch (%) | Both (%) | Gain (percentage points) |
|---|---:|---:|---:|
| MM-Fit across people, harmonic mean of recall for new and known exercises | 83.9 | 92.5 | +8.7 |
| AirPods pairs, recall with rotations up to 180 degrees | 78.2 / 62.8 | 78.6 / 62.3 | +0.4 / -0.6 |
| AirPods pairs, recall with rotations up to 45 degrees | 78.2 / 62.8 | 80.8 / 68.0 | +2.6 / +5.1 |
| Participant A, new-exercise recall for one workout type at a time, rotations up to 45 degrees | 36.2 | 39.3 | +3.0 |

Giving the system the list of exercises in each session lets it relabel that session's clips. This raises participant
A's new-exercise recall from 39.3% to 54.3%.

## Install

Use Python 3.11. For GPU training, first install the PyTorch 2.2.2 wheel that matches your CUDA version. Run
`make install` or `pip install -r requirements.txt` to install the dependencies. We ran the experiments on a laptop
with an RTX 4050 (6 GB) and 22 CPU threads.

## Data

- `make mmfit` downloads about 700 MB from the public 1.7 GB MM-Fit archive and cuts the recordings into five-second
  windows. It downloads the left watch and left earbud recordings and exercise labels for all 21 workouts.
- The Apple Watch and AirPods evaluations require private Sensor Logger exports. If you have access to the exports,
  use the participant IDs `A` through `F` from the paper and save each export at
  `data/<participant>/<session>/sensor_log_<exercise>[_set_<n>].zip`.

The release includes de-identified set annotations in `data/marks.json`. For each recording from participants A and E, the file gives three ways to locate the set. It lists a fixed
crop from 10 to 60 seconds, the interval a motion detector found, and the intervals an AI model marked on plots of
the repetitions. It also records the confidence of the AI marks. For participants B, C, and D, the code reads the
start and end markers they entered in Sensor Logger.

## Reproducing the paper

Run these commands with the public MM-Fit data to reproduce Table 2, stage 4, and the MM-Fit results in Table 3.

```sh
make mmfit && make train && make evaluate-mmfit && python src/main.py mmfit-tables
```

Run `make search` separately for Table 2, stages 1 through 3. `make reproduce` also runs the Apple Watch and AirPods evaluations and requires the private recordings. Run `make help` to list all commands.

Outputs go to `runs/`. Set `RUNS` to use another directory. Up to eight evaluations run at once by default. Set `JOBS`
to change that limit. The times below are for our laptop.

| Step | What it does | Time |
|---|---|---|
| `make mmfit` | Download the MM-Fit files and cut the recordings into windows. | 15 min |
| `make train` | Train the watch and earbud networks on five splits with three random seeds per split. The six earbud rotation limits are 0, 10, 20, 45, 90, and 180 degrees. | A few hours (GPU) |
| `make evaluate-mmfit` | Evaluate on MM-Fit test data and produce Table 2, stage 4. | 1 h |
| `make windows embed` | Cut the private recordings into windows and run them through the trained networks. | Minutes |
| `make evaluate-recordings` | Evaluate on the private recordings, including both pairs, and produce Table 2, stage 5. | 1 to 2 h |
| `make report` | Write the results and analyses listed below. | Minutes |
| `make search` | Search for encoder settings on MM-Fit validation workouts for Table 2, stages 1 through 3. | About a day (GPU) |

`make train` also trains networks that leave out two known exercises at a time. The evaluation treats the held-out
exercises as new when it fits the rule for combining watch and earbud scores.

Report files go to `runs/report/`. `make search` prints its results to the terminal.

| In the paper | Output |
|---|---|
| Table 2 | `make search` output (stages 1 through 3), `table2_stage4.txt`, `table2_stage5.txt` |
| Table 3, left (MM-Fit) | `mmfit_tables.txt` |
| Table 3, right, and Section 5 | `numbers.txt` |
| Section 4, variation in device placement | `spread.txt` |
| Appendix A, time between example and test and which earbud was worn | `error_analysis.txt` |

`make test` runs unit tests on synthetic data. `make lint` runs Ruff on the source and tests.

## Layout

Run individual commands with `python src/main.py <command>`.

```text
src/
  main.py             Command-line entry point
  data.py             MM-Fit downloads and windowing, Sensor Logger exports, exercise labels, and set markers
  models.py           Network definitions, training, and data augmentation
  enroll.py           MM-Fit splits, enrollment, whitening, relabeling, and score fusion
  mmfit.py            MM-Fit test results, encoder search, and validation scores
  recordings.py       Windowing and evaluation for the private recordings
  pairs.py            Evaluation on the two participant pairs
  report.py           Result tables and error analysis
tests/                Unit tests
data/marks.json       Set intervals for the private recordings
```

## License

The code is available under the [MIT License](LICENSE).
