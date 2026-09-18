# Remaining satiety eight-minute harvest

This batch harvests retraining frames from the 18 scored `satiety_8min.xlsx`
videos that are not already in `satiety_training_seven.csv`.

## Included data

- 18 exact video filenames
- 102 complete labeled mating intervals
- 99 exact physical-vibration times embedded in the CSV
- 14 fully scored videos eligible for reviewed negative candidates
- 4 positive-only videos: `8_8min`, `9_8min`, `17_8min`, and `20_8min`

The positive-only videos have incomplete or uncertain ground truth. Their true
mating intervals are still harvested, but the script deliberately does not
sample anything outside those intervals as a negative.

## Run on the 5070

Put all 18 MP4 files in `C:\Users\crick\Downloads`, then run from Anaconda
Prompt:

```bat
call C:\Users\crick\Downloads\mating_detector_v7\tools\run_satiety8_remaining_engine.cmd
```

The launcher automatically uses `without_hn_5070_fp32.engine`, falling back to
`without_hn_5070.engine`. To choose a model or output folder explicitly:

```bat
call C:\Users\crick\Downloads\mating_detector_v7\tools\run_satiety8_remaining_engine.cmd "C:\path\to\model.engine" "C:\path\to\output"
```

The default output is:

```text
C:\Users\crick\Downloads\satiety8_remaining_harvest
```

The command prints the start time, finish time, and total elapsed time. It also
saves those values to `harvest_timing.txt` inside the output folder.

Every positive image still needs a mating box label. Files under
`negative_review_only` are candidates, not automatic training negatives:
review them and keep only verified non-mating frames.
