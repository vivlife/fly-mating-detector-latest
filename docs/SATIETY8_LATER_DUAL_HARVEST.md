# Later eight-minute frame harvest

This batch covers ten scored recordings from `Vibration 8 min into every mating` that were not in
the dataset used to train `NEWEST.pt` and were not part of the two earlier satiety harvests.

## Sessions in this batch

The CSV uses complete session filenames so duplicate short names cannot select the wrong video:

- `28_8min_20260721_184502_243803.mp4`
- `29_8min_20260721_184111_656249.mp4`
- `30_8min_20260721_183743_769784.mp4`
- `32_8min_20260722_115036_704540.mp4`
- `33_8min_20260722_114906_958266.mp4`
- `34_8min_20260722_113956_314368.mp4`
- `35_8min_20260722_115756_915525.mp4`
- `37_8min_20260722_113508_907328.mp4`
- `40_8min_20260722_112951_870490.mp4`
- `41_8min_20260722_113259_228079.mp4`

`28_8min` is positive-only. Its workbook row says that additional matings occur after the fourth
scored interval, so the harvester stops at the end of that interval and never treats later frames as
negatives. The other nine rows cover the complete usable recording. `40_8min` contains five human
matings even though the live program counted six, making it useful for reviewing false-positive
candidates.

The CSV preserves the raw Jetson delivery times in `observed_stimuli_session_s`. It intentionally
leaves `observed_stimuli_s` blank. The harvester reads the same deliveries from each summary and
maps them from wall-clock session time to encoded-video time, avoiding duplicate or shifted
vibration exclusions when the camera wrote slightly fewer than ten frames per second.

The following recordings are deliberately absent:

- `22_8min`, the separate July 22 `30_8min`, `38_8min`, and `39_8min` need human ground truth.
- `6_8min_20260720_181216_581602.mp4` and `29_8min_20260721_183658_991021.mp4` are 258-byte empty
  MP4 shells and contain no frames.
- Sessions already present in `satiety_training_seven_harvest` or `satiety8_remaining_harvest` are
  not repeated.

## Files to place on the 5070

If you received `satiety8_later_dual_harvest_5070.zip`, extract its folder directly into
`C:\Users\crick\Downloads` and keep the files together. It runs independently of the main project
folder.

If you are copying from the repository instead, place these files together in
`mating_detector_v7\tools`:

- `harvest_dual_model_frames.py`
- `harvest_safe_retraining_frames.py`
- `run_dual_model_overnight_harvest.cmd`
- `run_satiety8_later_dual_harvest.cmd`
- `satiety8_later_scored.csv`

Put the video folder at:

```text
C:\Users\crick\Downloads\Vibration 8 min into every mating
```

The matching `*_summary.json` files must remain beside the MP4 files. The launcher expects these
5070 engines:

```text
C:\Users\crick\Downloads\without_hn_5070_fp32.engine
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine
```

It also accepts `without_hn_5070.engine` and `NEWEST_5070_fp32.engine` as fallback names.

## Run

Double-click:

```text
run_satiety8_later_dual_harvest.cmd
```

The window stays open on success or failure. Output goes to:

```text
C:\Users\crick\Downloads\satiety8_later_dual_model_harvest
```

To exclude whole sessions as holdouts, run this in Anaconda Prompt and list their CSV keys:

```bat
call C:\Users\crick\Downloads\mating_detector_v7\tools\run_satiety8_later_dual_harvest.cmd "37_8min,40_8min"
```

The output folders contain review images, not ready-to-train labels. Draw a mating box on every
retained positive image. Review every negative candidate and keep it only when the frame truly has
no mating pair. When combining this output with an older harvest, de-duplicate by source session and
frame time.
