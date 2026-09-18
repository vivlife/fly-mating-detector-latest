# First seven retraining videos

The first training batch uses five completely labeled 8-minute satiety recordings:

- `7_8min_20260720_185414_436638.mp4`: missed true-mating coverage plus one later
  false physical vibration.
- `16_8min_20260721_112033_184238.mp4`: the sixth true mating failed the live
  evidence gate at its 8-minute due time.
- `18_8min_20260721_114519_039562.mp4`: early and late true matings were split or
  detected about six minutes late.
- `25_8min_20260721_120904_851855.mp4`: clean six-mating reference run.
- `26_8min_20260721_123121_771046.mp4`: split long matings and a missed fourth
  vibration.
- `mating91_20260720_151122_527259.mp4`: five human-scored mating onsets,
  including the fifth mating that received a duplicate vibration.
- `mating93_20260720_153205_521492.mp4`: five human-scored mating onsets,
  including the fifth mating that received a duplicate vibration.

This gives 28 fully timed true matings plus 10 conservative pre-stimulus positive
windows from `mating91` and `mating93`. Only the onsets are human-scored for those
two recordings, so each window ends 170 seconds after onset, 10 seconds before the
3-minute stimulus deadline. Those artificial window ends are not biological mating
ends. Both recordings have `ground_truth_complete=0`, which automatically disables
negative-frame harvesting from them.

`tools/satiety_training_seven.csv` contains all 36 physical vibration starts and
their 9.5-second durations, including duplicate and unmatched vibrations. The frame
harvester therefore excludes the actual vibration images even when Jetson summary
files are not copied to the 5070.

Put the seven exact MP4 files in `C:\Users\crick\Downloads`. From the activated
Anaconda prompt, run:

```cmd
call mating_detector_v7\tools\run_satiety_training_seven_engine.cmd
```

The launcher prefers `without_hn_5070_fp32.engine`, falls back to
`without_hn_5070.engine`, and writes `satiety_training_seven_harvest` in Downloads.
You may pass an explicit engine and output path as the first two arguments.

Every selected positive image still requires human bounding-box labeling.
`negative_review_only` images are not training-ready until individually verified.
