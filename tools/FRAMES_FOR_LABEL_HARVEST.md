# Building `frames_for_label` on the 5070

This workflow combines the completed 30-second experiment harvest with 12 new
training recordings. It creates one flat labeling folder while retaining every
raw harvest folder separately.

## Recording split

The confidence and coverage harvests process these 12 training sessions:

- Three-minute experiments: `mating53`, `mating60`, and `mating89`
- Every-other-mating experiments: `ov1` and `ov4`
- Eight-minute experiments: `28_8min`, `29_8min`, `30_8min`, `32_8min`,
  `33_8min`, `34_8min`, and `35_8min`

These six full recordings remain untouched final tests:

- `mating61`
- `mating67`
- `ov8`
- `37_8min`
- `40_8min`
- `41_8min`

No segment or frame from a final-test recording is scanned. All chunks from one
recording stay in the same split.

`mating89` has no matching Jetson summary in the PC Downloads folder. Its CSV
contains the five complete human-scored mating intervals and all six historical
physical-vibration times. Its sixth mating has no human-scored end, so the tool
extracts positive frames only from matings 1-5 and disables every negative
category for that recording.

## What runs

`run_frames_for_label.cmd` runs three stages in order:

1. WITHOUT and NEWEST process the 12 training sessions. Each model selects 12
   low-confidence frames per scored mating, 25 general high-confidence false
   positives per complete session, and 10 false positives from the two minutes
   after each mating. Selections are at least seven seconds apart.
2. The model-free coverage extractor processes all 12 completed 30-second
   recordings plus the 12 new training sessions. It selects up to 75 extra true
   mating frames per recording. Roughly half spread across time and half maximize
   visual difference. It does not load either TensorRT engine.
3. The organizer copies the selected images into `frames_for_label`. It removes
   per-recording subfolders, strips timestamp IDs from display names, and merges
   exact WITHOUT/NEWEST overlaps so the same physical frame appears once.

Both extraction stages remove ten seconds at each human-scored mating boundary.
They also exclude every delivered vibration, plus five seconds before and after
the recorded stimulus interval. Coverage extraction skips frames already chosen
by either confidence model, so the 75-frame set adds new physical frames whenever
the recording has enough eligible footage.

## PC paths

The package expects:

```text
C:\Users\crick\Downloads\without_hn_5070_fp32.engine
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine
C:\Users\crick\Downloads\30_sec_dual_model_harvest
C:\Users\crick\Downloads\Vib 30 sec after each mate + vib 8 min into 6th mate
C:\Users\crick\Downloads\aviv_mating_stuff\Vib 3 min into each mating
C:\Users\crick\Downloads\aviv_mating_stuff\Vibration every other mating overnight
C:\Users\crick\Downloads\aviv_mating_stuff\Vibration 8 min into every mating
C:\Users\crick\Downloads\mating89_20260720_150730_151663.mp4
```

The known fallback engine names are accepted when the preferred paths are absent.

## Output layout

```text
C:\Users\crick\Downloads\frames_for_label\
  01_low_confidence_true_matings\
  02_false_positives\
    01_fp_2min_after_mating\
    02_other_false_positives\
  03_true_mating_timed_diverse\
  frames_for_label_manifest.csv
  README.md
  BUILD_COMPLETE.json
```

Images sit directly in the category folders rather than another folder for each
video. The two-minute post-mating false positives sort above the other false
positives.

Example filename:

```text
mating32v4__t0h08m07s000ms__low_conf_true__v1f0004870__WITHOUT-c0.049.jpg
```

The filename contains the short video name, exact encoded-video time, extraction
reason, segment/frame identity, and model confidence when applicable. Windows
does not permit colons in filenames, so the manifest also stores time as
`H:MM:SS.mmm`.

## Starting the long run remotely

Use `start_frames_for_label_background.cmd`. It asks Windows to create the
harvest through `Win32_Process`, so the worker is not owned by SSH or WSL and
continues if either connection closes. Before starting, it searches for an
existing batch, confidence harvester, coverage harvester, or organizer. If one
is already running, it prints that process and does not start a duplicate.

Progress and errors are written separately:

```text
C:\Users\crick\Downloads\frames_for_label_5070\frames_for_label_windows.log
C:\Users\crick\Downloads\frames_for_label_5070\frames_for_label_windows_error.log
```

The older tmux wrapper remains in the package for interactive WSL use, but the
Windows-native launcher is the reliable choice when starting through Windows
OpenSSH. The PC must remain powered on and awake.

## Resume behavior

Confidence and coverage outputs are written first to:

```text
C:\Users\crick\Downloads\new_12_dual_model_harvest
C:\Users\crick\Downloads\true_mating_coverage_75
```

Each completed recording has a manifest and state marker. Running the same tmux
job again skips completed work. The final `frames_for_label` folder is created
only after every extraction stage succeeds. Once `BUILD_COMPLETE.json` exists,
rerunning the launcher leaves that final folder alone.

Do not add false-positive images to training until each still has been reviewed.
Keep only frames where no genuine mating pair is visible anywhere in the image.
