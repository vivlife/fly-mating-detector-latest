# Harvest frames for retraining

Use `tools/harvest_safe_retraining_frames.py` for newly recorded videos that were
never part of training. It selects useful, visually different frames without
repeating the old hard-negative mistake.

The tool is standalone: it does not import the live `mating_detector_v7` package.
Copying the script, CSV, launchers, videos, and the 5070-built engine is sufficient.

## Split videos first

Split by complete recording, never by individual frame.

- With 30 new videos: use 20 training, 5 validation, and 5 final-test videos.
- With 50 new videos: use about 35 training, 7 validation, and 8 final-test videos.
- Keep at least 5 complete videos in validation and 5 in final test whenever possible.
- Balance Jetsons, lighting, experimental conditions, fly density, and recording dates
  across the three groups.

The validation videos may guide model/checkpoint selection. Do not train on them.
Run the final-test videos only after the model and live parameters are frozen.

More independent videos are more valuable than hundreds of nearly identical frames
from one video. The default selection is 20 positive frames per labeled mating:

- 8 lowest-confidence or missed frames
- 12 model-independent, visually diverse frames

Twenty five-mating training videos therefore contribute roughly 2,000 new positive
images, which is a strong first retraining round. Include additional videos when they
add a new Jetson, lighting condition, camera appearance, arena, or failure mode.

## Required ground truth

Use the existing wide CSV format:

```csv
video_filename,n_true,m1s,m1e,m2s,m2e
mating101,2,00:40,14:20,22:10,38:45
control101,0,,,,
```

Every mating used for positive extraction needs both a start and an end time.
Physical vibration bouts can be supplied in either of two ways:

1. Put matching `<video-stem>_summary.json` files under the summary directory.
2. Use the long CSV format and add one `record_type=observed_stimulus` row per
   physical vibration with `observed_stimulus_s` and `stimulus_duration_s`. Set
   `stimulus_log_complete=1` only when every vibration in that video is listed.

When the CSV contains a complete stimulus log, the 5070 does not need the Jetson
summary files. If both sources are present, duplicate intervals are merged.

## Run on the 5070

From the activated Anaconda environment in `C:\Users\crick\Downloads`:

```cmd
call mating_detector_v7\tools\run_safe_retraining_harvest.cmd "C:\Users\crick\Downloads\ground_truth_new.csv" "C:\Users\crick\Downloads\new_videos" "C:\Users\crick\Downloads\new_videos" "C:\Users\crick\Downloads\WITHOUT.pt" "C:\Users\crick\Downloads\safe_retraining_harvest_v1" "mating121,mating122,mating123,mating124,mating125,mating126,mating127,mating128,mating129,mating130"
```

Replace the model argument with a compatible `.engine` to run TensorRT inference
on the 5070. TensorRT engines are machine-specific; use the engine built on that
5070.

The final argument is the comma-separated validation and final-test holdout list.
The named videos are skipped completely.

## Frames excluded

- The first and last 10 seconds of every labeled mating
- The 10 seconds immediately before and after every labeled mating
- Every delivered physical vibration, using its recorded start and duration
- Frames less than 7 seconds apart

## Review the output

- `positive_hard/`: hand-label every genuine mating pair in the entire frame.
- `positive_diverse/`: hand-label every genuine mating pair in the entire frame.
- `negative_review_only/`: do not train directly. Keep only still images that are
  unambiguously non-mating and contain no genuine mating anywhere else.

The tool intentionally creates no `.txt` files. This prevents an unreviewed image
from silently becoming a YOLO background label. Brief mounting or courtship that
only becomes a false event after watching later frames should not be used as a
single-frame negative; the live persistence logic should reject it.

Negative candidates are generated only when the declared `n_true` count exactly
matches the complete start/end intervals in that video. Incomplete ground truth can
still contribute labeled positive frames, but it can never produce negative frames.
