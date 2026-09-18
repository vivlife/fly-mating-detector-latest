# ov session diagnosis and retraining tooling

Built 2026-07-28 to find out why the every-other-mating vibration kept misfiring in the
overnight `ov1`-`ov8` sessions, and then to fix the model behind it. The written findings are
in [`../../docs/OV_VIBRATION_DIAGNOSIS.md`](../../docs/OV_VIBRATION_DIAGNOSIS.md).

Short version: the detector goes completely blind for one to two minutes in the middle of some
long matings. The program then ends the mating, counts it, and counts the second half as a new
one, which flips the odd/even parity for the rest of the session. Across the 70 hand-scored
matings there were 5 protocol errors, but a single miscount poisons everything after it, so
roughly half of each session is unusable.

## What you need that is not in this repo

`.gitignore` keeps session output out of git, so the `*.log` and `*_summary.json` files these
scripts read are not here. Put a session's log and summary in a folder and point the scripts at
it. Ground truth is `vib_every_other_mate_ov.xlsx`, hand-scored per session; `diagnose_ov.py`
reads it from `~/Downloads` unless you pass `--gt`.

The sheet's format: one row per session. `vib odd/even?` says whether the vibration starts on
the 1st or 2nd true mating. `usable until?` is the last mating before the program made an
error. Times are `HH:MM:SS` inside a video segment, and a `v#` in a cell means that mating and
every later one comes from that segment until the next `v#`.

## Diagnosis

    python diagnose_ov.py --all <dir with *_summary.json>

Per true mating: how many records the program made over it, what protocol number it assigned,
whether the vibration fired and when, and a verdict naming the failure (split, merge, missed,
parity flip). It reconstructs the protocol numbering the same way `ended_mating_count()+1` does
live, and that reconstruction matches the program's own `n_valid_completed_matings` on all
seven sessions checked.

    python gaps_ov.py

The two gap populations. Blind gaps inside one mating are what cause splits; real gaps between
matings set the ceiling on how long the rejoin window may be. Longest blind gap was 2:12 and
the shortest real gap was 3:30 across 64 observations, which is what makes raising
`FLY_MATING_REJOIN_SECONDS` from 18 to about 150 defensible.

    python clips_ov.py

Session time to video file and offset, using each session's own `video_segments` table rather
than assuming a 3 h rotation.

## Retraining

    python harvest_blind_gaps.py --videos <dir>

Nine blind windows are built in. It maps each to a segment file, cuts a padded context clip
with ffmpeg, and takes up to `--max` frames from the blind span. The count is a ceiling:
selection is farthest-point sampling and it stops once nothing is more than `--diff-floor` away
from a frame already picked. Seven of the nine windows stopped early; 228 frames total.

A plain gray thumbnail cannot tell these frames apart. The arena is static and fills the frame,
so the largest distance between any two frames in a 32 s window was 0.005 on a 0-to-2 scale.
The script subtracts a per-window median background, which is the empty arena, and compares the
residual, which is the flies. Median distance between two frames then comes out around 1.5.

    python next_to_label.py --frames <harvest dir> --labels <dir>

Ranks the still-unlabeled frames by distance to the nearest already-picked frame, so you can
see whether a window has anything new left before spending time on it.

    python merge_datasets.py --dataset A --dataset B --new <frames> --new-labels <dir> --out C

Merges YOLO datasets and newly labeled frames into one training set, keeping train/val/test
separated. Before writing anything it deduplicates by image hash, flags filenames that appear
in two sources with different bytes, checks every label is class 0, and refuses to write if one
clip lands in two splits.

Two rules about newly labeled frames, which are different cases:

- No `.txt` at all means the frame was never opened in the labeling tool. It is skipped.
  Writing it out with an empty label would assert there is no mating pair in it, and every one
  of these frames was harvested because there is.
- An empty `.txt` means the frame was opened and deliberately not boxed. It is kept as a
  negative.

<!-- -->

    python inspect_dataset.py <dataset root> [more...]

What is in a dataset, grouped by the provenance encoded in each filename, with positives and
negatives counted separately. Use it to check whether a dataset still holds its hard negatives.

    python compare_runs.py <ultralytics project dir>

Every training run at its own best epoch, which is the checkpoint `best.pt` actually saved.
Reading the tail of `results.csv` compares the wrong rows.

## Validation

    python validate_model.py --weights best.pt --session ov7 --videos <dir> --package <dir>

Exports an FP32 TensorRT engine, replays a whole session through `offline_runner`, and scores
it against the ground truth. `--package` is the folder holding `mating_detector_v7`.

The replay uses the settings `run_main.sh` exports, including the per-session fly length the
live run measured, which varies from 24.8 to 31.5 px across these sessions. The live
vibrations are replayed with `--observed-stimulus-at-frame` at the exact frames read from the
session's own summary, so the same hard lock arms and the pair scattering under the relay is
not read as the mating ending. The buzz counts as an observed event, not as an output the
model earned.

ov7 is the default because it is the only session whose entire ground truth fits inside one
3 h segment, and because it contains the 1:46 blackout that split true mating 5. Read the row
for true mating 5: `2 (2 valid) 5,6 | SPLIT into 2 counted matings` is the old behavior.

Always run the old model through this first as a control. If the replay does not reproduce the
split, the offline settings do not match the Jetson and no comparison against it means
anything.

## Launchers

`RUN_EVERYTHING.cmd` does the whole sequence on the lab PC: fine-tune from `UPDATED.pt`,
fine-tune from `WITHOUT.pt`, compare the runs, then replay ov7 with the old model and each new
one. `CHECK_LABELS.cmd` runs the merge in dry-run to check labels line up before training.
Both set `KMP_DUPLICATE_LIB_OK` inside `setlocal`, because torch and numpy each ship
`libiomp5md.dll` and loading both aborts; nothing in the conda env is modified.

## Result of the first retraining round

Same val split for all four, so these are comparable:

| model | best epoch | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| fine-tuned from UPDATED.pt | 42 | 0.8730 | 0.9307 | 0.9595 | 0.4709 |
| fine-tuned from WITHOUT.pt | 54 | 0.9069 | 0.8812 | 0.9543 | 0.4222 |
| trained from stock yolov8s | 37 | 0.8869 | 0.8119 | 0.9125 | 0.3340 |
| WITHOUT.pt (the old model) | 19 | 0.8633 | 0.9158 | 0.9396 | 0.3863 |

Fine-tuning from `UPDATED.pt` on the merged set beat the old model on every metric. Starting
from the stock checkpoint instead was clearly worse, which is worth remembering: the accumulated
fine-tuning in `UPDATED.pt` is worth more than a clean restart.

Recall is the column to watch. It tracks how often the pair is found at all, which is the
failure that splits a mating in two. mAP50 is measured on val, which is mostly frames the
detector already handled, so it cannot tell you whether the model survives a two-minute
blackout. Only the ov7 replay answers that.
