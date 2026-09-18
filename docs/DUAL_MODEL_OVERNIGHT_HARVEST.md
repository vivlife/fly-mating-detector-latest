# Harvesting the 30-second/sixth-mating recordings

Use `tools/harvest_dual_model_frames.py` for the recordings in:

`Vib 30 sec after each mate + vib 8 min into 6th mate`

These experiments were saved as three-hour video chunks. The harvester reads each
`*_summary.json`, joins `_v1.mp4`, `_v2.mp4`, and later chunks on one continuous
timeline, and maps Jetson vibration times onto encoded video time. Finder files
such as `._*.json` and `* (copy).mp4` are ignored.

The same harvester accepts older one-video sessions whose summary stores
`artifacts.video` instead of `video_segments`. It maps summary timestamps to the encoded MP4
timeline before excluding vibration frames.

## Ground truth

The harvester accepts a CSV, not an Excel workbook. Keep
`30_sec_SCORED.xlsx` unchanged and export its scored table as a CSV. For videos
split into three-hour chunks, the simplified file can retain segment-local time:

```csv
video_key,video_filename,n_true,ground_truth_complete,timebase,m1s,m1e
30_2,30_2,1,1,segment_local,v1@00:05:32,v1@00:19:02
```

The harvester reads the real MP4 durations and converts `vN@H:MM:SS` to one
continuous encoded-video timeline. This avoids assuming that every nominal
three-hour segment contains exactly three hours of frames.

`tools/normalize_segmented_ground_truth.py` converts notes such as
`0:05:32 v1` or `1:05:05 (vib 10 min in)` into this format. It keeps only the
timestamp and current video number. It marks a row complete only when the source
`usable until?` cell says `all`; blank rows remain positive-only.

The ordinary continuous-time wide format is also accepted:

```csv
video_key,video_filename,n_true,ground_truth_complete,m1s,m1e,m2s,m2e
30_2_20260728_190102_833095,30_2_20260728_190102_833095,6,1,00:05:31,00:19:23, ...
```

or the long format already used by the other harvest tools:

```csv
video_key,video_filename,declared_true_count,ground_truth_complete,record_type,mating_number,start_s,end_s
30_2_20260728_190102_833095,30_2_20260728_190102_833095,6,1,true_mating,1,331,1163
```

Use the full session stem. This matters for `30_35`, which has two different
timestamped sessions on the drive. The program stops with an ambiguity error
instead of guessing.

The Lexar copy inspected on July 30 was missing
`30_23_20260729_111348_744996_v5.mp4` through `_v8.mp4`, although its summary
lists all four as finalized. The harvester uses `_v1` through `_v4` for that
session and records the missing names in its JSON summary. If a middle chunk is
missing, later chunks are ignored instead of being pulled earlier on the
timeline. This prevents ground-truth timestamps from shifting.

## Copy the required files to the 5070

The PC needs:

- Every `_vN.mp4` chunk selected for harvesting
- Its matching `*_summary.json`
- The exported ground-truth CSV
- The 5070-built WITHOUT and NEWEST TensorRT engines
- `harvest_dual_model_frames.py`
- `harvest_safe_retraining_frames.py`
- `normalize_segmented_ground_truth.py` (kept for provenance; the cleaned CSV is already usable)
- `run_dual_model_overnight_harvest.cmd`

Put the videos and summaries in one media folder. Keep at least six complete
sessions out of the harvest for validation/final testing.

## Run both engines

### Double-click the standard run

The packaged `run_dual_model_overnight_harvest.cmd` now works when double-clicked. With no
arguments it uses:

```text
Media:
C:\Users\crick\Downloads\Vib 30 sec after each mate + vib 8 min into 6th mate

Ground truth:
<media folder>\30_sec_ground_truth.csv
or, as a fallback, 30_sec_ground_truth.csv beside the CMD file

WITHOUT:
C:\Users\crick\Downloads\without_hn_5070_fp32.engine

NEWEST:
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine

Output:
C:\Users\crick\Downloads\30_sec_dual_model_harvest
```

The launcher uses
`C:\Users\crick\anaconda\envs\pytorch_env\python.exe` automatically, so double-clicking does not
depend on an already activated Anaconda Prompt. It checks all inputs and required Python imports
before inference. The window remains open after success or failure and prints the exact problem
instead of disappearing.

`run_30_sec_folder_harvest.cmd` remains as a compatibility alias and starts the same standard run.

### Custom paths

From the activated Anaconda prompt in `C:\Users\crick\Downloads`:

```cmd
call mating_detector_v7\tools\run_dual_model_overnight_harvest.cmd "C:\Users\crick\Downloads\30_sec_ground_truth.csv" "C:\Users\crick\Downloads\30_sec_media" "C:\Users\crick\Downloads\without_hn_5070.engine" "C:\Users\crick\Downloads\NEWEST_5070.engine" "C:\Users\crick\Downloads\30_sec_dual_model_harvest" "FULL_HOLDOUT_SESSION_1,FULL_HOLDOUT_SESSION_2,FULL_HOLDOUT_SESSION_3,FULL_HOLDOUT_SESSION_4,FULL_HOLDOUT_SESSION_5,FULL_HOLDOUT_SESSION_6"
```

Replace the two engine filenames with their exact names on the PC. The final
argument is the comma-separated holdout list.

If the complete Lexar folder is copied to Downloads with its original name, put
the simplified CSV inside it as:

```text
C:\Users\crick\Downloads\Vib 30 sec after each mate + vib 8 min into 6th mate\30_sec_ground_truth.csv
```

Then either double-click `run_dual_model_overnight_harvest.cmd` or use the shorter compatibility
launcher:

```cmd
call dual_model_harvest_5070\run_30_sec_folder_harvest.cmd
```

That launcher reads every video and summary directly from the copied folder and
writes the result to `C:\Users\crick\Downloads\30_sec_dual_model_harvest`. It
uses these verified 5070 engines:

```text
C:\Users\crick\Downloads\without_hn_5070_fp32.engine
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine
```

The second engine is the TensorRT export beside the `best.pt` whose metadata and
SHA-256 match the repository's `NEWEST.pt`. To skip complete sessions, pass one
optional comma-separated argument:

```cmd
call dual_model_harvest_5070\run_30_sec_folder_harvest.cmd "FULL_HOLDOUT_SESSION_1,FULL_HOLDOUT_SESSION_2"
```

The launcher resumes at the next incomplete session when the same command is run
again. It rejects a resume if an engine file, input path, available video
inventory, holdout list, or selection setting changed.

## Output folders

Each model gets three folders:

- `true_mating_low_confidence`: 12 low-confidence or missed frames per true mating
- `false_positive_high_confidence`: 25 confident false-positive candidates per session
- `false_positive_post_mating_2min`: 10 confident candidates after each true mating

The post-mating window starts 10 seconds after the scored end and stops at two
minutes or 10 seconds before the next scored mating. Samples remain at least
seven seconds apart. All physical vibration intervals, plus five seconds on each
side, are excluded.

The scan does not continue through unrelated footage after the scored data:

- a ground-truth-complete recording stops two minutes after its final scored
  mating, preserving the requested final post-mating negative window;
- a positive-only/incomplete recording stops at its final scored mating end;
- a zero-mating complete control has no mating-based cutoff and uses its full
  available video.

Each model's `harvest_summary.json` records `processed_through_video_s`,
`unscanned_tail_s`, and the cutoff basis.

Vibration timing comes from the structured `*_summary.json`, not from parsing
free-text `.log` lines. Delivered `matings[].punishments[]` and
`observed_stimuli[]` entries supply the session start and duration. The harvester
maps those values to encoded-video time, excludes them with the configured
padding, and writes the resulting intervals under
`excluded_vibration_windows_video_s` in each session's model summary.

`combined_deduplication_manifest.csv` lists each physical frame once.
`dual_model_overlap.csv` lists frames selected by both models. Do not put the
same source frame into training twice.

No YOLO labels are created. Review every frame before labeling it positive or
turning it into an empty-label negative.
