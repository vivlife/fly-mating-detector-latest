# Later eight-minute frame harvest

This batch covers ten scored recordings from `Vibration 8 min into every mating` that were not in the dataset used to train `NEWEST.pt` and were not part of the two earlier satiety harvests.

## Recordings

The CSV uses complete filenames so duplicate short names cannot select the wrong video:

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

`28_8min` is positive-only. Its workbook row says additional matings occur after the fourth scored interval, so the harvester stops at the end of that interval and does not use later frames as negatives. The other nine rows cover the complete usable recording. `40_8min` contains five human-scored matings even though the live program counted six.

The CSV stores the Jetson's raw delivery times in `observed_stimuli_session_s`. The harvester reads the same deliveries from each summary and maps them from wall-clock session time to encoded-video time. This accounts for small differences between session time and recorded-video time.

The following recordings are deliberately absent:

- `22_8min`, the separate July 22 `30_8min`, `38_8min`, and `39_8min` need human ground truth.
- `6_8min_20260720_181216_581602.mp4` and `29_8min_20260721_183658_991021.mp4` are 258-byte empty MP4 shells.
- Sessions already present in `satiety_training_seven_harvest` or `satiety8_remaining_harvest` are not repeated.

## Expected Windows layout

Extract the ZIP directly into `C:\Users\crick\Downloads`. The scripts expect the videos and their matching `*_summary.json` files here:

```text
C:\Users\crick\Downloads\aviv_mating_stuff\Vibration 8 min into every mating
```

The scripts use these engines:

```text
C:\Users\crick\Downloads\without_hn_5070_fp32.engine
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine
```

They also accept `without_hn_5070.engine` and `NEWEST_5070_fp32.engine` as fallback names.

## Run inside tmux

From WSL:

```bash
cd /mnt/c/Users/crick/Downloads/satiety8_later_dual_harvest_5070
tmux new-session -d -s satiety8_harvest "bash ./run_satiety8_later_in_tmux.sh"
```

The detached tmux session continues if SSH or Wi-Fi disconnects. Check it without attaching:

```bash
tmux ls
tail -n 40 /mnt/c/Users/crick/Downloads/satiety8_later_dual_harvest_5070/satiety8_later_harvest.log
```

Output goes to:

```text
C:\Users\crick\Downloads\satiety8_later_dual_model_harvest
```

The output folders contain review images, not ready-to-train labels. Draw a mating box on every retained positive image. Review every negative candidate and keep it only when the frame truly has no mating pair.
