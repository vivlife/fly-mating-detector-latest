# Recent novel dual-model harvest

This package runs WITHOUT and NEWEST over 17 human-scored sessions that have physical-vibration records and were absent from both the known frame-harvest outputs and the 2,101-row dataset used to train NEWEST.

The batches are:

- Four three-minute sessions: `mating53`, `mating60`, `mating61`, and `mating67`.
- Three every-other-mating sessions: `ov1`, `ov4`, and `ov8`.
- Ten later eight-minute sessions: `28`, `29`, `30`, `32`, `33`, `34`, `35`, `37`, `40`, and `41`.

The harvester removes frames near every physical vibration recorded by the Jetson. It selects low-confidence true-mating frames, high-confidence false positives, and post-mating false positives. `ov4` and `28_8min` are positive-only because their human annotations stop before the complete recording ends.

## Required PC layout

Extract this package into:

```text
C:\Users\crick\Downloads\recent_novel_dual_harvest_5070
```

Keep the experiment folders under:

```text
C:\Users\crick\Downloads\aviv_mating_stuff\Vib 3 min into each mating
C:\Users\crick\Downloads\aviv_mating_stuff\Vibration every other mating overnight
C:\Users\crick\Downloads\aviv_mating_stuff\Vibration 8 min into every mating
```

Each folder must retain its matching `*_summary.json` files beside the MP4 files.

The package expects these engines:

```text
C:\Users\crick\Downloads\without_hn_5070_fp32.engine
C:\Users\crick\Downloads\mating_train_v1\finetune_updated\weights\best_fp32.engine
```

Fallback names `without_hn_5070.engine` and `NEWEST_5070_fp32.engine` are also accepted.

## Run from WSL

```bash
cd /mnt/c/Users/crick/Downloads/recent_novel_dual_harvest_5070
tmux new-session -d -s recent_harvest "bash ./run_recent_novel_in_tmux.sh"
```

The tmux session is detached immediately, so an SSH or Wi-Fi interruption does not stop it. Check progress without attaching:

```bash
tmux ls
tail -n 50 /mnt/c/Users/crick/Downloads/recent_novel_dual_harvest_5070/recent_novel_harvest.log
```

The three output folders are created directly under `C:\Users\crick\Downloads`. Running the command again is safe: completed model/session combinations are skipped.
