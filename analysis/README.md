# Analysis folders

`analysis/` contains investigations that explain a measured failure and preserve the scripts used
to reproduce it. These tools are not part of the live Jetson process.

## `ov_vibration/`

This folder analyzes the `ov1`-`ov8` overnight every-other-mating sessions. It:

- aligns program events with hand-scored matings;
- measures detector blackouts inside true matings;
- measures real gaps between matings;
- identifies odd/even protocol drift;
- harvests frames from blind windows;
- merges reviewed YOLO datasets with split and duplicate guards;
- compares retraining runs at their actual best epoch;
- replays a candidate model through the same monitor logic used live.

Start with [`ov_vibration/README.md`](ov_vibration/README.md). The plain-language findings are in
[`../docs/OV_VIBRATION_DIAGNOSIS.md`](../docs/OV_VIBRATION_DIAGNOSIS.md).

Session `.log`, `_summary.json`, video, and ground-truth files are intentionally not stored in git.
Pass their external paths to the scripts.
