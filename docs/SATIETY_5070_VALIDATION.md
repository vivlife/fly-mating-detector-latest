# Satiety 5070 self-validation

This test runs the pair-transition experiment profile and output gate on exactly three videos:

- `9_8min_20260720_185701_026657.mp4`
- `mating89_20260720_150730_151663.mp4`
- `26_8min_20260721_123121_771046.mp4`

The exact `26_8min` filename matters. `26_8min_20260721_122558_285982` was a failed camera
attempt with zero recorded frames and is deliberately rejected.

The protocol in `tools/satiety_5070_ground_truth.csv` was transcribed from
`satiety_8min.xlsx` and `satiety_3min.xlsx`. It implements the requested annotation rules:

- `no vibration` without an early-end qualifier means an expected vibration was missed.
- `no vibration, end early` means no vibration was expected because the mating ended first.
- `false vibration` means the marked event/output must not occur.

`9_8min` declares three true matings but supplies only one complete true interval, plus a
human-marked false-positive onset at `46:04`. The validator scores those explicit labels and reports
the other two declared matings as unscored rather than inventing ground truth.

The CSV also contains the physical vibration times recovered from each Jetson summary. The replay
uses those times only to reproduce the vibration-induced state and behavior already present in the
recorded video. It independently schedules the current program's predicted 3- or 8-minute outputs,
so historical vibrations are never counted as successful predictions.

## Run on the 5070

Place the three exact videos and the engine in `C:\Users\crick\Downloads`. From an activated
`pytorch_env` in the repository root, run:

```bat
tools\run_satiety_5070_validation.cmd "C:\Users\crick\Downloads"
```

The launcher first looks for `without_hn_5070.engine`, then
`without_hn_5070_fp32.engine`, and prints the exact selected path. To force a specific model:

```bat
tools\run_satiety_5070_validation.cmd "C:\Users\crick\Downloads" "C:\Users\crick\Downloads\without_hn_5070.engine"
```

The first run performs engine inference and writes a confidence trace. Later runs reuse the raw
detection cache only when the video identity, engine SHA-256, FPS, and inference threshold match.
Delete the output folder or add `--force-inference` to the Python command when intentionally
regenerating detections. The command prints when each full video starts and when its score is ready;
silence between those lines means the 5070 is still processing that video.

## Outputs

Results are written under `C:\Users\crick\Downloads\satiety_5070_validation`:

- `satiety_5070_validation_report.txt`: direct retrain-vs-code recommendation.
- `satiety_5070_validation_results.csv`: one auditable row per true mating, false marker, or extra
  prediction.
- `satiety_5070_validation_summary.json`: machine-readable counts and final recommendation.
- `detection_cache\`: engine detections, confidence traces, and SHA-256 manifests.

The decision rule is intentionally simple:

- Missing/false pair boxes or long detector dropouts recommend `RETRAIN_MODEL`.
- A scheduled skip explicitly reporting no live box on the active mating recommends
  `RETRAIN_MODEL`; boxes elsewhere in the frame do not count as evidence for that mating.
- A non-model output failure on an otherwise valid active mating recommends `TWEAK_CODE`.
- One app event spanning two labeled matings is diagnosed from the engine evidence in the
  human-scored separation.
- A second delivery created by splitting one true mating is counted as a false vibration rather
  than being hidden behind the first correct delivery.
- If both appear, retrain first and rerun the identical cached test before changing more logic.
