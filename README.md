# Fly mating detector

`aviv_mating` is the Jetson program for following repeated matings in a chamber with one male and
multiple females. A YOLO model detects mating pairs in video frames. The program combines those
detections over time to confirm mating events, schedule vibrations or optogenetic stimulation,
and save the session's mating history.

This repository contains the live program, `NEWEST.pt`, experiment launchers, and the tools used
to replay recordings, check scoring, and collect images for further model training.

## Start an experiment

Use a Jetson with the lab's working camera, Arduino, and Python environment. The environment needs
Jetson-compatible PyTorch and Ultralytics, along with OpenCV, NumPy, pandas, Pillow, pyserial, openpyxl,
and Tkinter. Do not replace the Jetson's CUDA or TensorRT installation immediately before a run.

For deployment-package installation and camera checks, follow
[JETSON_START_HERE.md](JETSON_START_HERE.md).

From the repository or extracted `aviv_mating` folder, launch:

```bash
python3 simple.py
```

Alternatively, open `simple.py` in VS Code and click **Run Python File**. Select the Python
interpreter configured for the Jetson. The launcher passes that interpreter to the live program.

1. Choose the control or stimulus settings in the setup window.
2. In the live GUI, load the mating model and start the camera stream.
3. Complete the fly-length calibration, then enter the experiment name and output folder.
4. Check the mating targets, vibration timing, pulse pattern, and optogenetic settings.
5. Click **Start Experiment**. End the session with **Stop & Save** and wait for saving to finish.

Control mode in `simple.py` turns off both vibration and optogenetics. To open the full GUI directly,
run `python3 custom_experiment.py`, or launch `bash run_main.sh` from the terminal.

## Experiment presets

Open a preset in VS Code and click **Run Python File**, or run it with `python3`.
Review its settings in the GUI before starting.

| Launcher | Preset |
| --- | --- |
| `simple.py` | Basic setup form for controls, vibration, optogenetics, and stopping |
| `custom_experiment.py` | Full GUI with editable protocol settings |
| `vibration_8min_into_every_mating.py` | Vibration eight minutes into every valid mating |
| `vibration_8min_into_odd_matings.py` | Vibration eight minutes into odd-numbered valid matings |
| `vibration_8min_into_even_matings.py` | Vibration eight minutes into even-numbered valid matings |
| `vibration_30s_after_first_5_then_8min_into_6th.py` | Vibration 30 seconds after matings 1-5, then eight minutes into mating 6 |
| `vibration_30s_after_each_except_8min_every_6th_overnight.py` | Repeat that six-mating pattern until manually stopped |
| `six_mating_vibration_optional_opto.py` | One six-mating block with editable optogenetics |

The named experiment presets use the shared `run_main.sh` profile through their shell wrappers.
See [CUSTOM_MATE.md](docs/CUSTOM_MATE.md) for schedule syntax and
[OVERNIGHT_RUN.md](docs/OVERNIGHT_RUN.md) for long sessions and recording rotation.

## Model and live settings

The live program uses one mating-pair detector. The included checkpoint is
[`models/NEWEST.pt`](models/NEWEST.pt); it does not require a separate fly detector.

Unless a model is explicitly selected, the launcher prefers a local `NEWEST_fp16.engine` when
present, then the included `NEWEST.pt`. TensorRT engines must be built for the target Jetson.
Windows RTX 5070 engines are not portable to the Jetson. Model history and checksums are in
[models/README.md](models/README.md).

The shared profile requests 640 x 480 MJPEG at 10 FPS. It uses an eight-second confirmation window
with 80% detection coverage and a separate end-checking process. Vibration pulse count, duration,
and gaps are editable in the GUI; the default is ten 500 ms pulses with nine 500 ms gaps
(9.5 seconds total). The launcher leaves camera exposure, gain, and white balance unchanged.

For the full confirmation, validity, and post-stimulus rules, see
[ARCHITECTURE.md](docs/ARCHITECTURE.md). Displayed detection boxes are not written into the raw
experiment video.

## Saved outputs

Each session uses one timestamped filename prefix:

- `.mp4`, or numbered `_v1.mp4`, `_v2.mp4` segments for longer recordings;
- `.log` for program and hardware messages;
- `_summary.json` for session records and periodic checkpoints;
- `.xlsx` for mating, stimulus, and movement tables.

Check `artifacts.integrity` in the summary before treating a recording as complete. Keep videos
and their matching summaries together when using the offline tools.

## Guides and offline tools

- [Jetson run guide](docs/JETSON_RUN_GUIDE.md): camera checks, GUI operation, outputs, and shutdown.
- [Architecture](docs/ARCHITECTURE.md): frame processing, mating identity, validity, and stimulus logic.
- [Custom schedules](docs/CUSTOM_MATE.md): vibration and optogenetic schedule syntax.
- [OV vibration diagnosis](docs/OV_VIBRATION_DIAGNOSIS.md): the July 28 odd/even protocol failure
  investigation and why `NEWEST.pt` was trained.
- [Dual-model overnight harvest](docs/DUAL_MODEL_OVERNIGHT_HARVEST.md): compare WITHOUT and NEWEST
  while collecting low-confidence mating frames and post-mating false-positive candidates.
- [Later eight-minute harvest](docs/SATIETY8_LATER_DUAL_HARVEST.md): process the later scored
  recordings without repeating earlier harvests.
- [Documentation index](docs/README.md): all remaining operating, validation, and investigation guides.
- [Project handoff](PROJECT_MASTER_HANDOFF.md): detailed logic, model history, and validation notes.

The live package is in `mating_detector_v7/`. Optional replay and harvesting utilities are in
`tools/`; OV investigation scripts are in `analysis/ov_vibration/`. These offline workflows
require their own recordings, ground-truth files, and, where specified, locally built models or
engines. They are not needed to start a live experiment.

## Development checks

From the repository root, use a Python environment with the test dependencies installed:

```bash
python3 -m pytest -q
python3 -m compileall -q mating_detector_v7 tools analysis/ov_vibration
```

Changes to mating confirmation, rejoining, valid-mating numbering, or stimulus timing should have
regression tests. Passing software tests does not replace a camera and hardware check on the Jetson.

## Source history

This repository combines the August 17 source with the September 3 live GUI update from
`aviv_mating`. [SOURCE_COMMIT.txt](SOURCE_COMMIT.txt) records the imported revisions.
The original repository and deployed `aviv_mating` folder are separate from this checkout.

Files removed during the repository cleanup remain available in
[Git history](https://github.com/vivlife/fly-mating-detector-latest/tree/47e3334f24737cfa57394a95e7f06ee34c39b17a).
