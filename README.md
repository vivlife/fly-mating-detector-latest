# aviv_mating

This repository contains the live Jetson program, offline replay tools, validation scripts, model
notes, and operator documentation for `aviv_mating`. The live program uses one
mating-pair model. It does not need the old `green_courtship.pt` fly model.

The source tree keeps the live program, its validation tools, and the documented OV diagnosis and
dual-model harvesting workflows. Biological discussion notes, saved analysis outputs, and separate
historical frame-labeling pipelines were removed from the current tree on September 20, 2026.
They remain recoverable in [the pre-cleanup commit](https://github.com/vivlife/fly-mating-detector-latest/tree/47e3334f24737cfa57394a95e7f06ee34c39b17a).

This repository combines the existing main branch through August 17, 2026 with the September 3
live GUI update from the `aviv_mating` deployment. Pulse count, pulse length, and between-pulse gaps
are editable in the GUI. See [`SOURCE_COMMIT.txt`](SOURCE_COMMIT.txt) for the exact source revisions
and files carried over. The original repository and local source folders were left unchanged.

## Current state

This table separates the current package from older folders that may still exist on a Jetson:

| Item | State on September 18, 2026 |
| --- | --- |
| Current code and Jetson package name | `aviv_mating` |
| Current source | August 17 main branch plus September 3 live GUI update, recorded in `SOURCE_COMMIT.txt` |
| Current source detector | [`models/NEWEST.pt`](models/README.md) |
| Earlier package names | Historical snapshots; do not use them as names for current code |
| Earlier detector | `WITHOUT.pt` |

Do not infer which code or model ran from an outer folder name.
[`PROJECT_MASTER_HANDOFF.md`](PROJECT_MASTER_HANDOFF.md) records the logic, hashes, protocols,
validation history, and remaining limits in one file.

## Start here

- [`PROJECT_MASTER_HANDOFF.md`](PROJECT_MASTER_HANDOFF.md): self-contained project transfer for a
  lab member or an LLM without source or terminal access.
- [`JETSON_START_HERE.md`](JETSON_START_HERE.md): short installation and launch checklist for the
  `aviv_mating` Jetson package.
- [`docs/JETSON_RUN_GUIDE.md`](docs/JETSON_RUN_GUIDE.md): camera checks, GUI setup, live operation,
  outputs, and shutdown.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): frame flow, mating identity, validity, and stimulus
  logic.
- [`docs/CUSTOM_MATE.md`](docs/CUSTOM_MATE.md): vibration and optogenetic schedule syntax.
- [`docs/OV_VIBRATION_DIAGNOSIS.md`](docs/OV_VIBRATION_DIAGNOSIS.md): the July 28 odd/even protocol
  failure analysis and the reason `NEWEST.pt` was trained.
- [`docs/DUAL_MODEL_OVERNIGHT_HARVEST.md`](docs/DUAL_MODEL_OVERNIGHT_HARVEST.md): compare WITHOUT and
  NEWEST while mining low-confidence matings and post-mating false positives from segmented runs.
- [`docs/SATIETY8_LATER_DUAL_HARVEST.md`](docs/SATIETY8_LATER_DUAL_HARVEST.md): run the later scored
  eight-minute recordings through both 5070 models without repeating earlier harvests.
- [`docs/README.md`](docs/README.md): index of the remaining guides and investigations.

## Repository layout

| Path | Contents |
| --- | --- |
| `mating_detector_v7/` | Live GUI, camera and hardware control, model inference, mating state machine, output writers, offline runner, and tests |
| `docs/` | Operator guides, architecture notes, incident reviews, and validation procedures |
| `analysis/` | Reproducible investigations that are not part of the live process |
| `models/` | Current checkpoint, checksum, and model lineage notes |
| `tools/` | Replay, validation, comparison, and frame-harvesting utilities |
| `simple.py` | Small setup window for control status, vibration timing/targets, optogenetics, and manual-stop mode |
| `custom_experiment.py` | VS Code Play launcher for a fully editable GUI session |
| `vibration_30s_after_first_5_then_8min_into_6th.py` | VS Code Play launcher for one six-mating block |
| `vibration_30s_after_each_except_8min_every_6th_overnight.py` | VS Code Play launcher that repeats six-mating blocks until manual stop |
| `vibration_8min_into_odd_matings.py` / `vibration_8min_into_even_matings.py` | VS Code Play launchers for alternating valid matings |
| `vibration_8min_into_every_mating.py` | VS Code Play launcher for every valid mating |
| `six_mating_vibration_optional_opto.py` | VS Code Play launcher for one six-mating block with editable optogenetics |
| `run_main.sh` | Base fixed-10-FPS Jetson profile |

The Python files are the operator-facing launchers. Each one calls the shell profile with the same
descriptive name and reuses the interpreter selected in VS Code.

## Run from VS Code

Open the `aviv_mating` folder in VS Code:

1. open `simple.py` for a basic setup form, or open the named `.py` preset;
2. click the **Run Python File** triangle in the upper-right corner;
3. complete the camera, calibration, name, and output-folder fields in the GUI.

The wrapper uses the same fixed-10-FPS pair-only profile as a terminal launch. The current source
launcher selects `models/NEWEST.pt` by default.

## Live defaults

`run_main.sh` selects the tested live profile:

- 640 × 480 MJPEG capture at a fixed 10 FPS;
- pair-only inference with one `.pt` or same-Jetson `.engine`;
- pair confidence and sustain confidence of 0.35;
- eight seconds of persistence, 80% required coverage, and a 0.6-second bridge for brief gaps;
- 50-second rolling end window with a 70% pair-coverage requirement;
- 240-second normal validity floor;
- 120-second stimulated floor only after a qualifying during-mating vibration;
- GUI-editable pulse count, pulse length, and optional gaps, defaulting to ten 500 ms pulses with
  nine 500 ms gaps (9.5 seconds total);
- current-frame evidence plus 70% of the previous five seconds before a scheduled live stimulus;
- no launcher-written exposure, gain, white-balance, or dynamic-framerate controls.

All biological windows are configured in seconds and converted using the session FPS. Colored GUI
boxes are a display of current evidence; they are not a separate classifier and are not written into
the raw experiment video.

## Quick Jetson launch

For the current `aviv_mating` bundle, open the folder in VS Code and click Play on `simple.py` or a
named experiment file. Open `custom_experiment.py` when you want every field exposed in the full
GUI. Older `b_mate` and `c_mate` folders remain historical deployments and should not be mixed with
this package.

The GUI accepts a compatible `.pt` or TensorRT `.engine`. A Jetson engine must be built on
the target Jetson; a Windows RTX 5070 engine is not portable to it.

## Session outputs

Each session uses one timestamped prefix:

- `.mp4`, or `_v1.mp4`, `_v2.mp4`, and so on for segmented recording;
- `.log` for decisions and hardware messages;
- `_summary.json` for atomic checkpoints and the final machine-readable record;
- `.xlsx` for mating, stimulus, and movement tables.

The JSON is created before recording and checkpointed during the session. Check
`artifacts.integrity` before treating a run as complete.

## Validate changes

From the repository root:

```bash
python3 -m pytest -q
python3 -m compileall -q mating_detector_v7 tools analysis/ov_vibration
```

Any change to confirmation order, rejoin bounds, validity, valid-mating numbering, or stimulus
bookkeeping needs a regression test that describes the biological scenario. Internal tracker IDs
must never be used as experimental mating numbers.
