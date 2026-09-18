# Run a live experiment on the Jetson

This guide covers the fixed-10-FPS live profile. Current source uses `NEWEST.pt`; the older
`c_mate-2026-07-26` release and previously copied `b_mate` folders use `WITHOUT.pt`.

## Before the first run

The package expects:

- a Jetson Orin Nano with the existing camera and Arduino setup;
- Python 3 with the project dependencies already installed;
- `openpyxl` for the required Excel output;
- `NEWEST.pt` or another compatible mating-pair model;
- a writable output folder with enough space for the full video.

Check the Excel dependency once:

```bash
python3 -m pip install --user openpyxl
python3 -c "import openpyxl; print(openpyxl.__version__)"
```

The launcher repeats this check and refuses to start recording if Excel export is unavailable.

## Install the current package

Keep the previous deployment folder until the new package passes a short camera and stimulus test.

```bash
cd ~/Downloads
mv aviv_mating "aviv_mating_previous_$(date +%Y%m%d_%H%M%S)" 2>/dev/null || true
unzip -q aviv_mating.zip
cd aviv_mating
cat SOURCE_COMMIT.txt
cd models && sha256sum -c NEWEST.pt.sha256 && cd ..
```

The checksum must report `NEWEST.pt: OK`. The current package includes `models/NEWEST.pt`.
TensorRT engines are not included.

If you want TensorRT for the current model, build `NEWEST_fp16.engine` on the same Jetson that will
use it and place it beside `run_main.sh`. A TensorRT engine built on the Windows 5070 is not a
Jetson deployment engine.

## Camera behavior

`run_main.sh` requests 640 × 480 MJPEG at 10 FPS. It does not write V4L2 exposure, gain,
white-balance, or dynamic-framerate controls.

This means the launcher preserves the camera state already present on that Jetson. If a previous
program left the camera in a bright manual-exposure profile, reset or reconnect the camera before an
experiment. The launcher intentionally does not guess which low-light settings are correct for that
camera.

Reset procedure:

1. stop the detector and any camera viewer;
2. unplug the USB camera;
3. wait five seconds;
4. reconnect it to the same Jetson USB port;
5. wait for `/dev/video0` to return;
6. run the checks below before starting the stream.

Useful checks:

```bash
v4l2-ctl -d /dev/video0 --get-fmt-video
v4l2-ctl -d /dev/video0 --get-parm
v4l2-ctl -d /dev/video0 --list-ctrls-menus
```

The active format should be MJPG. The requested stream rate should report 10 FPS for this package.

## Choose an experiment in VS Code

Open `~/Downloads/aviv_mating` in VS Code. Open one of the top-level experiment `.py` files, then
click the **Run Python File** triangle.

### Simple setup

Open `simple.py` for the short protocol form. It sets:

- control trial on/off;
- vibration on/off;
- one or more vibration times in minutes;
- valid mating targets;
- optogenetics on/off;
- run-until-stopped on/off;
- an optional valid-mating stop target.

Control mode forces both stimulus systems off. Optogenetics uses the preloaded 8-minute ON and
28-minute OFF schedule unless you edit it in the live GUI.

### Base profile

Open `custom_experiment.py`. It starts the fixed-10-FPS live profile without preselecting a mating
target or stimulus protocol.

### Current six-mating protocol

Open `six_mating_vibration_optional_opto.py` and click Play. It selects `models/NEWEST.pt` through
the shared `run_main.sh` profile.

This prefills:

- `Stop after = 6`;
- a during-mating vibration at eight minutes on valid mating 6;
- after-mating vibrations on valid matings 1–5 after a 30-second delay;
- optogenetic targets on valid mating 6;
- an optogenetic schedule of eight minutes ON and 28 minutes OFF;
- optogenetics disabled until the operator explicitly selects `Yes`.

All of these values remain editable in the GUI.

### Overnight eight-minute protocol

Open `vibration_8min_into_every_mating.py` and click Play. It prefills:

- `Run until stopped = Yes`;
- one during-mating vibration at eight minutes;
- `During pulse on valid mating(s) = All`;
- after-mating vibration disabled;
- optogenetics disabled;
- three-hour video segments named `_v1.mp4`, `_v2.mp4`, and so on;
- a clean stop if the output disk falls below 5 GiB free.

Video rotation does not restart the monitor or any mating timer. Read
[`OVERNIGHT_RUN.md`](OVERNIGHT_RUN.md) before leaving the first run unattended.

### Select a model from the command line

The GUI can load any compatible `.pt` or same-device `.engine`. You may also prefill the
field:

```bash
./run_main.sh /path/to/model.pt
```

or:

```bash
FLY_MATING_MATING_MODEL=/path/to/model.pt ./run_main.sh
```

Without an explicit path, the launcher prefers:

1. `NEWEST_fp16.engine`;
2. `models/NEWEST_fp16.engine`;
3. `models/NEWEST.pt`;
4. a root-level `NEWEST.pt`;
5. legacy `WITHOUT_fp16.engine` or `WITHOUT.pt`;
6. manual selection in the GUI.

A missing preselected file produces a warning, not a fatal startup error. Choose another model with
the `...` button.

## Configure the GUI

Complete these steps before **Start Experiment**.

### 1. Load the mating model

Click `...` beside **Mating**, select a model, then click **Load**. In pair-only mode this is the
only model loaded. The preview should show magenta `P:` boxes. It should not show synthetic green fly
boxes or red fly centroids.

If a selected model cannot load, the GUI remains open and keeps the last successfully loaded model.

### 2. Start the camera

Click **Start Stream** and check that the image is exposed correctly at the chamber's intended light
level.

The FPS display uses:

```text
capture FPS / processing FPS
```

The released profile should remain near `10.0 / 10.0`.

### 3. Calibrate fly length

Click **Fly Length** and complete the on-screen measurement. Distance-based continuity rules use this
calibration, so the experiment cannot start without it.

Scale calibration is optional unless millimeter movement output is needed.

### 4. Name the experiment and choose its end condition

Use a clear experiment name because it becomes the prefix for every artifact.

- Enter a positive whole number in **Stop after** for count mode.
- Leave it blank or enter `0` for duration mode.
- In count mode, **Dur** is ignored.
- **then record** controls the trailing video after the target mating ends.

There is no fixed maximum mating target.

### 5. Configure vibration

Set **Vibrations** to:

- `Yes` for relay output;
- `No` for a control trial.

For during-mating bouts:

- **During mating at (min)** accepts one or more timepoints, such as `3` or `3,8`.
- **During pulse on valid mating(s)** accepts `All`, one number, a list, or a range.

The bout controls apply to both during- and after-mating vibration:

- **Pulses** is the number of relay pulses in a bout;
- **Pulse (ms)** is the length of each pulse in milliseconds;
- **Gaps** selects whether the relay turns off between pulses;
- **Gap between pulses (ms)** is the off-time between pulses when **Gaps** is `Yes`.

The defaults are ten 500 ms pulses with nine 500 ms gaps, for a 9.5-second bout. The gray **Bout
total** preview updates immediately. With **Gaps** set to `No`, consecutive pulses form one
continuous relay-on interval. For example, four 500 ms pulses with no gaps produce two continuous
seconds of vibration.

Examples:

```text
All
6
1,3,5
2-6
```

For after-mating bouts:

- set **After valid mating ends** to `Yes`;
- enter a non-negative delay in seconds;
- select valid mating numbers in the adjacent field.

The GUI rejects a selected mating number above a positive **Stop after** target.

`Vibrations = No` disables both during- and after-mating relay bouts. It does not disable
optogenetics or mating counting.

### 6. Configure optogenetics

Set **Optogenetics** to `Yes`, select valid mating numbers, and open **Schedule…**.

Schedule rows are state transitions measured from mating onset. For example:

```text
8 min  ON
28 min OFF
```

keeps the light on from minute 8 until minute 28. You may add alternating intervals such as:

```text
2 min ON
4 min OFF
6 min ON
9 min OFF
```

The light is also forced OFF when the selected mating ends, the session stops, or the window closes.
An enabled optogenetic session requires an open Arduino connection at startup.

### 7. Choose the output folder

Use a local or mounted folder with enough free space for the full session. Confirm that the mount is
writable before leaving the experiment unattended.

## What the live status means

- **Pair model: Box YES/no** reports current frame-level model evidence.
- **Pair check** reports progress through the eight-second persistence gate.
- **Mating active** means the event has confirmed and is being monitored for an end.
- **Matings** reports confirmed application matings.
- **Stop target X/N ended** reports valid ended matings used for count auto-stop.
- **Timeline** lists application mating onset, confirmation, end state, and duration.

The colored preview is for the operator. The monitor uses its internal detection and state data, not
pixels from the annotated GUI image.

## How mating numbers are assigned

The detector may create many temporary tracker IDs. Those IDs are not experimental mating numbers.

The program confirms a mating after persistent pair evidence and stores its onset at the first frame
of the successful evidence run. When that mating ends, it must pass:

- 240 seconds when no qualifying during-mating vibration was delivered;
- 120 seconds when a during-mating vibration was delivered after at least 120 seconds of
  credible pre-stimulus evidence;
- the lifetime pair-evidence fraction;
- the final rejoin decision.

Valid mating order is assigned from those biological event records. Stimulus selection and count
auto-stop use that order.

An event that is too short or too sparse remains in the JSON's discarded diagnostics but does not
consume a selected mating number.

## What happens at a scheduled stimulus

A vibration or optogenetic ON transition is delivered only if the selected mating has:

- a qualifying pair box on the scheduled frame; and
- at least 70% pair-box coverage in the preceding five seconds.

If the evidence is missing, the program records a skipped output. It does not wait and fire late.
This preserves the requested biological timepoint.

The five-second check looks backward from the scheduled frame. It does not add five seconds to the
requested stimulus time.

After the relay accepts a vibration:

1. the exact application mating is hard-locked for the bout plus three seconds;
2. automatic exit evidence is held during that interval;
3. a displaced returning pair may use the bounded post-stimulus radius;
4. the original onset, mating number, and delivered-output record remain attached to one event;
5. ordinary persistence and end rules resume after the lock;
6. a protected rejoin can extend the 60-second continuity window for a chained rebound.

The lock does not create or increment a mating.

## Count-based auto-stop

When the Nth valid mating reaches an observed end, the trailing timer begins. If that mating rejoins,
the timer is cancelled. It starts again after a later valid end.

The program also waits for any required after-mating relay bout before stopping. A positive mating
target disables the duration cutoff, so a long experiment does not stop at the default 90-minute
duration while waiting for its count.

`Run until stopped = Yes` disables the duration and mating-count stop modes. Only **Stop & Save**, a
window close, or a safety error ends that session.

## Stop and save

Use **Stop & Save** for a manual end. The program:

1. stops camera and inference threads;
2. ends any active relay bout;
3. forces optogenetic output OFF;
4. finalizes active and pending mating records;
5. closes video and Excel writers;
6. writes the final JSON checkpoint;
7. removes the temporary session log handler.

Avoid killing the process unless hardware safety requires it.

## Session files

Every file shares one timestamped prefix:

- `.mp4`: raw recording without GUI overlays;
- `.log`: full decision and hardware record;
- `_summary.json`: atomic session state and final result;
- `.xlsx`: event, movement, and stimulus tables.

Check `_summary.json` after each run:

- `stop_reason` should match the intended end;
- `artifacts.integrity.video_ok` should be true;
- `artifacts.integrity.excel_ok` should be true;
- `artifacts.integrity.errors` should be empty;
- each delivered stimulus should include its application mating and valid mating number.

For physical relay audits, also inspect the `.log`. It records controller starts and completions even
when an old summary schema cannot represent every historical edge case.

## Fail-safe behavior

The session does not start when:

- no mating model is loaded;
- fly length is not calibrated;
- `openpyxl` is missing;
- output settings are invalid;
- an enabled optogenetic session has no Arduino;
- a selected mating number exceeds a positive count target.

During a session:

- five seconds without camera frames stops acquisition with an error;
- rejected relay starts are recorded as skipped;
- light OFF is attempted on scheduled OFF, mating end, session stop, and window close;
- JSON is checkpointed during long unattended runs;
- video and Excel finalization results are written to artifact integrity.

## Offline checks

- Rejoin and stimulus lineage on mating91/mating93:
  [`LOGIC_REPLAY_VALIDATION.md`](LOGIC_REPLAY_VALIDATION.md)
- Optional stale-lineage A/B:
  [`PAIR_TRANSITION_EXPERIMENT.md`](PAIR_TRANSITION_EXPERIMENT.md)
- Satiety self-scoring on the 5070:
  [`SATIETY_5070_VALIDATION.md`](SATIETY_5070_VALIDATION.md)
- Safe retraining-frame extraction:
  [`SAFE_RETRAINING_HARVEST.md`](SAFE_RETRAINING_HARVEST.md)

For code-level details, see [`ARCHITECTURE.md`](ARCHITECTURE.md).
