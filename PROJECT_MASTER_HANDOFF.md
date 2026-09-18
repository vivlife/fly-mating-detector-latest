# aviv_mating: standalone handoff for an LLM without tools

Updated September 3, 2026.

## Read this first

This file is meant to be uploaded by itself to a chat application. Assume the LLM reading it cannot
open GitHub, browse a source tree, run a terminal, inspect neighboring documents, or execute tests.
Everything needed to understand the present experiment logic is therefore written here.

The September 3 local customization adds GUI fields for vibration pulse count, pulse length, gaps
on/off, and gap length. The selected pattern applies to every vibration bout in the session and is
saved in the session summary JSON. This repository also retains the later main-branch tools and
documentation. `SOURCE_COMMIT.txt` records both source revisions and the copied live-update files.

The current name of the project and Jetson deployment is **`aviv_mating`**. Older names such as
`b_mate`, `c_mate`, `custom_mate`, and the maintainer's local source-folder name refer to historical
snapshots or physical folders. They are not names for the current program. The internal Python
package is still called `mating_detector_v7`; that legacy import name was kept to avoid breaking
tested code and does not change the project name.

This document explains:

- how a camera frame becomes pair-model evidence, an application mating, a valid mating number,
  and a stimulus decision;
- why model boxes, tracker event IDs, confirmed events, and valid mating order are different;
- the exact active thresholds and timing rules;
- how vibration and optogenetic schedules work;
- how the program handles detector dropouts during and after a stimulus;
- what each GUI counter and status means;
- which one-click launcher represents each current protocol;
- how raw video, logs, JSON, and Excel output are written;
- what failed in earlier live experiments and why the present rules were chosen;
- the model lineage ending in `NEWEST.pt`;
- what has been tested, what remains uncertain, and what evidence is needed to diagnose a new run.

This file is enough to reason about the design. It is not a substitute for source code when making
an exact patch, and it is not evidence that an LLM actually ran a command.

## Rules for an LLM using this handoff

The reader must follow these rules:

1. Treat this file as the only project context unless the user attaches more evidence.
2. Never claim to have opened the repository, inspected the Jetson, run tests, watched a video, or
   verified a commit unless the user supplied that output in the current conversation.
3. Use the name `aviv_mating` for the current code. Use an older name only when discussing a
   historical run that actually used that older package.
4. When diagnosing a session, ask for the `.log` and `_summary.json` together. Ask for the `.xlsx`,
   relevant MP4 segment, hand-scored starts and ends, and physical stimulus observations when they
   matter.
5. Separate four possible failure layers: model evidence, event/state logic, hardware output, and
   artifact saving. Do not call every error a model problem.
6. Never use a tracker event ID, raw confirmation count, or vibration count as the biological
   mating number. Protocols use valid mating order.
7. Preserve retrospective onset, one application identity per biological mating, valid-order
   assignment, delivered-stimulus history, and fail-safe output shutdown in any proposed change.
8. Do not recommend a late retry for a missed scheduled stimulus without saying that it changes the
   experiment. The current rule is exact-time evaluation followed by an auditable skip.
9. Change one layer at a time. A model comparison must hold logic constant; a logic comparison must
   reuse the same detections; a hardware diagnosis must not be inferred from model boxes.
10. Label a proposed implementation as pseudocode or a patch plan unless the actual source files
    have been attached.

The user accepts that a small fraction of ambiguous sessions may remain unusable. The goal is not
to force every noisy box into a count. The goal is predictable behavior on the common live path and
enough saved evidence to explain failures.

## Identity of the system described here

```text
Project and deployment name:  aviv_mating
Hardware target:              NVIDIA Jetson Orin Nano
Camera profile:               USB V4L2, 640 × 480 MJPEG, fixed 10 FPS
Detector design:              one mating-pair model; no individual-fly model
Current model:                models/NEWEST.pt
NEWEST.pt SHA-256:            54737e4acf9250fca1280053dfecab521084a6c8e8edb146a8abbd4faed1b317
Known runtime snapshot:       0c547905e1436da2373ee9b2dc4bdf47272d409a
Snapshot date:                July 30, 2026
```

The runtime snapshot above is the code behavior reviewed for this handoff. A later
documentation-only commit may contain this file without changing the runtime. A deployed package
contains `SOURCE_COMMIT.txt` and a checksum manifest; when a real run is being diagnosed, the
package marker supplied by the operator is more authoritative than a folder name or this date.

The cross-device `aviv_mating.zip` contains the Python runtime, launchers, documentation, and
`models/NEWEST.pt`. It deliberately does not contain a TensorRT engine. A Jetson engine must be
built on the target Jetson and normally named `NEWEST_fp16.engine`. A Windows RTX 5070 engine is
not portable to the Jetson.

## Current model state

| Model | Meaning | Present role |
| --- | --- | --- |
| `NEWEST.pt` | July 28 fine-tune targeting long mid-mating detector blind gaps | Current default |
| `WITHOUT.pt` | Earlier model selected after a hard-negative ablation | Historical comparison and older deployments |
| `UPDATED.pt` | Earlier accumulated checkpoint and parent of the successful fine-tune | Training lineage, not live default |
| `NEWEST_fp16.engine` | Optional TensorRT build made on one specific Jetson | Used only after same-device parity checks |

Model discovery prefers `NEWEST_fp16.engine` when the file exists in the expected deployment
location, then `NEWEST.pt`, then legacy `WITHOUT` fallbacks. The GUI can instead select any
compatible `.pt` file or a TensorRT `.engine` built for that device. A missing preselected model
produces a warning but does not prevent the GUI from opening.

Replacing a file on one Jetson does not update any other Jetson. A model filename alone also does
not establish identity; use its SHA-256 when comparing runs.

## Development history that explains the present design

The following is a behavior history, not an instruction for the LLM to inspect version control.

| Date | Change and reason |
| --- | --- |
| July 25 | Added three-hour video segmentation, a free-space stop, and auditable optogenetic shutdown |
| July 26 | Separated the normal 240-second validity floor from a conditional 120-second floor after a qualifying during-mating vibration |
| July 26 | Replaced misleading raw event numbering in the GUI with valid-mating progress |
| July 26 | Added the six-mating, repeating six-mating, and odd/even eight-minute protocols |
| July 28 | Diagnosed long pair-model blind gaps that split one real mating and shifted later protocol order |
| July 28 | Added `NEWEST.pt`, trained on reviewed frames from those blind gaps rather than lengthening every rejoin window |
| July 30 | Added descriptive VS Code Play launchers and the short `simple.py` protocol form |
| July 30 | Renamed the current deployment `aviv_mating` and added source/model manifests |
| July 30 | Added segmented dual-model harvesting and bounded ground-truth processing |
| July 30 | Fixed the Windows dual-harvest launcher so double-click errors remain visible and paths resolve from the script directory |
| September 3 | Added GUI-adjustable vibration pulse count, pulse length, gaps on/off, gap length, and a total-duration preview |

Historical packages using older names remain useful only as records of what ran. They must not be
treated as alternate current programs.

## Internal file map

The LLM cannot open these files from this document. The map is included so it can understand
ownership, ask a human for the right file when an exact patch is needed, and avoid putting logic in
the wrong layer. The deployed folder is named `aviv_mating`.

```text
aviv_mating/
├── README.md
├── PROJECT_MASTER_HANDOFF.md
├── JETSON_START_HERE.md
├── experiment_launcher.py
├── simple.py
├── custom_experiment.py
├── vibration_30s_after_first_5_then_8min_into_6th.py
├── vibration_30s_after_each_except_8min_every_6th_overnight.py
├── vibration_8min_into_odd_matings.py
├── vibration_8min_into_even_matings.py
├── vibration_8min_into_every_mating.py
├── six_mating_vibration_optional_opto.py
├── .vscode/
│   └── launch.json
├── run_main.sh
├── vibration_30s_after_first_5_then_8min_into_6th.sh
├── vibration_30s_after_each_except_8min_every_6th_overnight.sh
├── vibration_8min_into_odd_matings.sh
├── vibration_8min_into_even_matings.sh
├── vibration_8min_into_every_mating.sh
├── six_mating_vibration_optional_opto.sh
├── run_pair_transition_experiment.sh
├── mating_detector_v7/
│   ├── config.py
│   ├── detection.py
│   ├── tracking.py
│   ├── confirmation.py
│   ├── monitor.py
│   ├── hardware.py
│   ├── gui.py
│   ├── experiment.py
│   ├── offline_runner.py
│   ├── visualize.py
│   ├── harvester.py
│   ├── main.py
│   └── tests/
├── docs/
│   ├── README.md
│   ├── ARCHITECTURE.md
│   ├── JETSON_RUN_GUIDE.md
│   ├── CUSTOM_MATE.md
│   └── incident and validation notes
├── analysis/
│   ├── README.md
│   └── ov_vibration/
├── models/
│   ├── README.md
│   └── NEWEST.pt
└── tools/
    ├── replay and validation programs
    ├── frame harvesters
    └── protocol and ground-truth CSV files
```

The root launchers were deliberately left at the root. Deployment bundles call them by relative
path, and existing Jetson instructions assume that layout.

Large videos, session artifacts, training datasets, TensorRT engines, and most historical
checkpoints are external experimental data. They may be on the Lexar drive, a Jetson, or the
Windows RTX 5070 and are not implied to be available to the chat LLM.

## What the experiment is measuring

The learned model answers one visual question:

> Does this frame contain a box that resembles a mating pair?

The rest of the program turns that noisy per-frame evidence into experimental state:

- whether a candidate persisted long enough to confirm;
- the retrospective onset of that mating;
- whether a changed tracker ID is still the same biological mating;
- whether the mating ended or the model only blinked;
- whether the ended event is valid enough to consume a protocol number;
- whether a vibration or light command is allowed at its scheduled frame;
- when a count-controlled experiment should stop.

The pair model does not identify individual flies. The state machine therefore uses time, pair-box
coverage, calibrated distance, event history, and stimulus state. Some cases remain inherently
ambiguous.

## Terms that must not be mixed

### Pair box

A bounding box from the mating-pair detector. It is evidence. One frame with a box is not a mating.

### Strong pair box

A box at or above `MATING_PAIR_CONF`. It may start and confirm a candidate.

### Sustain pair box

A box at or above `MATING_PAIR_SUSTAIN_CONF`. It may keep an existing event alive but cannot start
or confirm a candidate by itself. The current launcher sets the strong and sustain thresholds to
the same value, 0.35.

### Tracker event

A short-lived object in `tracking.py`. Its string `event_id` belongs to box association, not to the
experiment. One biological mating can pass through several tracker event IDs.

### Application mating

A `MatingEvent` from `experiment.py`. This object owns the biological onset, confirmation, end,
lineage, pair evidence, movement, and stimulus records written to JSON and Excel.

### Confirmed mating count

The number of application matings that passed the persistence gate. Some may still be active or
later fail final validity.

### Valid mating order

The chronological order of ended application matings that pass duration and pair-evidence rules.
Stimulus selection and count-based stopping use this order.

### Provisional valid number

While one mating is active, its protocol position is:

```text
number of valid ended matings + 1
```

The program must schedule live stimuli before the event ends, so this number is necessarily
provisional. The final validity filters cannot be known in advance.

### Observed end

The time at which the monitor accepted enough evidence that pair continuity ended. The application
mating may still rejoin.

### Finalized end

The end after the rejoin window closes or another finalization path runs. Final validity and
after-mating scheduling are resolved through this path.

## End-to-end frame flow

### 1. Camera capture

`hardware.CameraHandler` opens the camera. It tries:

1. hardware MJPEG GStreamer;
2. software MJPEG GStreamer;
3. OpenCV V4L2;
4. the default OpenCV backend.

The active launcher requests:

```text
640 × 480
MJPG
10 FPS
camera index 0
```

`run_main.sh` explicitly disables Auto-FPS and does not send V4L2 exposure, gain, white-balance, or
dynamic-framerate settings. The camera keeps the state established by its driver, a reconnect, or
an earlier program.

This choice was made after manual exposure changes raised capture speed but made the low-lux
optogenetic view unusable. The current live profile favors the known 10 FPS low-light behavior.

### 2. Capture and inference threads

`hardware.ThreadedFrameProcessor` keeps camera reads and model inference off the Tk GUI thread.

The queues keep the newest frame. If processing falls behind, the program drops stale work instead
of building a several-second inference backlog. Session times are based on the processed stream,
and processor statistics are written to the summary.

### 3. Model inference

`detection.YOLODetector` loads a model through Ultralytics. The live GUI intentionally advertises:

- `.pt`;
- `.engine`.

The loader does not decide compatibility from the filename; it passes the selected file to
Ultralytics. However, the operator file picker is limited to `.pt` and `.engine` because those are
the live formats that have been exercised in this project. Some offline tools can also accept an
ONNX path, but ONNX is not part of the normal Jetson launch procedure.

An `.engine` is tied to the hardware and TensorRT/CUDA software where it was built. A Windows RTX
5070 engine cannot be copied to the Jetson. Build the Jetson engine on the target Jetson and compare
it against the source `.pt` on a representative recording.

In pair-only mode, the individual-fly model is not loaded. The compatibility variable
`DEFAULT_FLY_MODEL_PATH` still exists for the older two-model path, but `run_main.sh` sets
`FLY_MATING_PAIR_ONLY=1`.

### 4. Pair-box association

`tracking.PairBoxTracker` associates pair boxes over adjacent frames.

`detection.synthetic_pair_from_boxes()` creates two placeholder detections inside each pair box so
the older monitor interface can still receive two members. These placeholders are not predictions
from `green_courtship.pt`.

The GUI suppresses the old green individual-fly overlays in pair-only mode. Magenta pair boxes are
the learned visual signal.

### 5. Shared tracker

`tracking.MotionAwareArenaTracker` owns current frame-level event identities and geometry. It does
not decide that a mating exists.

This split is intentional. Tracking IDs can change when a box drops out or moves. Application
mating identity must survive a safe tracker change.

### 6. Persistence confirmation

`confirmation.PersistenceGate` stores candidate pair presence over time.

The active launcher uses:

| Setting | Value |
| --- | ---: |
| Window | 8 seconds |
| Minimum observed time | 8 seconds |
| Required presence | 80% |
| Bridged gap | 0.6 seconds |

At 10 FPS, these values become frame counts internally. The time values do not change if a
different session FPS is used.

A short false box cannot confirm. A brief detector blink does not erase the full candidate history.

### 7. Monitor update order

`monitor.V7MatingMonitor.update()` applies decisions in this order:

1. normalize frame time;
2. filter current detections;
3. update tracker events;
4. update persistence and optional co-motion evidence;
5. record candidate-to-mating lineage relationships;
6. attempt pending mating rejoins;
7. confirm eligible candidates;
8. anchor confirmed events and record movement and pair evidence;
9. evaluate exits for active matings;
10. resolve pending ends;
11. retain separation evidence needed by overlap logic;
12. expose the next due stimulus decision.

Rejoin runs before new confirmation. This ordering gives a returning box the first chance to resume
the old application mating instead of creating a duplicate.

## Mating confirmation and onset accuracy

When the persistence gate succeeds, the monitor promotes the tracker candidate and creates an
application `MatingEvent`.

The exported mating start is backdated to the beginning of the successful persistence run. The
program stores both:

```text
start_time_s / start_frame     inferred biological onset
confirm_time_s / confirm_frame moment the eight-second gate succeeded
```

The GUI timeline, JSON, Excel, duration, and during-mating schedule use the retrospective onset.
They do not use the later confirmation time as the mating start.

This is the most accurate onset the program can recover from its evidence. It cannot recover a start
before the first accepted pair-box run.

## Duplicate prevention before confirmation

The one-male arena should not contain two simultaneous biological matings. Before creating a new
application mating, the monitor:

- suppresses a candidate born during an active confirmed mating;
- folds a nearby unseparated confirmation into the active mating;
- keeps candidate lineage information when a replacement tracker coexists with the active tracker.

These checks use application state and location. They do not assume tracker IDs are biological
identities.

## Application mating identity

Each application mating keeps:

- `event_id`, the application ID;
- `lineage_id`, used to block duplicate scheduled delivery across tracker changes;
- `tracker_event_history`, the tracker IDs attached over its lifetime;
- a centroid history;
- pair-evidence counters;
- scheduled and delivered stimulus records.

`monitor._resume_mating()` attaches a credible replacement tracker to the existing application
object. A resume preserves:

- the original onset;
- confirmation time;
- application event ID;
- valid protocol position;
- delivered vibration records;
- optogenetic ownership;
- movement and evidence history.

Changing a tracker ID must not create a new biological mating by itself.

## How a mating ends

The active pair-only launcher uses a rolling coverage rule:

```text
window:      50 seconds
end if:      nearby pair-box coverage falls below 70%
```

This is more tolerant than ending on one missing frame. When the rule fires:

1. the monitor records the observed end;
2. the application mating moves to `_pending_end`;
3. its onset, lineage, centroid, evidence, and stimulus history stay intact;
4. the monitor waits for a bounded rejoin;
5. if no valid rejoin occurs, `_finalize_mating()` sets the final status and validity metadata.

The active launcher sets the ordinary rejoin window to 18 seconds.

## Rejoin and reacquisition

Different continuity cases use different distance bounds:

| Case | Current live bound |
| --- | --- |
| Ordinary pending rejoin | 2.5 calibrated fly lengths |
| Candidate beginning within 3 seconds of observed end | 8 fly lengths |
| Active pair-only reacquisition | 3 fly lengths |
| Same-mating candidate relationship | 6 fly lengths |
| Temporary post-stimulus reacquisition | 20 fly lengths |

The short-gap rule is disabled by positive separation evidence. The wide 20-fly-length bound exists
only for the stimulated mating during its continuity window.

The optional persistent separate-pair transition handoff is implemented but disabled in
`run_main.sh`. It is available only through `run_pair_transition_experiment.sh`.

## Vibration continuity protection

Earlier live runs showed one mating being split immediately after vibration. The relay could move
the flies, disrupt the pair box, or displace it farther than the ordinary rejoin radius.

The current protection has three parts.

### Hard lock during the physical bout

As soon as the relay accepts a bout, the monitor locks that exact application mating for:

```text
planned relay bout duration + 3 seconds
```

With ten 500 ms pulses and nine 500 ms pauses:

```text
10 × 0.5 s + 9 × 0.5 s = 9.5 s physical bout
9.5 s + 3 s = about 12.5 s initial protection
```

The GUI follows actual actuator progress and replaces the provisional deadline with actual
completion plus three seconds.

While hard-locked:

- pair-loss exits are held;
- missing stimulus-corrupted frames do not lower lifetime pair-evidence validity;
- the existing application mating remains the stimulus owner;
- a returning box can use the temporary post-stimulus bound.

### Post-stimulus continuity

After the hard lock, a 60-second continuity window permits the stimulated mating to use the bounded
20-fly-length reacquisition rule.

This is not a 60-second detector ignore. Normal evidence processing resumes. The window only changes
which returning box may reattach to the same application mating.

### Chained rebound

If the mating resumes during post-stimulus continuity and drops out again, a protected resume can
re-arm the window. This covers:

```text
stimulus -> dropout -> resume -> dropout -> resume
```

The protection remains bounded in time and space.

## Final validity and true mating count

A confirmed event does not consume a final protocol number until it ends and passes validity.

The active launcher requires:

```text
lifetime pair evidence fraction >= 70%
```

It also applies a duration floor.

### Ordinary event

An unstimulated event must last at least 240 seconds.

### Qualifying during-mating vibration

A mating with a delivered during-mating vibration may use the 120-second floor only when the
delivery record proves all of the following:

- the vibration was scheduled from mating onset, not after mating end;
- at least 120 seconds elapsed before delivery;
- the current frame had live pair evidence;
- cumulative pair evidence at delivery was at least 70%;
- the relay delivery was recorded as successful.

A post-mating vibration never lowers the duration floor.

This policy addresses two live failures:

- a real stimulated mating can end early because the vibration disrupts it;
- a short false detector event must not count merely because a pulse was attempted.

Events below their applicable duration or evidence floor remain in discarded diagnostics. They do
not advance valid mating order.

## What the GUI counter means

The live status separates:

- immediate confirmations;
- valid ended matings;
- the current provisional valid number.

For example:

```text
5 ended | current #6
```

This is the protocol state. The old raw application event serial could reach numbers such as 225
because it included discarded detector events. That raw serial is no longer presented as the
experimental count.

## Valid-mating schedule selection

During-mating vibration, after-mating vibration, and optogenetics use the same selection grammar.

Accepted forms include:

```text
All
*
6
1,3,5
2-6
1,3-5,8
Every 6
All except every 6
```

`Every 6` selects 6, 12, 18, and so on. `All except every 6` selects every other valid number.

When a positive `Stop after` target is used, explicit selected numbers above the target are rejected
before recording starts.

## During-mating vibration

The operator enters one or more timepoints in minutes from retrospective mating onset.

At the first processed frame at or after a due time, the monitor requires:

- the active mating's provisional valid number is selected;
- the mating still has an active tracker event;
- pair evidence exists on the current frame;
- pair coverage is at least 70% over the trailing five seconds.

The five-second history is not an added wait. At minute 8, for example, the decision examines the
current frame and frames from roughly 7:55 through 8:00.

The scheduled decision happens once:

- if the gate passes and the controller accepts the command, delivery is recorded;
- if evidence fails, the timepoint is marked skipped;
- a skipped timepoint does not fire late when a box returns;
- a lineage/timepoint guard blocks duplicate delivery after tracker reassociation.

The no-late-fire rule preserves experimental timing. It also means a detector failure exactly at
the scheduled frame can forfeit that stimulus.

## After-mating vibration

An after-mating delay is measured from the observed end of a finalized valid mating.

The GUI registers one auditable post-mating record for each newly finalized valid mating. The
selection is based on final valid order, not application event ID.

The single six-mating protocol uses:

```text
valid matings 1-5: vibration 30 seconds after each observed end
valid mating 6:   no after-mating vibration
```

If automatic stop is armed, the program waits for a required post-mating bout rather than closing
the session before it can run.

## Relay behavior

`hardware.PunishmentController` is a nonblocking pulse state machine. The GUI continues to process
frames while it alternates relay ON and OFF.

The active launcher prefills:

```text
pulse: 500 ms
pause: 500 ms
default pulses per bout: 10
```

**Pulses**, **Pulse (ms)**, **Gaps**, and **Gap between pulses (ms)** remain editable until the
session starts. The same selected pattern is then used for every during- and after-mating vibration
bout. When **Gaps** is `No`, the controller keeps the relay on across logical pulse boundaries; ten
500 ms pulses therefore become one continuous five-second interval. The GUI shows the planned bout
total, and the session log and summary record the chosen settings.

The relay uses the existing Arduino serial connection. If output is disabled for a control trial,
mating counting and optogenetics can continue.

## Optogenetics

Optogenetics is independent from vibration. It has:

- a Yes/No session control;
- a valid-mating selection;
- an ordered schedule of mating-relative ON and OFF transitions;
- a live light-status label;
- an event audit in JSON.

Example:

```text
selected valid mating: 6
schedule: 8:on,28:off
```

This turns the light on at eight minutes into valid mating 6 and off at 28 minutes, unless the
mating ends first.

### ON transition

ON is time-critical and uses the same current-frame plus trailing-five-second evidence gate as
during-mating vibration. It is applied or skipped once.

### OFF transition

OFF is a fail-safe action. It is not blocked by the evidence gate. The program attempts OFF:

- at the configured transition;
- when the illuminated mating ends;
- when the session stops;
- when the GUI closes;
- after an error following a successful ON;
- at the start of a new optogenetic session to clear stale hardware state.

Failed OFF writes are logged and audited rather than hidden.

### Serial commands

The retained Arduino protocol is:

```text
b'3' -> light ON on pin 9
b'2' -> light OFF on pin 9
```

A successful Python serial write proves only that the operating system accepted the byte. It does
not prove that the Arduino, pin, or light changed physically. The first use of an optogenetic
protocol still needs a direct hardware observation.

### Optogenetic safety default

Optogenetics defaults to `No`. A copied launcher must not energize the light without an explicit
operator choice.

## Automatic stop and manual-stop sessions

### Count mode

`Stop after = N`, for any positive whole number, enables count mode.

- The duration cutoff is disabled.
- The program watches valid ended count, not confirmed count or relay count.
- When valid mating N ends, the trailing timer starts.
- If that mating rejoins, the deadline is cancelled.
- Required post-mating output is allowed to finish.
- The session stops after the configured tail, currently 60 seconds.

### Duration mode

Blank or zero `Stop after` uses the duration field.

### Run until stopped

When `Run until stopped = Yes`, both count and duration auto-stop are disabled. The operator must use
**Stop & Save**.

## Recording and crash containment

`experiment.VideoRecorder` writes raw square camera frames. GUI overlays are not embedded.

For overnight profiles:

```text
segment length: 3 hours
free-space reserve: 5 GiB
disk check: every 60 seconds
```

Segments are named:

```text
prefix_v1.mp4
prefix_v2.mp4
prefix_v3.mp4
...
```

Only the video writer rotates. The monitor, application mating identities, valid count, timers,
relay schedules, optogenetic schedule, JSON, log, and Excel session continue without resetting.

If the final segment is damaged by a crash, earlier finalized segments should remain usable.

The 5 GiB guard is a clean-stop threshold, not a reservation. If free space drops below it, the
program stops the session so OpenCV and the data writers can finalize.

## Session artifacts

All files share one timestamped prefix.

### Video

```text
prefix.mp4
```

or numbered segments for a rotated run. The frames are raw, without GUI annotations.

### Reasoning log

```text
prefix.log
```

This is the direct chronological record for:

- confirmations and retrospective onsets;
- observed ends and rejoin decisions;
- finalization and validity;
- scheduled, skipped, blocked, and delivered stimuli;
- relay start and completion;
- optogenetic writes and fail-safe OFF attempts;
- camera, recorder, and output errors;
- stop reason.

For an old hardware audit, the log is the best record of whether the controller was commanded.

### Summary JSON

```text
prefix_summary.json
```

The GUI creates it before recording, checkpoints it after decisions and every 30 seconds, and writes
it atomically through a temporary file plus rename.

The summary contains:

- session configuration and GUI values;
- assumed and measured FPS;
- processor statistics;
- active, pending, completed, and discarded events;
- retrospective onset and confirmation timing;
- lineages and tracker history;
- pair-evidence coverage;
- validity flags and effective duration floor;
- during- and after-mating punishment records;
- optogenetic transition audit;
- video segment manifest;
- stop reason;
- artifact integrity.

Important mating fields include:

```text
event_id
lineage_id
tracker_event_history
status
start_time_s
start_frame
confirm_time_s
confirm_frame
end_time_s
duration_s
effective_min_valid_duration_s
pair_evidence_fraction
below_min_duration
below_min_pair_evidence
punishments
```

### Excel workbook

```text
prefix.xlsx
```

`experiment.ExcelDataLogger` writes summary, mating, punishment, movement-bin, and post-punishment
data. `openpyxl` is required. The launcher checks for it before opening the experiment.

### Integrity check

Inspect:

```text
artifacts.integrity
```

A session with a recorder or spreadsheet error is incomplete even if the other files exist.

## GUI responsibilities

`gui.MainApplication` coordinates the session. It:

- validates model, camera, calibration, output path, stop settings, and stimulus schedules;
- freezes the chosen settings for that session;
- creates the JSON before recording;
- starts the threaded processor;
- calls the monitor once per processed frame;
- services relay and light state machines;
- writes raw video;
- rotates video segments;
- updates the operator preview and timeline;
- checkpoints JSON;
- finalizes the monitor and every artifact on manual stop, automatic stop, error, or window close.

The GUI display is not a second source of logic. It visualizes model output and monitor state.

## Operator workflow on a Jetson

### Install or replace the deployment

1. Copy `aviv_mating.zip` into the Jetson's `~/Downloads` directory.
2. Keep the previous folder until the replacement passes a dry run.
3. Run:

```bash
cd ~/Downloads
mv aviv_mating "aviv_mating_previous_$(date +%Y%m%d_%H%M%S)" 2>/dev/null || true
unzip -q aviv_mating.zip
cd aviv_mating
cat SOURCE_COMMIT.txt
cd models
sha256sum -c NEWEST.pt.sha256
cd ..
python3 -c "import cv2, openpyxl, serial, tkinter; from ultralytics import YOLO; print('Python dependencies OK')"
```

The checksum must say `NEWEST.pt: OK`. If only `openpyxl` is missing, install it with
`python3 -m pip install --user openpyxl`. Do not replace the Jetson's PyTorch, CUDA, TensorRT, or
Ultralytics installation immediately before an experiment.

### Reset or inspect the camera

The launcher does not write exposure, gain, white balance, or dynamic-framerate controls. If a
previous high-FPS program left the image dark or overexposed:

1. stop the detector and any camera viewer;
2. unplug the USB camera;
3. wait five seconds;
4. reconnect it directly to the same Jetson USB port;
5. wait for `/dev/video0` to return;
6. inspect the format, rate, and controls:

Useful camera checks:

```bash
v4l2-ctl -d /dev/video0 --get-fmt-video
v4l2-ctl -d /dev/video0 --get-parm
v4l2-ctl -d /dev/video0 --list-ctrls-menus
```

The active format should be MJPG. The live launcher requests 10 FPS. If `/dev/video0` did not
return, run `ls -l /dev/video*` and use the device number that did.

### Start from VS Code

1. Run `code ~/Downloads/aviv_mating`, or open that folder from VS Code.
2. Open `simple.py` for the short setup form, `custom_experiment.py` for every live GUI field, or
   one of the descriptively named protocol files.
3. Click **Run Python File** in the upper-right corner. The Python wrapper invokes Bash itself, so
   no `chmod` command is required.
4. Confirm the model path. `run_main.sh` accepts any compatible `.pt` or same-Jetson `.engine` and
   leaves the GUI open when a preselected file is missing.
5. Click **Load**.
6. Click **Start Stream** and confirm that the image is visible and the display is near
   `10.0 / 10.0`.
7. Calibrate **Fly Length**. The experiment cannot start without this distance scale.
8. Enter a clear experiment name and choose a writable output folder.
9. Confirm `Stop after` or `Run until stopped`.
10. Confirm vibration Yes/No, valid-mating selection, timepoint, pulse count, pulse length, and gap
    settings. Check the displayed bout total.
11. Confirm after-mating vibration Yes/No, valid-mating selection, and delay.
12. Confirm optogenetics Yes/No, valid-mating selection, and ON/OFF schedule.
13. Click **Start Experiment**.
14. Watch the first real confirmation and, when applicable, the first physical hardware output.
15. End a manual session with **Stop & Save** and wait for the final save message.
16. Check the `.log`, `_summary.json`, `.xlsx`, and every video segment before moving or unplugging
    the output drive.

## Launchers and exact protocols

### VS Code Play launchers

Open the Python file whose name matches the experiment and click **Run Python File**. The wrappers
call their shell profiles through `experiment_launcher.py` and pass the interpreter selected in
VS Code through `FLY_MATING_PYTHON`.

`simple.py` first opens a short protocol form. Control mode forces vibration and optogenetics off;
otherwise it prefills vibration status, minute(s), valid mating selection, optogenetics, manual-stop
mode, and the optional valid-mating stop target. It then opens the same live GUI and runtime used by
the other launchers.

The short form maps directly to environment defaults:

| Simple field | Runtime effect |
| --- | --- |
| `Control trial` | Forces vibration and optogenetics off |
| `Vibration` | Sets the full GUI's vibration Yes/No field |
| `Vibration minute(s)` | Sets one or more during-mating times, such as `3` or `3,8` |
| `On valid mating(s)` | Accepts `All`, `6`, `1,3,5`, `2-6`, `Every 6`, or `All except every 6` |
| `Optogenetics` | Enables the same selected matings with a default `8:on,28:off` schedule |
| `Run until stopped` | Disables automatic duration and mating-count stopping |
| `Stop after valid matings` | Sets any non-negative whole-number target; selections above a positive target are rejected |

`simple.py` does not implement its own camera, detector, monitor, or hardware path. After validation
it calls `run_main.sh`. It always enables three-hour video segments and the 5 GiB disk guard so the
same simple launcher is safe for a short session or a manual-stop overnight session. The short form
does not expose after-mating vibration; use the named six-mating preset or edit that field in the
full live GUI.

`custom_experiment.py` opens the editable base profile directly. The other Python launchers state
their vibration target and time in the filename.

### `run_main.sh`

Base fixed-10-FPS pair-only launcher.

Model selection priority:

1. first command-line argument;
2. `FLY_MATING_MATING_MODEL`;
3. a local `NEWEST_fp16.engine`;
4. `models/NEWEST_fp16.engine`;
5. `models/NEWEST.pt`;
6. a root-level `NEWEST.pt`;
7. legacy `WITHOUT_fp16.engine` or `WITHOUT.pt`;
8. manual GUI selection.

A missing preselected model produces a warning and leaves the GUI open.

### `vibration_30s_after_first_5_then_8min_into_6th.py`

Open the file in VS Code and click Play for one six-mating block.

Single mode:

```text
valid 1-5: 30-second-after-end vibration
valid 6:   vibration at 8 minutes from onset
stop:      after valid 6 plus the normal tail
```

### `vibration_30s_after_each_except_8min_every_6th_overnight.py`

Open this separate file to run the overnight mode. It starts immediately without asking a
single-versus-overnight question.

```text
valid 1-5, 7-11, ...: 30-second-after-end vibration
valid 6, 12, 18, ...: vibration at 8 minutes from onset
stop:                  manual
video:                 3-hour numbered segments
```

Every sixth valid mating gets no after-mating vibration.

### `vibration_8min_into_odd_matings.py`

Manual-stop overnight session. Vibrates at eight minutes into valid matings:

```text
1, 3, 5, 7, ...
```

No after-mating vibration.

### `vibration_8min_into_even_matings.py`

Manual-stop overnight session. Vibrates at eight minutes into valid matings:

```text
2, 4, 6, 8, ...
```

No after-mating vibration.

### `vibration_8min_into_every_mating.py`

Manual-stop overnight session. Vibrates at eight minutes into every provisional valid mating. No
after-mating vibration.

### `six_mating_vibration_optional_opto.py`

Single six-mating profile with editable optogenetics:

```text
valid 1-5: 30-second-after-end vibration
valid 6:   vibration at 8 minutes
opto:      prefilled for valid 6, 8:on and 28:off, but disabled
stop:      after valid 6 plus tail
```

### `run_pair_transition_experiment.sh`

Enables the optional persistent separate-pair transition handoff. This is an A/B experiment, not a
normal launcher. It must remain off unless a replay and live dry run justify enabling it.

## Active launcher configuration

The following values come from `run_main.sh`.

| Environment variable | Active value | Meaning |
| --- | ---: | --- |
| `FLY_MATING_PAIR_ONLY` | `1` | Run only the pair detector |
| `FLY_MATING_PAIR_CONF` | `0.35` | Strong box threshold |
| `FLY_MATING_PAIR_SUSTAIN_CONF` | `0.35` | Existing-event sustain threshold |
| `FLY_MATING_CAMERA_FPS` | `10` | Fixed processed target |
| `FLY_MATING_AUTO_FPS` | `0` | Disable startup auto benchmark |
| `FLY_MATING_PERSIST_WINDOW_S` | `8` | Confirmation window |
| `FLY_MATING_PERSIST_MIN_S` | `8` | Minimum evidence duration |
| `FLY_MATING_PERSIST_FRACTION` | `0.8` | Confirmation coverage |
| `FLY_MATING_PERSIST_GAP_S` | `0.6` | Brief gap bridge |
| `FLY_MATING_PAIR_COVERAGE_END` | `1` | Use rolling coverage to end |
| `FLY_MATING_PAIR_END_WINDOW_SECONDS` | `50` | End-evidence window |
| `FLY_MATING_PAIR_END_FRACTION` | `0.70` | Required pair coverage |
| `FLY_MATING_END_GRACE_SECONDS` | `10` | Exit grace |
| `FLY_MATING_REJOIN_SECONDS` | `18` | Ordinary pending rejoin window |
| `FLY_MATING_REJOIN_DISTANCE_FL` | `2.5` | Ordinary rejoin radius |
| `FLY_MATING_REJOIN_SHORT_GAP_S` | `3` | Short-gap time bound |
| `FLY_MATING_REJOIN_SHORT_GAP_REACQUIRE_FL` | `8` | Short-gap radius |
| `FLY_MATING_PAIR_ONLY_ACTIVE_REACQUIRE_FL` | `3` | Active pair reacquisition |
| `FLY_MATING_SAME_MATING_REACQUIRE_FL` | `6` | Same-mating lineage bound |
| `FLY_MATING_POST_STIMULUS_CONTINUITY_S` | `60` | Temporary continuity window |
| `FLY_MATING_POST_STIMULUS_LOCK_PADDING_S` | `3` | Padding after relay completion |
| `FLY_MATING_POST_STIMULUS_REACQUIRE_FL` | `20` | Temporary stimulated radius |
| `FLY_MATING_MIN_VALID_DURATION_S` | `240` | Ordinary validity floor |
| `FLY_MATING_STIMULATED_MIN_VALID_DURATION_S` | `120` | Conditional stimulated floor |
| `FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION` | `0.70` | Lifetime evidence floor |
| `FLY_MATING_REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS` | `1` | Gate scheduled ON output |
| `FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S` | `5` | Recent evidence window |
| `FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION` | `0.70` | Recent evidence requirement |
| `FLY_MATING_PULSE_MIN_MS` / `MAX_MS` | `500` | Initial GUI relay ON duration |
| `FLY_MATING_PAUSE_MIN_MS` / `MAX_MS` | `500` | Initial GUI relay OFF duration |
| `FLY_MATING_STOP_TRAILING_SECONDS` | `60` | Count-stop tail |
| `FLY_MATING_VERIFY_ENABLED` | `0` | Disable the older verification-vibration path |

Do not compare a code default in `config.py` with a live result without checking the launcher. The
launcher overrides several defaults.

## Module ownership

### `config.py`

Reads `FLY_MATING_*` environment variables, applies bounds, and exposes runtime constants. Time
values are stored in seconds.

### `detection.py`

Loads Ultralytics models, normalizes detections, separates strong and sustain pair boxes, removes
duplicates, and supplies pair-only synthetic members.

### `tracking.py`

Associates boxes across frames and provides motion and geometry. Tracker IDs are temporary.

### `confirmation.py`

Owns rolling persistence. It answers whether a candidate box history is strong enough to promote.

### `monitor.py`

Owns the biological state machine:

- candidate promotion;
- retrospective onset;
- application mating identity;
- duplicate suppression;
- observed end;
- rejoin;
- finalization;
- pair-evidence validity;
- during-mating stimulus eligibility;
- hard lock and post-stimulus continuity.

This is the highest-risk file to change.

### `hardware.py`

Owns camera opening, threaded capture/inference, frame-rate pacing, relay pulses, and optogenetic
serial writes.

### `gui.py`

Owns operator input, valid-order schedule selection, live orchestration, output checkpointing,
count-stop state, post-mating schedules, optogenetic schedules, and operator-only display.

### `experiment.py`

Defines `MatingEvent`, `ScheduledPunishment`, movement records, Excel export, and segmented video
recording.

### `offline_runner.py`

Runs the live monitor on a video or cached JSONL detections. It can inject observed historical
stimuli so offline logic sees the same physical disturbance as the Jetson video.

### `visualize.py`

Renders annotated review videos. Its drawings never feed into detection or scoring.

### `harvester.py`

Contains older confidence-based frame-mining helpers. New safe harvesting workflows live under
`tools/`.

## Offline validation and the RTX 5070

The offline runner can:

- infer a video with a `.pt`, a compatible offline ONNX model, or a local `.engine`;
- cache normalized detections in JSONL;
- replay the monitor on the cache;
- write a summary JSON;
- save an annotated review video;
- record a low-confidence trace;
- inject historical stimulus frames;
- harvest review frames.

Cached detections let logic variants receive identical model evidence. A model change requires a
new inference cache.

The Windows 5070 is useful for:

- fast model comparisons;
- parameter sweeps;
- held-out video replay;
- frame harvesting;
- training;
- a local TensorRT engine built for that PC.

The 5070 does not reproduce:

- the Jetson camera driver;
- Jetson TensorRT numerics;
- serial timing;
- relay/light hardware;
- live exposure and USB behavior;
- GUI scheduling delay under Jetson load.

Offline validation should use the same FPS, thresholds, monitor settings, and observed vibration
times as the live run.

## Model lineage

### `UPDATED.pt`

Earlier accumulated detector checkpoint. It is the starting checkpoint for the successful July 28
fine-tune.

Known SHA-256:

```text
22aae1a1b4f48d7117aadb1d6f60c9d64d892ea64d1e57842331bae886edaa84
```

### `WITHOUT.pt`

Deployed detector. It was selected after a hard-negative ablation and later used for many live
sessions.

Known SHA-256:

```text
d0c7e238a7969d6b189de17a255063a38459175d0e6c0da48057a0ab4f925e38
```

### `NEWEST.pt`

Fine-tuned from `UPDATED.pt` on:

- the 2,044-frame dataset used for `WITHOUT.pt`;
- 57 reviewed frames from nine mid-mating detector blind windows.

Known SHA-256:

```text
54737e4acf9250fca1280053dfecab521084a6c8e8edb146a8abbd4faed1b317
```

Same validation split:

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| `NEWEST.pt` | 0.8730 | 0.9307 | 0.9595 | 0.4709 |
| `WITHOUT.pt` | 0.8633 | 0.9158 | 0.9396 | 0.3863 |

The targeted full ov7 replay produced five records for five true matings and removed the 1:46
detector blackout that had split true mating 5. This is strong evidence for that failure mode, not a
complete replacement qualification.

## July 28 OV vibration diagnosis

The overnight odd/even sessions showed that a single count split can corrupt later stimulus parity.

Measured findings:

- 70 hand-scored true matings;
- detector coverage of 98.1%;
- exact counts in 68 of 70 cases;
- five protocol-output errors caused by count/order drift;
- longest detector blind gap inside a real mating: 2 minutes 12 seconds;
- shortest hand-scored gap between separate matings: 3 minutes 30 seconds.

In ov7, `WITHOUT.pt` lost the pair for 1:46 inside true mating 5. The live state machine created a
later fragment, making the protocol think a sixth mating existed. That shifted the every-other or
every-six selection and produced a late vibration.

The analysis considered:

- increasing the rejoin window toward 150 seconds;
- lowering sustain confidence to 0.10;
- retraining on the blind-gap frames.

The launcher still uses an 18-second rejoin and a 0.35 sustain threshold. Those broad logic changes
were not applied. The targeted model retrain was added instead.

Two possible sustained ov6 phantoms still require direct visual confirmation.

The reproducible scripts and saved reports are in:

```text
analysis/ov_vibration/
```

## Why hard negatives previously hurt

The earlier “with hard negatives” model trained on many background frames. A negative frame can be
useful only when it is correctly labeled and represents the live false-positive distribution.

Likely reasons the hard-negative version became worse:

- too many negative frames changed the positive/negative balance;
- some negatives may have contained ambiguous or unlabeled mating-like pairs;
- near-duplicate backgrounds can dominate a small fine-tuning set;
- validation may not have been fully independent from the source videos;
- training from a good checkpoint on a narrow dataset can cause forgetting;
- a detector metric can improve while long-continuity recall becomes worse.

The July 28 retrain instead targeted reviewed frames from inside known real-mating blind gaps. It
was designed to recover continuity without flooding the dataset with generic backgrounds.

## Frame harvesting rules

The safe retraining harvester is designed around review, not automatic truth.

For a new video:

- keep a completely held-out set for final model and protocol comparison;
- harvest from videos not already represented in training;
- avoid the ten seconds before and after each hand-scored mating boundary;
- exclude physical vibration periods and their disturbance window;
- sample diverse frames rather than adjacent near-duplicates;
- label every exported image manually;
- treat false-positive candidates as candidate negatives, not guaranteed backgrounds;
- keep clip identity in the split so adjacent frames never land in train and validation.

Training data, validation data, and final protocol-test videos must be separated by source video,
not by random frame.

The July 30 dual-model harvester in `tools/harvest_dual_model_frames.py` handles the long
30-second/sixth-mating recordings saved as `_v1.mp4`, `_v2.mp4`, and later three-hour chunks. It
uses each summary's segment boundaries, then maps wall/session vibration timestamps to encoded
video time. This matters because the 34 inspected sessions contain 138.9 hours of encoded video
but 143.9 hours of wall time in the available chunks.

The dual-model output stays separated by checkpoint:

- lowest-confidence true-mating interiors for each model;
- highest-confidence detections outside all complete ground truth;
- ten high-confidence detections per mating during the first two minutes after its scored end,
  stopping before the next scored mating;
- a combined manifest that identifies exact frames selected by both models.

Segmented hand scores may use `vN@H:MM:SS` endpoints. The harvester converts each endpoint with the
actual encoded duration of the preceding MP4 chunks. `tools/normalize_segmented_ground_truth.py`
removes free-text annotations from exported scoring CSVs and writes this explicit timebase.

The Lexar copy has 34 session summaries and 63 available MP4 chunks. Session
`30_23_20260729_111348_744996` is missing `_v5.mp4` through `_v8.mp4`. The harvester uses the
contiguous `_v1`-through-`_v4` prefix and records the missing names. It never collapses a middle
gap because doing so would shift later ground-truth times.

Do not concatenate the WITHOUT and NEWEST outputs blindly. De-duplicate exact source frames and
review every negative candidate. The next training dataset should be one versioned union of the
original UPDATED data, the reviewed additions used by WITHOUT and NEWEST, and reviewed frames from
new sessions. Compare checkpoints initialized from UPDATED, WITHOUT, and NEWEST on the same data
and hyperparameters. Choose with whole-video held-out onset, end/split, post-mating false-positive,
count, and stimulus-delivery results.

## Tests and protected scenarios

The source tests are under `mating_detector_v7/tests/`.

Important suites:

| Test file | Scenario protected |
| --- | --- |
| `test_stimulus_hard_lock.py` | A vibration cannot split its active mating during the bout |
| `test_post_stimulus_reacquire.py` | Bounded post-stimulus displacement and chained rebounds |
| `test_mating_lineage_continuity.py` | Tracker handoff preserves application identity |
| `test_rejoin_confirmation_grace.py` | A candidate born during rejoin may finish persistence safely |
| `test_offline_punishment_replay.py` | Offline replay uses the same stimulus-state path |
| `test_optogenetic_schedule.py` | Schedule parsing, evidence gating, identity, failures, and OFF safety |
| `test_gui_live_status.py` | GUI count and timeline reflect monitor state |
| `test_video_recorder_rotation.py` | Numbered segments finalize independently |
| `test_model_selection.py` | A missing default model does not trap the GUI |
| `test_vscode_launcher.py` | The VS Code play action delegates to the tested live launcher |
| `test_simple_launcher.py` | The short setup form validates selections and never bypasses the live runtime |
| `test_pair_only_transition_handoff.py` | Optional transition behavior stays bounded |
| `test_pair_transition_replay.py` | Cached baseline-versus-transition comparison |
| `test_stimulated_validity_policy.py` | 240-second ordinary and conditional 120-second stimulated floors |
| `test_satiety_5070_validation.py` | Validation attributes model and logic failures correctly |
| `test_harvest_dual_model_frames.py` | Segmented timing, missing chunks, post-end bounds, confidence extremes, and de-duplication |

If source access is later available, a human or coding agent should run:

```bash
python3 -m pytest -q
python3 -m compileall -q mating_detector_v7 tools analysis/ov_vibration
```

That same person should run `git diff --check` before committing. A chat LLM without tools must
recommend these checks rather than claim they were run.

Validation of the runtime snapshot described by this handoff on July 30, 2026:

```text
174 tests passed
compileall passed
git diff --check passed
all local Markdown links resolved
model checksum passed
deployment manifest passed
deployment ZIP integrity passed
```

## Safe deployment procedure

1. Record the current Jetson folder name, source marker, launcher, model filename, and model hash.
2. Do not overwrite that folder.
3. Have a person with source access commit the reviewed source and confirm that tracked files are
   clean.
4. Have that person run `python3 tools/build_jetson_bundle.py`.
5. Read the generated `aviv_mating/SOURCE_COMMIT.txt`.
6. Verify `models/NEWEST.pt.sha256` and `BUNDLE_MANIFEST.sha256`.
7. Keep TensorRT engines out of the cross-device ZIP.
8. Copy `aviv_mating.zip` to one Jetson under the standard `aviv_mating` name.
9. Run the import check and the model checksum.
10. Start the camera and confirm 640 × 480 MJPG at 10 FPS.
11. Run a short session with a real confirmation.
12. Test the relay if the experiment uses vibration.
13. Test ON and every OFF path if it uses optogenetics.
14. Check all four artifact types and `artifacts.integrity`.
15. Run one known video offline with the chosen model and settings.
16. Only then copy the same reviewed ZIP to the remaining Jetsons.

Never infer which code ran from the outer folder name alone. Record the source commit and model hash
inside every deployment.

## How to investigate a bad live session

### Step 1: identify the exact run

Collect:

- launcher name;
- model filename and SHA-256;
- source commit or bundle marker;
- `.log`;
- `_summary.json`;
- `.xlsx`;
- all MP4 segments;
- hand-scored starts and ends;
- physical vibration or light observations.

### Step 2: classify the failure

Common categories:

- **Model miss:** the pair box disappears during a real mating.
- **Model false positive:** a persistent box exists where no mating occurred.
- **Persistence issue:** evidence never reaches eight seconds and 80%.
- **Identity split:** one biological mating becomes two application matings.
- **False merge:** two real matings remain one application mating.
- **Validity discard:** a confirmed event ends below its duration or evidence floor.
- **Protocol drift:** a count split or merge changes later selected numbers.
- **Evidence-gate skip:** the correct mating exists, but pair evidence fails on the scheduled frame.
- **Hardware failure:** software attempted output, but serial or physical output failed.
- **Artifact failure:** counting worked, but video or Excel did not finalize.

### Step 3: use both log and JSON

The log establishes chronological decisions and controller calls. The JSON establishes final event
classification, lineages, validity, schedules, skips, and integrity.

### Step 4: replay the physical disturbance

If the recorded video contains a vibration, inject its historical frame into offline replay with
`observe_external_stimulus()`. Otherwise the offline monitor sees a disturbed image without knowing
that continuity protection should be active.

### Step 5: change one layer at a time

- To compare logic, reuse one detection JSONL cache.
- To compare models, regenerate detections but hold logic constant.
- To compare thresholds, hold model and video set constant.
- To compare protocol scheduling, use hand-scored intervals and observed hardware times.

## Known limitations and open decisions

### One pair model cannot identify individuals

Time and location bounds can reduce identity errors but cannot resolve every crossing or nearby
pair.

### During-mating valid number is provisional

The program must stimulate before the event has ended. If the current event later fails validity,
the physical output cannot be reassigned. This is a biological timing constraint, not an internal
ID bug.

### Exact-time evidence gating can skip a real mating

The current policy avoids firing late. A momentary detector failure at minute 8 can therefore
produce a skip. Changing this to a grace window would change the experimental timing and needs an
explicit protocol decision.

### The 60-second post-stimulus window is empirical

It protects known vibration-induced displacement. It is bounded but not individually identifying.
Do not expand it without replaying both duplicate-split and false-merge cases.

### The 18-second ordinary rejoin is shorter than observed long blind gaps

The July 28 data contained a 2:12 blind gap inside a real mating. `NEWEST.pt` targeted that model
failure. A much longer rejoin could repair misses but risks merging separate matings. It has not
been enabled.

### A new package does not update an existing Jetson folder

The current source and `aviv_mating.zip` include `NEWEST.pt`. An older folder already copied to a
Jetson remains unchanged until the new ZIP is installed. Continued qualification should include:

- a broad held-out video comparison;
- continuity and false-positive review;
- protocol-level scoring;
- Jetson `.pt` or target-built engine parity;
- one-Jetson live dry run before wide deployment.

### Physical hardware feedback is limited

Serial success is not optical or mechanical confirmation. External observation remains necessary
for the first run of a hardware configuration.

### Camera state is external

The launcher does not restore exposure controls. A previous program can leave the camera in an
undesired state. Reconnect/reset and inspect V4L2 when the image or FPS is wrong.

## Changes that should not be made casually

Do not:

- use tracker event IDs as mating numbers;
- use vibration count as mating count;
- move rejoin after new confirmation;
- report confirmation time as mating onset;
- count active or pending events as finalized valid matings;
- let a post-mating pulse lower the validity floor;
- retry a skipped time-critical ON at an arbitrary later frame;
- suppress optogenetic OFF with the ON evidence gate;
- keep the 20-fly-length post-stimulus radius permanently active;
- reset monitor state when rotating video;
- write GUI overlays into the scientific raw video without a separate explicit option;
- deploy a Windows TensorRT engine on a Jetson;
- change camera exposure in the base low-light launcher;
- replace the deployed model without recording its hash and held-out result.

## Recommended next steps

1. Install the same reviewed `aviv_mating.zip` on one Jetson and complete a short dry run before
   updating the remaining rigs.
2. Record the deployed `SOURCE_COMMIT.txt`, model hash, launcher, and camera state with each rig.
3. Continue comparing `WITHOUT.pt` and `NEWEST.pt` on source-video-held-out sessions with logic
   frozen.
4. Score model continuity, post-mating false-positive duration, final mating count, and
   protocol-output correctness. Do not choose from detector mAP alone.
5. Build and validate `NEWEST_fp16.engine` separately on each Jetson only if TensorRT is needed.
6. Keep the optional pair-transition handoff off unless its A/B replay improves known cases without
   merging separate matings.
7. Preserve every failed live session. The log, summary, video, and hand score are the most useful
   future training and regression examples.
8. Preserve the exact reviewed source and model identifiers with every deployment. Publishing the
   source is a separate maintainer decision and is not required to understand this handoff.

## Quick reference

### The current stable experimental idea

```text
camera:             fixed 10 FPS, no exposure writes
detector:           one pair model
confirmation:       8 seconds, 80%, 0.6-second gap bridge
end:                <70% nearby pair coverage over 50 seconds
normal validity:    240 seconds
stimulated validity:120 seconds only after a qualifying during-mating delivery
live stimulus gate: current box + 70% of trailing 5 seconds
vibration lock:     physical bout + 3 seconds
stim rejoin:        60 seconds, bounded to 20 fly lengths
ordinary rejoin:    18 seconds, much tighter spatial bounds
protocol numbering: finalized valid mating order
video:              raw, optionally split every 3 hours
```

### The current model decision

```text
NEWEST.pt:  current source default with better held metrics and corrected ov7 continuity
WITHOUT.pt: legacy model retained only in historical deployment snapshots
```

### The current package decision

```text
Current name: aviv_mating.
Known reviewed runtime snapshot: 0c547905e1436da2373ee9b2dc4bdf47272d409a.
Every built package records its exact source and model hash.
Folders with earlier names are historical deployments, not the current program.
```

### The single most important invariant

```text
Tracker identity may change. One biological mating must keep one application identity,
one retrospective onset, one valid protocol position, and one delivered-stimulus history.
```

## What to provide for a future diagnosis

This handoff has no required companion document. For a specific experiment, the most useful
additional evidence is:

1. the launcher name and whether any GUI field was changed;
2. `SOURCE_COMMIT.txt` from the deployed `aviv_mating` folder;
3. the model filename and SHA-256;
4. the session `.log` and `_summary.json`;
5. the `.xlsx` if it was created;
6. every MP4 segment covering the disputed event;
7. hand-scored mating starts and ends;
8. the physically observed vibration or light times;
9. a short statement of what the GUI showed at the moment of failure.

If only the log and summary can be uploaded, analyze them together. The log is chronological and
the summary contains the final event classification. Neither one alone proves that a relay moved or
a light illuminated the chamber.

## Final mental model

The detector produces noisy boxes. Persistence turns a successful run of boxes into one application
mating and backdates its onset. Rejoin rules keep tracker replacements attached to that same
application identity. Final duration and evidence rules decide whether the ended event consumes a
valid mating number. Stimulus schedules use that valid order, while live events use the next
provisional valid number because their final validity is not yet knowable. Output delivery has a
separate evidence gate and hardware record. Video rotation and GUI drawing never reset or replace
the biological state.

The single invariant to preserve is:

```text
Tracker identity may change. One biological mating must keep one application identity,
one retrospective onset, one protocol position, and one delivered-stimulus history.
```

This is the end of the standalone handoff. No neighboring file, repository, or terminal session is
assumed.
