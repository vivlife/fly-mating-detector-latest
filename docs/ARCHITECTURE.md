# How the detector works

This guide follows one camera frame through the program and explains where each decision lives. It
is written for someone who needs to review or change the logic without reconstructing the project
from commit history.

## The short version

The pair model answers a narrow question: “Does this frame contain a box that looks like a mating
pair?” The monitor answers the biological and experimental questions:

- Has that box persisted long enough to call a mating?
- When did the successful evidence run begin?
- Is a new tracker ID still the same biological mating?
- Has the mating truly ended, or is the model blinking?
- Does the event count toward valid mating order?
- Is a stimulus allowed at this exact time?

The GUI coordinates those decisions with the camera, relay, light controller, recorder, and output
files. It does not decide mating identity by looking at the colored preview overlays.

## Terms used in the code

### Pair box

A detector box produced by the mating-pair model. In pair-only mode, this is the only learned visual
signal. A pair box is evidence, not a confirmed mating.

### Tracker event

A short-lived internal object in `tracking.py`. Its `event_id` follows an associated detection
lineage. Detector gaps or reassociation can replace that ID during one biological mating.

### Application mating

A `MatingEvent` from `experiment.py`. This is the event shown in the GUI and written to JSON and
Excel. Rejoin and lineage handoff may attach a new tracker event to the same application mating.

### Confirmed count

The number of application matings that passed the persistence gate. The GUI can display this before
all of those matings have ended.

### Valid mating order

The chronological order of ended matings that pass the minimum-duration and lifetime pair-evidence
filters. Count-based stopping and mating-selective stimuli use this order.

### Observed end

The time at which the monitor first accepted enough evidence that a mating ended. The application
event is not necessarily final yet because the same pair may rejoin.

### Finalized end

The observed end after the rejoin path closes. After-mating timers are anchored to the observed end
but are not allowed to fire until validity is final.

## Frame flow

### 1. Camera capture

`hardware.CameraHandler` opens the camera. It tries the supported Jetson paths in order:

1. hardware MJPEG GStreamer;
2. software MJPEG GStreamer;
3. OpenCV V4L2;
4. the default OpenCV backend.

The current live launcher requests 640 × 480 MJPEG at 10 FPS and does not write exposure, gain,
white-balance, or dynamic-framerate controls.

`hardware.ThreadedFrameProcessor` keeps capture and inference off the Tk thread. The capture queue
retains the newest frame instead of building a backlog. This matters when capture is faster than
inference: the program should skip stale frames, not process old video several seconds late.

### 2. Model inference

`detection.YOLODetector` loads the live GUI's `.pt` or `.engine` models through Ultralytics. Pair-only
mode runs the mating model on every processed frame.

The processor splits pair detections into two views:

- **Strong boxes** meet `MATING_PAIR_CONF` and may start or confirm a candidate.
- **Sustain boxes** meet `MATING_PAIR_SUSTAIN_CONF` and may only keep an existing event alive.

The thresholds are equal in the current launcher, so the two views are normally identical.

### 3. Pair-box association

`tracking.PairBoxTracker` gives plain detector boxes motion-following IDs. The live processor and
offline runner use the same class.

`detection.synthetic_pair_from_boxes()` then creates two placeholder fly detections from each pair
box. This preserves the monitor interface without loading the old individual-fly model. The green
boxes and red centroids from the two-model preview are not part of pair-only live logic.

### 4. Shared tracking

`tracking.MotionAwareArenaTracker` associates current inputs with tracker events. It owns frame-level
identity and geometry, but it does not confirm a mating. Confirmation belongs to the monitor.

This separation is deliberate:

- tracking may change IDs;
- an application mating must survive a safe ID change;
- persistence and biological validity should not depend on ByteTrack identity alone.

### 5. Persistence

`confirmation.PersistenceGate` stores pair-box presence by tracker event. The current live profile
uses:

- an eight-second window;
- an eight-second minimum observation period;
- an 80% required presence fraction;
- a 0.6-second gap bridge.

The gate operates in frames internally, but every limit is derived from session FPS. A brief model
blink does not reset the entire candidate, and a one-frame false box cannot confirm a mating.

### 6. Monitor update

`monitor.V7MatingMonitor.update()` applies decisions in a fixed order:

1. normalize the frame time;
2. filter fly and pair detections;
3. update tracker events;
4. update persistence and optional co-motion evidence;
5. record candidate-to-mating lineage relationships;
6. try pending mating rejoins;
7. confirm eligible candidates;
8. anchor confirmed events and record movement/evidence;
9. evaluate active mating ends;
10. resolve pending ends;
11. record separation evidence for later overlap decisions;
12. expose the next due stimulus decision.

Rejoin runs before new confirmation so a returning box has the first chance to recover its original
application mating instead of becoming a duplicate count.

## Mating creation and onset time

When persistence succeeds, `monitor._promote()` marks the tracker event confirmed and
`monitor._create_mating_event()` creates the application mating.

The application onset comes from the beginning of the successful candidate evidence run. It does
not use the later confirmation frame. The event records both:

- `start_time_s` and `start_frame`: retrospective mating onset;
- `confirm_time_s` and `confirm_frame`: when the program had enough evidence to confirm.

The GUI and exported durations use the retrospective onset.

## Duplicate prevention before a mating is created

The one-male rig should not produce two simultaneous biological matings. The monitor uses two
guards before creating another application mating:

- A candidate born during an active confirmed mating is suppressed.
- A nearby confirmation without positive separation is folded into the active mating.

These checks use application state, time, and location. They do not require stable individual-fly
IDs.

## Active mating identity

The application mating keeps a `lineage_id` and a `tracker_event_history`. If a bounded replacement
tracker event is judged to be the same biological mating, `monitor._resume_mating()` re-keys the
existing application object. It does not create a new onset, count, or stimulus schedule.

That invariant is central:

> Tracker identity may change. Application mating identity must not change unless the evidence
> supports a genuinely separate mating.

## Ending and rejoining

The current live pair-only profile enables rolling pair coverage. For each confirmed event, the
monitor tracks whether a qualifying box remains near its anchor. A 50-second window below 70%
coverage creates an observed end.

The event then moves from the active map to `_pending_end`. It retains:

- its application mating object;
- its observed end;
- its last centroid;
- its rejoin deadline;
- its full stimulus history.

A returning persistent candidate can resume that event when it passes the relevant distance and
continuity rules. A successful resume clears the temporary end and preserves the original onset.

If no valid candidate returns, `_finalize_mating()` closes the event. An unstimulated event needs
240 seconds to count. A during-mating vibration may lower that floor to 120 seconds only when the
delivery record shows at least 120 seconds of pre-stimulus duration, live pair evidence on the
delivery frame, and enough cumulative pair evidence. Events below their applicable duration floor
or `MIN_VALID_PAIR_EVIDENCE_FRACTION` remain available as discarded diagnostics but do not advance
valid mating order.

## Stimulus continuity

### Evidence gate

At a scheduled during-mating vibration or optogenetic ON transition, the active mating must have:

- pair evidence on the current frame; and
- at least 70% pair coverage in the previous five seconds.

The scheduler makes this decision once. A failed gate produces a skipped audit record and never a
late stimulus. The five seconds are a trailing history check, not an added delay.

### Hard lock

Once the relay accepts a vibration bout, the monitor protects that exact application mating for the
planned actuator duration plus three seconds. The GUI updates the deadline from the observed
controller completion so event-loop delay cannot shorten it.

While hard-locked:

- automatic exits are held;
- stimulus-corrupted missing frames do not lower lifetime validity;
- a returning box may use the bounded post-stimulus radius;
- the existing application mating and delivered-stimulus record remain intact.

### Post-stimulus continuity

After the hard lock, the event returns to normal evidence rules. If it drops out, the pending rejoin
path may use a temporary 20-fly-length radius during the 60-second post-stimulus continuity window.
A protected resume re-arms that window, which handles a chain of displacement and detector loss
without making the wider radius permanent.

### Relay and light output

`hardware.PunishmentController` advances a nonblocking pulse state machine. The live GUI sets a
fixed pulse count, pulse length, and optional gap length for the session. With gaps disabled, logical
pulse boundaries do not switch the relay off. The controller still supports configuration-based
fixed or random ranges for non-GUI callers.

`hardware.OptogeneticController` sends light ON and OFF commands over the same serial connection.
The GUI owns the per-mating optogenetic schedule because it also owns operator selection and
session-level fail-safe cleanup.

## GUI responsibilities

`gui.MainApplication` coordinates the session:

- validates model, camera, calibration, output, target, and schedule settings;
- freezes those settings for the session;
- creates the summary JSON before recording begins;
- starts threaded capture and inference;
- calls the monitor once per processed frame;
- services relay and light state machines;
- records raw video frames;
- rotates numbered video files without resetting monitor or stimulus state when segmentation is
  enabled;
- updates operator-only overlays and status fields;
- checkpoints JSON every 30 seconds or after important decisions;
- finalizes all artifacts on manual, automatic, error, or window-close stop.

The GUI preview is not an independent classifier. Its boxes and labels display the current inputs and
monitor state; saved video frames do not include those overlays.

## Counting and auto-stop

The GUI shows both confirmed matings and valid ended progress because they answer different
questions.

`Stop after = N` uses valid ended matings. When the Nth valid mating ends, the trailing timer begins.
If that mating rejoins, the deadline is cancelled. Required after-mating vibrations are allowed to
finish before the automatic stop.

A positive count target disables the duration cutoff. Blank or zero selects duration mode instead.

## Session artifacts

`experiment.py` owns the durable event structures and writers:

- `MatingEvent` stores onset, confirmation, end, movement, lineage, evidence, and stimuli.
- `ExcelDataLogger` writes event and movement tables.
- `VideoRecorder` validates that OpenCV opened the writer, optionally finalizes numbered segments,
  checks the free-space reserve, and reports failures that require an orderly session stop.

The GUI writes `_summary.json` through a temporary file, flush, `fsync`, and atomic rename. This
keeps the previous valid checkpoint if the process is interrupted during a write.

## Offline replay

`offline_runner.py` can run the same monitor over:

- a source video and model;
- previously cached JSONL detections;
- historical stimulus times supplied by validation tools.

Cached detections are useful when comparing logic variants: inference runs once, then each monitor
variant receives identical frame evidence. Model changes require a new cache.

`visualize.py` can render an annotated review video from offline output. Those annotations are for
human inspection only and do not feed back into scoring.

## Module guide

### Runtime package

| File | What to look for |
| --- | --- |
| `config.py` | Every environment variable and the defaults used without a launcher. |
| `detection.py` | Model loading, normalized `FlyDetection`, duplicate suppression, and pair-to-fly synthesis. |
| `tracking.py` | Box association, tracker events, pair anchoring, and optional two-model context. |
| `confirmation.py` | Rolling persistence and optional vibration verification coordinators. |
| `monitor.py` | The application mating state machine and stimulus eligibility. |
| `hardware.py` | Camera pipelines, capture/inference threads, relay pulses, and light commands. |
| `gui.py` | Input validation, schedule execution, session lifecycle, JSON checkpoints, and operator display. |
| `experiment.py` | Dataclasses and output writers. |
| `offline_runner.py` | Video inference, cached replay, and report generation. |
| `visualize.py` | Review-only annotated video rendering. |
| `harvester.py` | Older confidence-based frame-mining helpers. |
| `main.py` | Selects GUI or offline command mode. |

### Launchers

| File | Purpose |
| --- | --- |
| `experiment_launcher.py` | Shared bridge from a VS Code Python Play button to one shell profile. |
| `simple.py` | Validates a short protocol form, exports GUI defaults, and opens the base live profile. |
| `custom_experiment.py` | Opens the editable base profile from VS Code. |
| `vibration_30s_after_first_5_then_8min_into_6th.py` | Opens one six-mating block. |
| `vibration_30s_after_each_except_8min_every_6th_overnight.py` | Repeats six-mating blocks until manual stop. |
| `vibration_8min_into_odd_matings.py` | Opens the odd-valid-mating eight-minute protocol. |
| `vibration_8min_into_even_matings.py` | Opens the even-valid-mating eight-minute protocol. |
| `vibration_8min_into_every_mating.py` | Opens the every-valid-mating eight-minute protocol. |
| `six_mating_vibration_optional_opto.py` | Opens one six-mating block with editable optogenetics. |
| `run_main.sh` | Base 10 FPS pair-only Jetson profile. |
| `run_pair_transition_experiment.sh` | Enables the isolated stale-lineage transition handoff for A/B testing. |

### Validation and training tools

| File | Purpose |
| --- | --- |
| `tools/replay_jetson_stimuli.py` | Replays historical stimulus times while independently predicting current outputs. |
| `tools/compare_pair_transition_replays.py` | Compares the stable baseline with transition handoff on cached detections. |
| `tools/validate_satiety_5070.py` | Scores selected satiety videos and separates model-evidence failures from logic failures. |
| `tools/harvest_safe_retraining_frames.py` | Harvests human-review-only positives and conservative negative candidates. |
| `tools/harvest_hard_examples.py` | Historical hard-example harvester retained for reproducibility. |

## Tests and invariants

The test filenames state the failure each group protects:

- `test_stimulus_hard_lock.py`: vibration cannot split its active mating.
- `test_post_stimulus_reacquire.py`: bounded displacement and chained rebounds keep one identity.
- `test_mating_lineage_continuity.py`: tracker handoffs preserve application identity.
- `test_rejoin_confirmation_grace.py`: a candidate born inside rejoin may finish persistence safely.
- `test_offline_punishment_replay.py`: offline and live stimulus state use the same monitor path.
- `test_optogenetic_schedule.py`: schedule parsing, selection, evidence gating, OFF retries, failure
  auditing, illuminated-event identity, and fail-safe shutdown.
- `test_gui_live_status.py`: counters, timeline, and operator-facing state match monitor data.
- `test_video_recorder_rotation.py`: numbered segments finalize independently and recording
  failures preserve completed chunks.
- `test_model_selection.py`: a bad model selection does not prevent choosing another file.
- `test_pair_only_transition_handoff.py`: the optional transition rule remains bounded.
- `test_pair_transition_replay.py`: cached A/B scoring uses the named profiles and outputs.
- `test_satiety_5070_validation.py`: validation attributes failures to the active event.

Before changing monitor order, rejoin bounds, valid-order assignment, or stimulus bookkeeping, add a
test that states the biological scenario. Internal tracker IDs are not stable enough to use as
experimental mating numbers.

## Where to make common changes

- Change a live default: edit `run_main.sh` or the descriptively named shell profile for that
  experiment.
- Add a configurable setting: add it to `config.py`, then expose and validate it in `gui.py`.
- Change confirmation: start in `confirmation.py` and `monitor._run_confirmation()`.
- Change end or rejoin: start in `monitor._check_confirmed_exits()`,
  `monitor._apply_mating_rejoin()`, and `monitor._finalize_mating()`.
- Change valid mating selection: use the helpers in `gui.py`; do not use `event_id`.
- Change relay timing: edit `hardware.PunishmentController`, not the monitor.
- Change an offline comparison: reuse JSONL detections so each logic variant sees the same boxes.

## Limits

The program has no permanent biological identity for each fly. A model miss, a genuinely new nearby
mount, and a returning displaced pair can look similar. The monitor uses bounded, testable rules
instead of claiming certainty:

- time-based persistence;
- calibrated distance;
- recent pair evidence;
- observed separation when available;
- current stimulus state;
- one-male experimental constraints.

Those assumptions should be revisited when the arena, number of males, model, lighting, camera, or
stimulus protocol changes.
