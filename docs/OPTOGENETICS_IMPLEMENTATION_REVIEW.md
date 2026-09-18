# Optogenetics implementation review

## Purpose

This document gives an engineer enough context to review, test, and improve the customizable
optogenetics implementation in `mating_detector_v7`.

The implementation is intended to support protocols such as:

- detect and count matings using the existing valid-mating logic;
- select which valid mating numbers receive optogenetic stimulation;
- turn the light ON at 8 minutes into the selected mating;
- turn the light OFF at 28 minutes, producing a maximum 20-minute exposure;
- turn the light OFF earlier if the program observes that mating end;
- keep vibration schedules independent from optogenetic schedules;
- record every important optogenetic decision in the session summary JSON.

The risk, open-question, and hardware sections identify behavior that still needs direct review.
The completed logic review, five reproduced defects, and their fixes are recorded in
[`OPTOGENETICS_REVIEW_FINDINGS.md`](OPTOGENETICS_REVIEW_FINDINGS.md).

## Repository and release

- Canonical repository: `https://github.com/vivlife/fly-mating-detector`
- Jetson release artifact: `c_mate.zip`
- Bundled model: `WITHOUT.pt`
- TensorRT engine: intentionally not included because it should be built on the target Jetson

At the current reliability checkpoint:

- canonical source suite: `115 passed`;
- packaged stable-monitor suite: `82 passed`;
- the final archive imported successfully after extraction;
- the extracted archive parsed the default schedule as `8 min ON, 28 min OFF`;
- `WITHOUT.pt` matched its bundled SHA-256 file.

## Source and package distinction

The canonical repository and `c_mate` package intentionally do not have identical
`monitor.py` and `offline_runner.py` files.

- `main` contains newer experimental and replay work in `monitor.py` and `offline_runner.py`.
- `c_mate/mating_detector_v7/monitor.py` and `offline_runner.py` preserve the previously
  selected `stable-live-lineage` versions.
- The new `config.py`, `gui.py`, and `hardware.py` were synchronized byte-for-byte into
  `c_mate`.
- The optogenetic GUI scheduler only calls monitor methods that exist in both monitor versions:
  `_current_mating_stimulus_evidence_failure()` and
  `_arm_post_stimulus_rejoin_protection()`.

Test both trees. Passing the repository suite alone does not prove that the released Jetson package
behaves correctly with its deliberately different monitor.

## Operator-facing behavior

The Experiment panel now has:

1. `Optogenetics: Yes/No`
2. `on valid:` mating selection
3. `Schedule…` button
4. a live light-status label

The mating selector accepts:

- `All`
- `*`
- one positive mating number, such as `6`
- a comma-separated list, such as `1,3,6`
- an inclusive range, such as `2-6`
- combinations such as `1,3-5,8`

The schedule editor accepts an arbitrary number of state transitions. Each transition contains:

- a non-negative time in minutes from the mating onset;
- either `Light ON` or `Light OFF`.

The schedule editor is dynamic rather than being restricted to the old four-block maximum.

Example:

| Mating-relative time | State |
|---:|---|
| 8 min | ON |
| 28 min | OFF |

Expected meaning:

- the light is OFF before minute 8;
- the light turns ON at the first processed frame at or after minute 8;
- the light remains continuously ON;
- the light turns OFF at the first processed frame at or after minute 28;
- if the selected mating ends before minute 28, the fail-safe mating-end path turns it OFF earlier.

## Defaults and launch behavior

The generic code defaults are in `mating_detector_v7/config.py`:

```text
FLY_MATING_DEFAULT_OPTOGENETICS=0
FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS=All
FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE=8:on,28:off
```

`six_mating_vibration_optional_opto.sh` overrides the mating selection to `6` while leaving
optogenetics disabled:

```text
FLY_MATING_DEFAULT_OPTOGENETICS=0
FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS=6
FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE=8:on,28:off
```

The reason optogenetics defaults to **No** is safety. Copying or launching a new package must not
silently energize the light. The operator must explicitly choose `Yes` before starting the session.

The `8:on,28:off` protocol is still preloaded, so enabling optogenetics requires only changing the
Yes/No field unless the experiment needs a different schedule or mating selection.

## File responsibilities

### `mating_detector_v7/config.py`

Added environment-overridable defaults:

- `DEFAULT_OPTOGENETICS_ENABLED`
- `DEFAULT_OPTOGENETIC_MATINGS`
- `DEFAULT_OPTOGENETIC_SCHEDULE`

No mating-detection thresholds were changed by this feature.

### `mating_detector_v7/hardware.py`

Hardened `OptogeneticController`:

- added `_send_command(payload, description) -> bool`;
- verifies that the serial port exists and is open;
- verifies that the serial write reports the expected byte count;
- changes local `is_active` state only after a successful write;
- `start_light()` now returns success/failure;
- `stop_light(force=True)` can send OFF even when local state already says OFF;
- if the controller was active, a failed OFF write leaves the local state active so the failure is
  not falsely hidden.

Arduino protocol retained from the previous code:

- byte `b'3'`: optogenetic light ON, pin 9;
- byte `b'2'`: optogenetic light OFF, pin 9.

This verifies only that Python successfully wrote the byte to the serial driver. It does **not**
verify that the Arduino received it, that pin 9 changed state, or that the physical light changed.

### `mating_detector_v7/gui.py`

Added:

- Yes/No parser for optogenetics;
- schedule parser and normalizer;
- duplicate-time and malformed-input rejection;
- minute-based schedule formatter;
- JSON metadata builder;
- active-monitor-mating verification helper;
- dynamic schedule popup;
- GUI fields and session locking;
- session-start validation;
- per-session optogenetic runtime state;
- valid-mating schedule handler;
- exact-time ON evidence gate;
- scheduled OFF handling;
- retry and bounded auditing for failed OFF commands;
- mating-end fail-safe OFF;
- illuminated-mating lookup that does not guess from a replacement current mating;
- same-mating rejoin handling during an ON interval;
- explicit `applied`, `skipped`, and `failed` transition states;
- fail-safe OFF if the post-ON monitor helper raises;
- session-stop and window-close OFF handling;
- JSON event audit and summary checkpoint integration.

### `mating_detector_v7/tests/test_optogenetic_schedule.py`

Added focused tests for:

- schedules with more than the old four-transition limit;
- minute-to-second conversion;
- duplicate/malformed schedule rejection;
- valid mating 6 turning ON at 8 minutes;
- the same mating turning OFF at 28 minutes;
- fail-safe OFF at an observed mating end;
- same-object mating rejoin during the ON interval;
- unselected valid mating suppression;
- JSON metadata shape;
- successful serial state changes;
- forced OFF writes;
- no false active state when the serial connection is closed;
- coalesced repeated OFF failures without stopping retries;
- failed scheduled OFF auditing and recovery;
- illuminated-event identity when a different current mating exists;
- one-time handling and fail-safe OFF after a monitor-helper exception;
- separate internal states for evidence skips and hardware failures.

### Launch scripts and documentation

Changed:

- `six_mating_vibration_optional_opto.sh`
- `run_main.sh`
- `CUSTOM_MATE.md`
- `JETSON_TEST.md`
- `docs/JETSON_RUN_GUIDE.md`

The launcher still:

- runs fixed 10 FPS;
- does not apply V4L2 exposure, gain, or white-balance controls;
- uses pair-only detection;
- permits any compatible `.pt` or Jetson-built `.engine` chosen in the GUI;
- keeps vibration and optogenetic choices independent.

## Schedule parsing and validation

The environment schedule parser accepts comma-, semicolon-, or newline-separated transitions.

Valid examples:

```text
8:on,28:off
8=on;28=off
8 on
0:off,2:on,4:off,6:on,8:off
```

Rules:

- times are interpreted as minutes;
- times must be finite and non-negative;
- states must be `on` or `off`, case-insensitive;
- two transitions cannot have the same time;
- transitions are sorted chronologically;
- runtime fields from the old `OptogeneticBlock` implementation are not retained when normalizing.

If the environment schedule is invalid during GUI construction, the program logs a warning and
falls back to `8:on,28:off`.

If the operator deletes every schedule row:

- an optogenetics-disabled experiment may still run;
- an optogenetics-enabled experiment is rejected at startup because it has no transitions.

## Session-start validation

Before an optogenetic session can start, the code checks:

1. the GUI setting is an unambiguous `Yes` or `No`;
2. the mating selection parses;
3. if count mode is active, no selected mating exceeds `Stop after`;
4. the schedule has valid, unique, non-negative transitions;
5. an enabled schedule contains at least one transition;
6. `PUNISHMENT_OUTPUTS_ENABLED` is enabled by the launch profile;
7. the shared Arduino controller reports a connected, open serial port.

If optogenetics is enabled and any hardware check fails, the experiment does not start.

Immediately before monitor/recording initialization, the GUI updates the optogenetic controller's
shared serial-port reference and sends a forced OFF command. If the serial port is open but that
OFF write fails, the experiment is aborted.

This initial OFF command exists to prevent a stale light state from a previous failed run.

## Runtime state

The GUI stores the configured schedule separately from per-session runtime state.

Important fields:

```text
session_optogenetics_enabled
session_optogenetic_mating_numbers
session_optogenetic_events
_optogenetic_transition_states
_optogenetic_interrupted_mating_ids
_optogenetic_active_mating_identity
_optogenetic_active_valid_number
```

`_optogenetic_transition_states` uses:

```text
(id(mating_object), transition_index) -> state
```

Possible transition states:

- `applied`
- `skipped`
- `failed`
- `superseded`

Python object identity is used only during the current process. It is not written as the public
experiment identity. JSON records use the mating's application `event_id`, `lineage_id`, and valid
mating number.

## Valid-mating selection

The scheduler does not select light output by raw/internal detector-event ID.

For the currently active mating, it calls the same helper used by the vibration customization:

```text
current valid mating number = valid ended mating count + 1
```

The intent is:

- discarded short detector events do not permanently consume a protocol number;
- discarded low-pair-evidence events do not permanently consume a protocol number;
- the number shown to the experimental protocol matches the count target rather than the monitor's
  raw event counter.

The current mating is necessarily provisional until it ends. The program cannot know with certainty
that it will pass all final validity filters in the future. At the ON time, the separate live
scheduled-stimulus evidence gate is therefore also required.

## Active-mating verification

`monitor.current_mating` can remain stale for one update after the tracker has moved the mating to
pending-end state. Therefore the scheduler does not trust that field alone.

`monitor_mating_is_active()` verifies that:

- the monitor has a current mating object;
- at least one tracker event remains active;
- `_event_map` maps that active tracker event to the same mating object.

This is why the light can be turned OFF on the same processed update in which the active tracker
event is removed, rather than waiting for `current_mating` to become `None` on the next update.

## ON-transition behavior

An ON transition is treated as a time-critical experimental event, not a reminder to fire later.

At the first processed frame at or after the scheduled time:

1. confirm that the current valid mating number is selected;
2. confirm the mating still has an active tracker event;
3. if configured, call `_current_mating_stimulus_evidence_failure()`;
4. require current live pair evidence;
5. require the configured recent evidence fraction;
6. write Arduino byte `b'3'`;
7. claim local light state ON only if the write succeeds;
8. record the decision in the session log and JSON audit;
9. arm the monitor's post-stimulus rejoin protection.

If the Arduino refuses the ON write, both the event and transition state are `failed`. The ON
transition is not retried because it is tied to its configured biological time.

If the ON write succeeds but the monitor's continuity helper raises, the GUI keeps the successful ON
audit, logs the exception once, and immediately attempts forced OFF. The overall transition state is
`failed`, so the same ON transition is not repeated on every frame.

If the evidence gate fails at the scheduled transition:

- the transition is recorded as skipped;
- it is not retried later merely because a pair box reappears;
- this avoids delivering a late stimulus to a stale or false mating event.

If multiple transitions have become due in the same processed frame, earlier unprocessed transitions
are marked `superseded`, and only the latest due state is applied. This prevents a long GUI stall from
briefly sending obsolete ON and OFF commands in sequence after the schedule has already advanced.

## OFF-transition behavior

OFF is a safety transition and is not subject to the pair-evidence gate.

At a scheduled OFF time:

- the GUI calls `stop_light(force=True)`;
- the Arduino OFF byte is sent even if local state already says OFF;
- success or failure is recorded in JSON;
- local active mating/light identity is cleared only after a successful write.

If the mating is inactive when an OFF transition becomes due, the code still sends the forced OFF
command. A failed OFF remains in state `failed` and is retried on later processed frames until the
write succeeds.

Consecutive copies of the same failed OFF are stored as one event with `first_session_time_s`,
`latest_session_time_s`, and `repeat_count`. This preserves the retry history without growing the
event list or forcing a full summary write at the frame rate.

## Mating-end behavior

If the monitor no longer has an active tracker event for the illuminated mating:

1. the GUI sends a forced OFF command;
2. it records `Mating ended; fail-safe light shutoff`;
3. it marks that mating object as interrupted during an ON interval;
4. it clears the active light/mating identity after a successful OFF.

The scheduler resolves the object whose identity was stored at light ON across active, pending,
completed, and discarded monitor events. It does not attach the OFF operation to a different mating
that has since become `monitor.current_mating`.

If this OFF write fails, the scheduler retains the illuminated identity and retries before processing
another mating's optogenetic schedule.

“Mating ended” here means the program's observed detector/monitor end, not a human observer's exact
physical end. Existing end grace, pair-coverage, separation, and rejoin logic determine when that
programmatic end is observed.

## Same-mating rejoin behavior

The existing monitor can decide that a recently ended pair is the same biological mating and resume
the same `MatingEvent` object.

If all of these conditions hold:

- the original ON transition was successfully applied;
- the light was forced OFF because the mating appeared to end;
- the monitor resumes the same mating object;
- the latest due schedule state is still ON;
- the scheduled OFF time has not yet been reached;
- the live pair-evidence gate passes;

then the GUI turns the light ON again and records:

```text
Same mating rejoined during its ON interval
```

If the original ON transition was skipped, a later rejoin does not cause a late first delivery.

This resume behavior is a design choice that needs biological/protocol review. See **Questions for
the reviewer**.

## Inactive and pending mating handling

While no active mating exists, the scheduler examines pending-end mating objects so transitions do
not silently become late.

For a selected pending mating:

- a newly due ON transition is marked skipped because no confirmed mating was active at its scheduled
  time;
- a newly due OFF transition sends the forced OFF command.

Pending matings are ordered by onset. Their provisional protocol numbers are assigned after the count
of finalized valid matings.

This pending-number heuristic is one of the most important areas to review. It is safe for the
one-pair rig's normal single-pending-mating case, but its behavior with multiple simultaneous pending
events needs deliberate testing.

## Session-stop and window-close behavior

When stopping a session, the optogenetic OFF path runs before:

- stopping the frame processor;
- final monitor export/finalization;
- Excel saving;
- closing the session log.

The stop audit attempts to include the active mating and valid mating number.

When closing the application:

1. a running experiment goes through the normal stop/save path;
2. the GUI sends another forced OFF command;
3. only then does `PunishmentController.disconnect()` close the shared serial port.

This reverses the unsafe prior order in which the serial port could close before the optogenetic OFF
command was attempted.

If OFF fails while local state is active, the GUI displays:

```text
LIGHT OFF FAILED - disconnect hardware
```

## Vibration independence

The GUI's `Vibrations = No` choice does not disable optogenetics.

Examples:

- vibration control: `Vibrations = No`, `Optogenetics = No`;
- optogenetics only: `Vibrations = No`, `Optogenetics = Yes`;
- vibration only: `Vibrations = Yes`, `Optogenetics = No`;
- combined protocol: both `Yes`.

Both controllers share the same Arduino serial port but use different command bytes/pins.

The launcher's global `FLY_MATING_PUNISHMENT_OUTPUTS=1` flag remains the master hardware-output
permission for both systems. The name is historical and potentially confusing.

## Interaction with mating continuity logic

After a successful light ON, the GUI calls:

```text
monitor._arm_post_stimulus_rejoin_protection(
    mating,
    session_time,
    source="optogenetic light",
)
```

This preserves the behavior of the old optogenetic implementation, which also armed post-stimulus
rejoin protection.

It does **not** continuously extend that protection for the full duration of a 20-minute light
interval. It is armed at the ON transition time.

It also does not create a `ScheduledPunishment` record on the mating, because optogenetics has a
separate top-level JSON audit. Any continuity code that specifically checks delivered punishment
records rather than the post-stimulus deadline may therefore treat optogenetics differently from a
vibration.

This interaction deserves close review because the rejoin protection was originally designed around
short vibration bouts rather than a long continuous light interval.

## JSON output

The summary JSON now contains a top-level `optogenetics` object:

```json
{
  "enabled": true,
  "mating_selection": [6],
  "mating_selection_basis": "valid_mating_order",
  "end_behavior": "force_off_at_observed_mating_end",
  "schedule": [
    {
      "time_into_mating_s": 480.0,
      "time_into_mating_min": 8.0,
      "light_on": true
    },
    {
      "time_into_mating_s": 1680.0,
      "time_into_mating_min": 28.0,
      "light_on": false
    }
  ],
  "light_active": false,
  "events": []
}
```

Each runtime event records:

```text
session_time_s
event_id
lineage_id
valid_mating_number
transition_index
time_into_mating_s
requested_light_on
result
reason
```

A coalesced failed command also records:

```text
first_session_time_s
latest_session_time_s
repeat_count
```

Possible event results include:

- `applied`
- `skipped`
- `failed`
- `superseded`

The session-summary checkpoint signature includes optogenetic event identity, result, reason, and
current light-active state, so a new decision triggers an immediate atomic JSON update. Retry-count
updates do not change that signature; the periodic checkpoint records them without rewriting the
whole summary on every failed frame.

Optogenetic events are not currently added to the Excel workbook.

## Expected scenarios

| Scenario | Expected result |
|---|---|
| Optogenetics = No | Light remains OFF; vibration settings behave independently |
| Yes, valid selection = 6, current mating = 5 | No light |
| Yes, valid selection = 6, mating 6 reaches 7:59 | Light OFF |
| Mating 6 reaches 8:00 with valid live evidence | Send `b'3'`, light ON |
| Mating 6 reaches 8:00 without current/recent pair evidence | Record skipped; never fire late |
| Mating 6 remains active through 28:00 | Send `b'2'`, light OFF |
| Mating 6 ends at 17:00 | Send `b'2'` immediately; do not wait until 28:00 |
| Same mating rejoins at 17:10 before 28:00 | Reapply ON after evidence gate |
| Different/new mating appears after illuminated mating ends | Do not resume previous light |
| Same mating rejoins after 28:00 | Stay OFF |
| Session stopped while light ON | Send OFF before recorder/export teardown |
| Window closed while light ON | Normal stop/save, then forced OFF before serial close |
| Arduino missing and Optogenetics = Yes | Refuse to start experiment |
| Arduino missing and Optogenetics = No | Permit session without optogenetic output |
| ON and OFF both overdue after a long processing stall | Mark old ON superseded; apply latest OFF |
| Scheduled OFF serial write fails | Record failed, retain active identity, and retry |
| The same OFF fails on 100 frames | Keep one failed event with `repeat_count: 100` |
| A different mating becomes current while the old light is on | Turn off and audit against the old illuminated mating |
| Post-ON continuity helper raises | Record ON once, attempt fail-safe OFF, and do not repeat ON |
| Selected mating number exceeds positive Stop after target | Refuse to start |

## Automated tests

From the repository root:

```bash
/opt/anaconda3/bin/python -m pytest -q
```

Expected at the current reliability checkpoint:

```text
115 passed
```

From the extracted release folder:

```bash
/opt/anaconda3/bin/python -m pytest -q
```

Expected at the current reliability checkpoint:

```text
82 passed
```

Focused optogenetic tests:

```bash
/opt/anaconda3/bin/python -m pytest -q \
  mating_detector_v7/tests/test_optogenetic_schedule.py
```

Expected:

```text
12 passed
```

Static checks:

```bash
python3 -m py_compile \
  mating_detector_v7/config.py \
  mating_detector_v7/hardware.py \
  mating_detector_v7/gui.py

bash -n run_main.sh six_mating_vibration_optional_opto.sh
git diff --check
```

## What automated tests do not prove

The tests do not prove:

- the Tk popup renders correctly on the Jetson display;
- the scrollable dynamic transition rows remain usable at all Jetson display resolutions;
- the Arduino firmware still maps `3` and `2` to the expected physical pin states;
- the serial byte reaches the Arduino rather than only the OS serial buffer;
- the light physically turns ON or OFF;
- simultaneous vibration and optogenetic commands cannot interfere electrically;
- a USB/serial disconnect during a 20-minute ON interval can be recovered safely;
- the Jetson's GUI/frame loop reaches the transition closely enough to the requested biological time;
- the detector's observed mating end matches human ground truth;
- the correct valid mating number is assigned in every multi-pending-event edge case;
- the light-resume-after-rejoin policy matches the intended biological protocol;
- power loss or a hard process kill leaves the light OFF;
- optogenetic operation with the package's stable monitor has been exercised on real live footage.

## Review risks

### 1. Dead legacy optogenetic scheduler remains in `monitor.py`

The old method `check_optogenetic_blocks()` still exists in both monitor variants, and monitor
confirmation still resets `OptogeneticBlock.started` fields.

The new GUI no longer calls that legacy scheduler. However:

- configured blocks are still passed into the monitor constructor;
- the optogenetic controller is still passed into `monitor.update()` for signature compatibility;
- a future edit could accidentally call both schedulers and duplicate or conflict with commands.

Recommended review:

- determine whether the legacy method and block-runtime resets can be removed or explicitly
  deprecated;
- consider passing no optogenetic blocks into the monitor now that the GUI owns scheduling;
- add an assertion or architecture boundary preventing dual scheduling.

### 2. Pending-mating valid-number heuristic

Inactive pending matings are assigned provisional numbers using:

```text
number of finalized valid matings + pending order
```

This is appropriate for the expected one-pair, one-pending-event rig. It is less certain with:

- multiple pending events;
- a pending event that will later be discarded;
- a new current mating while an older pending event remains unresolved;
- unusual transition-handoff behavior.

The reviewer should build synthetic tests for these cases.

### 3. Re-enabling light after a same-mating rejoin

Current behavior turns the light OFF when the program observes an end, but can turn it back ON if the
monitor later declares the same biological mating resumed during the scheduled ON interval.

Two plausible protocol interpretations exist:

1. **Continuity interpretation:** rejoin means the apparent end was detector dropout, so restore the
   intended 8-28 minute exposure.
2. **Strict-end interpretation:** once an observed end causes OFF, never turn ON again for that
   mating, even if the monitor rejoins it.

The current implementation uses interpretation 1. This needs explicit experimental confirmation.

### 4. Long light interval versus short post-stimulus protection

Post-stimulus rejoin protection is armed only when ON begins. A 20-minute light exposure is much
longer than the configured short post-stimulus continuity interval.

Review whether:

- protection should be re-armed periodically while the light is active;
- protection should be armed at OFF instead;
- optogenetics should not alter rejoin protection at all;
- the continuous exposure requires its own continuity policy.

Changing this can alter mating count logic, so it must be validated on held-out recordings.

### 5. Serial write is not physical acknowledgement

`serial.write()` success only means the byte entered the serial stack. There is no Arduino ACK.

Possible improvements:

- Arduino responds with `OPTO_ON_ACK` / `OPTO_OFF_ACK`;
- Python waits for ACK with a short timeout;
- firmware sends periodic state reports;
- a physical photodiode or current sensor verifies the light;
- firmware has a watchdog that defaults pin 9 OFF if host heartbeats stop.

The watchdog is the strongest protection against process crash, USB failure, or Jetson power loss
while the light is ON.

### 6. Shared serial port has no explicit lock

Punishment and optogenetic controllers share one serial object. The current GUI calls their writes
from the GUI thread, so commands are effectively serialized today.

A future threaded actuator change could interleave writes. A shared serial command dispatcher or
lock would make this invariant explicit.

### 7. Exact transition time depends on processed-frame timing

“8 minutes” means the first processed GUI frame whose monitor session time is at least 480 seconds.

If the GUI stalls:

- the transition occurs late by the stall duration;
- if several transitions are overdue, only the latest state is applied.

This is safer than replaying obsolete commands, but reviewers should confirm whether the protocol
requires a maximum permissible timing error and whether missed ON intervals should invalidate a run.

### 8. `start_light()` returns success immediately if already active

If local state is already active, `start_light()` returns `True` without another serial write.

This avoids redundant commands, but the reviewer should confirm:

- the active state always belongs to the same selected mating;
- a stale local ON cannot be mistaken for a newly applied transition;
- periodically reaffirming ON is not required by the hardware.

### 9. OFF failure and application close

If OFF fails, local state remains active and the GUI warns the operator. On window close, the program
attempts OFF before closing serial, but there is no infinite retry or hardware acknowledgement.

The reviewer should decide whether a failed OFF should:

- block application shutdown;
- retry a fixed number of times;
- display a modal emergency warning;
- require operator confirmation;
- trigger a firmware watchdog/reset.

### 10. Summary schema version

The top-level JSON gained an `optogenetics` object, but `summary_version` remained `2`.

Review whether downstream consumers require:

- a version bump;
- backward-compatible optional-field handling;
- optogenetic events in Excel;
- optogenetic events attached to each mating rather than only at the top level.

### 11. Private monitor API use

The GUI calls private monitor methods:

- `_current_mating_stimulus_evidence_failure()`
- `_arm_post_stimulus_rejoin_protection()`

This was chosen because both monitor variants already provide them. It couples the GUI to monitor
internals.

Consider promoting these to a documented public interface.

### 12. No light intensity control

The implementation controls only digital ON/OFF timing. It does not control:

- intensity;
- PWM duty cycle;
- wavelength;
- ramping;
- multiple light channels.

If “customizable optogenetics” is later interpreted to include intensity, the Arduino protocol and
GUI need an explicit extension rather than overloading the current state schedule.

### 13. General scheduler exceptions still rely on session-stop cleanup

The reviewed post-ON monitor-helper exception now triggers an immediate fail-safe OFF and cannot
repeat ON handling every frame.

The live frame loop still has a broader `try/except` around `_handle_optogenetic_schedule()`. An
unexpected exception outside the guarded helper is logged and processing continues; that outer
handler does not itself force OFF. A future safety pass should decide whether every unexpected
scheduler exception should:

- attempt OFF immediately;
- invalidate and stop the experiment;
- display a modal warning that requires operator action.

This decision should be paired with a test that injects an exception while the controller is active.

### 14. Hardware ON failure is now labeled `failed`

`_apply_optogenetic_on()` returns `applied`, `skipped`, or `failed`.

- an evidence-gate rejection is `skipped`;
- a serial/hardware refusal is `failed`;
- a successful ON followed by a continuity-helper exception ends in `failed` after fail-safe OFF.

The public JSON event and internal transition-state map now agree. These time-critical ON decisions
remain one-shot rather than firing late.

### 15. Rejoin evidence failures are not audited until success

For a same-mating rejoin during an ON interval, an evidence failure causes the scheduler to wait and
retry on later frames. Unlike the original scheduled ON decision, that temporary failure is not
recorded because the call has no transition index.

Review whether the desired behavior is:

- retry until evidence is valid;
- stay permanently OFF after the observed end;
- record every retry;
- record only the first blocked-resume reason;
- impose a resume timeout.

### 16. The scheduler is large and embedded in the GUI class

The per-mating optogenetic state machine currently lives inside `MainApplication`. This made it easy
to reuse GUI session state and logging, but it increases coupling and makes headless integration tests
harder.

Consider extracting a dedicated `OptogeneticScheduleRunner` with:

- explicit inputs for current mating, valid number, active state, evidence, and session time;
- explicit output commands/events;
- no Tk dependencies;
- deterministic state-transition tests;
- one GUI adapter and one offline/replay adapter.

## Questions for the reviewer

1. Does “until the mating ends” mean permanent OFF after the first observed end, or should a
   detector-confirmed same-mating rejoin restore the light during the remaining ON interval?
2. Should a light ON transition arm vibration-derived post-stimulus rejoin protection?
3. If so, should that protection last from ON, OFF, or the full continuous light interval?
4. Is the valid-mating-number calculation correct when there is more than one pending event?
5. Should an enabled optogenetic session refuse to start unless vibrations are also enabled, or is
   the current independent behavior correct?
6. Should the master flag be renamed from `PUNISHMENT_OUTPUTS_ENABLED` to a neutral actuator-output
   name?
7. Should a failed OFF prevent the program from closing?
8. Does the Arduino firmware have a fail-OFF watchdog?
9. Does firmware confirm receipt of `2` and `3`?
10. Should every ON interval have both an explicit ON and OFF transition, or is mating-end shutdown
    sufficient for open-ended schedules?
11. Should session auto-stop wait for a scheduled optogenetic OFF, or is mating-end/session-stop OFF
    sufficient?
12. Should optogenetic decisions appear in the Excel file?
13. Should an ON transition that is only a few frames late because of normal processing jitter still
    be considered valid?
14. What maximum timing deviation is acceptable?
15. Should the GUI provide a manual `Test light ON/OFF` button before an experiment?
16. Should any scheduler exception automatically invalidate and stop the experiment?
17. A failed ON is now recorded as `failed`; should that failure also abort the experiment?

## Additional tests to consider

Add tests for:

1. two pending matings with one later discarded;
2. a pending mating and a different current mating;
3. same mating rejoin after the OFF transition;
4. different mating object near the same location during the old mating's ON interval;
5. multiple overdue transitions after a simulated 30-minute processing jump;
6. schedule beginning with `0:on`;
7. schedule beginning with `0:off`;
8. alternating ON/OFF/ON/OFF transitions;
9. session stop on the exact ON frame;
10. session stop on the exact OFF frame;
11. count auto-stop while the light is ON;
12. Arduino disconnect immediately before ON;
13. Arduino disconnect while ON;
14. simultaneous vibration and optogenetic transition;
15. summary JSON write immediately after every light event;
16. package monitor integration using real `V7MatingMonitor` objects rather than only fakes;
17. Tk popup add/remove/scroll behavior under the Jetson's display resolution;
18. backwards compatibility for old summaries without `optogenetics`;
19. an unexpected outer scheduler exception while the light is active;
20. rejoin evidence failure and retry/timeout semantics.

## Hardware validation

Perform a short Jetson bench test before biological use.

### Bench setup

- disconnect or shield flies if needed;
- connect the actual Arduino and optogenetic light;
- point a camera or photodiode at the light;
- use a shortened test schedule such as `0.1 min ON, 0.2 min OFF`;
- select a known test mating or a controlled synthetic/recorded trigger if available.

### Required observations

1. GUI starts only when Arduino is connected and Optogenetics is Yes.
2. `b'3'` produces physical light ON.
3. `b'2'` produces physical light OFF.
4. the light status label matches physical state;
5. an observed mating end turns the light OFF before the scheduled OFF;
6. `Stop & Save` turns it OFF immediately;
7. closing the window turns it OFF before serial disconnect;
8. unplugging USB while ON produces a visible error and a safe hardware state;
9. vibration commands and light commands do not interfere;
10. `_summary.json` contains the expected selection, schedule, and event timestamps.

### Timing validation

Compare:

- configured mating-relative transition time;
- monitor mating onset in JSON;
- optogenetic event `session_time_s`;
- video frame timestamp;
- measured physical light transition.

The physical transition error should be quantified rather than assumed.

## Review workflow

1. Review the feature history and current diff:

   ```bash
   git log --oneline -- mating_detector_v7/gui.py mating_detector_v7/hardware.py
   git diff stable-live-lineage..main -- \
     mating_detector_v7/config.py mating_detector_v7/gui.py mating_detector_v7/hardware.py
   ```

2. Trace these functions in order:

   ```text
   parse_optogenetic_schedule
   OptogeneticConfigPopup
   MainApplication._toggle_live_mode
   MainApplication._handle_optogenetic_schedule
   MainApplication._apply_optogenetic_on
   MainApplication._force_optogenetic_off
   OptogeneticController.start_light
   OptogeneticController.stop_light
   MainApplication._write_session_summary
   ```

3. Inspect the legacy monitor scheduler:

   ```text
   V7MatingMonitor.check_optogenetic_blocks
   ```

4. Run canonical and package tests.
5. Add the missing edge-case tests above.
6. Compare both monitor versions.
7. Perform the physical Jetson test.
8. Review one full `_summary.json` and `.log`.
9. Only then approve the feature for an unattended experiment.

## Acceptance criteria

An improved implementation should demonstrate:

- no ON command for an unselected or invalid mating;
- no late first ON after a scheduled-time evidence failure;
- no light remaining ON after scheduled OFF, observed mating end, session stop, or window close;
- stable valid mating numbering;
- no interaction with vibration selection unless explicitly configured;
- no duplicate scheduler path;
- auditable timestamps and reasons;
- deterministic behavior across rejoin;
- explicit handling of serial failure;
- real physical verification on the Jetson;
- regression tests covering every discovered failure mode.
