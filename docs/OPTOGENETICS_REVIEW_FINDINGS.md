# Optogenetics reliability review

This is the companion to
[`OPTOGENETICS_IMPLEMENTATION_REVIEW.md`](OPTOGENETICS_IMPLEMENTATION_REVIEW.md).
The implementation review explains the complete scheduler. This file records five defects found in
the first logic review, how they were reproduced, and how the code now handles them.

## Review result

All five reported defects were real. Each one was reproduced against the shipped scheduler before
the fix and then covered by a focused regression test.

| Finding | Before the fix | Current behavior |
|---|---|---|
| Repeated failed mating-end OFF | 100 frame updates produced 100 JSON events and 100 OFF attempts | The 100 attempts remain, but one failed event stores `repeat_count: 100` and the first/latest attempt times |
| Failed scheduled OFF | No OFF event was written and no retry state was retained | The failure is recorded, state is `failed`, and OFF is retried until it succeeds |
| Illuminated mating identity | OFF could be attached to a new `current_mating` instead of the mating whose light was on | The scheduler resolves the stored illuminated identity across active, pending, completed, and discarded application events |
| Monitor helper exception after ON | 100 frame updates produced 100 repeated ON records and 100 exceptions | ON is handled once, the helper is guarded, and a fail-safe OFF is attempted |
| Arduino ON refusal | JSON said `failed`, but internal transition state said `skipped` | JSON and internal state both say `failed`; an evidence rejection still says `skipped` |

The repository suite passes `115` tests, including `12` tests in
`mating_detector_v7/tests/test_optogenetic_schedule.py`.

## Fix 1: coalesce a continuing OFF failure

The scheduler must keep trying to turn the light off after a failed serial write. Retrying at the
frame rate is intentional; appending a new audit event on every retry is not.

`_record_optogenetic_event()` now combines consecutive copies of the same failed command into one
record:

```text
first_session_time_s
latest_session_time_s
repeat_count
```

The first failed command still causes an immediate summary checkpoint. Changes to the retry count do
not change the checkpoint signature, so they do not force a complete JSON rewrite on every frame.
The normal periodic checkpoint still captures the updated count and latest attempt time.

## Fix 2: audit and retry scheduled OFF failures

`_force_optogenetic_off()` now records a scheduled OFF transition whether the serial write succeeds
or fails. Its caller stores the same result in `_optogenetic_transition_states`.

A failed OFF transition remains eligible for retry. A later successful retry adds an `applied` event
after the coalesced failure record and clears the local illuminated-mating identity.

## Fix 3: keep OFF attached to the illuminated mating

The scheduler stores the Python identity of the mating object when light turns on.
`_resolve_illuminated_mating()` uses that identity to search:

- `monitor.current_mating`;
- the monitor event map;
- pending-end records;
- completed matings;
- discarded matings.

The scheduler no longer assumes that a new `monitor.current_mating` is the mating whose light is on.
This keeps the OFF audit, interruption marker, and possible same-mating rejoin attached to the
original application event.

## Fix 4: fail safely when the continuity helper raises

After a successful ON command, the GUI asks the monitor to arm its post-stimulus rejoin protection.
That private helper can raise independently of the serial write.

The call is now guarded. If it raises:

1. the successful ON write remains in the audit;
2. the exception is logged once;
3. the GUI immediately attempts a forced OFF;
4. the ON transition is marked `failed` as a complete scheduling operation;
5. the same ON transition is not run again on every frame.

If the emergency OFF also fails, later frames retry OFF and coalesce the repeated failure records.

## Fix 5: keep `failed` separate from `skipped`

`_apply_optogenetic_on()` now returns one of three explicit verdicts:

- `applied`: the ON byte was written successfully and the follow-up safety work completed;
- `skipped`: the live pair-evidence gate rejected this time-critical transition;
- `failed`: the Arduino write failed or the post-ON safety helper failed.

The transition-state map and JSON audit now use the same verdict. Scheduled ON remains a one-time
decision: neither an evidence skip nor a hardware failure is fired late on a later frame.

## Regression tests

The five tests added for this review are:

- `test_repeated_failed_mating_end_off_is_coalesced_but_keeps_retrying`
- `test_failed_scheduled_off_is_recorded_and_retried_until_applied`
- `test_mating_end_off_resolves_the_illuminated_mating_not_new_current_mating`
- `test_monitor_helper_exception_records_once_and_forces_light_off`
- `test_on_transition_state_distinguishes_evidence_skip_from_hardware_failure`

Run them with:

```bash
/opt/anaconda3/bin/python -m pytest -q \
  mating_detector_v7/tests/test_optogenetic_schedule.py
```

## One protocol choice remains

The first ON transition still uses a one-shot evidence gate. If live pair evidence fails on the first
processed frame at or after 8:00, the program records `skipped` and does not turn the light on later.

That behavior avoids delivering a late stimulus to a stale or false mating. It can also forfeit the
entire planned exposure because of a brief detector miss at exactly 8:00. Changing it requires an
experimental rule, such as an allowed retry window and maximum delay. It should not be changed as a
software cleanup without choosing that rule first.

## What software tests do not prove

The tests are logic-only. They do not prove:

- that the Arduino received a byte accepted by the operating-system serial buffer;
- that pin 9 or the physical light changed state;
- that a USB disconnect leaves the light off;
- that transition timing stays within the required tolerance under Jetson load;
- that vibration and light commands cannot interfere electrically.

Use [`JETSON_TEST.md`](JETSON_TEST.md) for the physical bench test. In particular, verify the
scheduled OFF, mating-end OFF, **Stop & Save**, and USB-failure cases before an unattended
optogenetic experiment.
