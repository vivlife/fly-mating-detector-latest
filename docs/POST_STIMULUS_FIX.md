# How post-stimulus mating continuity evolved

This note records why the monitor protects a mating during vibration and how later tracker handoffs
are attached to the same application event. It is historical context for the current state machine,
not a second operating guide.

## Original failure

In several recordings, vibration briefly removed or displaced the pair-model box. The monitor
accepted that dropout as an end. When the box returned, normal persistence confirmed it as a new
mating with:

- a new application mating number;
- a new onset;
- a new stimulus schedule.

The same biological mating could therefore receive a second vibration several minutes later.

Mating41 showed the sequence clearly:

```text
12:28:19  Mating 3 confirmed, onset 36:17
12:31:11  Vibration delivered and continuity armed
12:31:37  Pair box lost; application mating 3 moved toward end
12:31:46  Returning box confirmed as mating 4
12:32:11  Original application mating finalized with no rejoin
```

The time window already existed, but the returning box was farther away than the ordinary
same-mating radius. A longer time window alone could not repair a distance rejection.

## Bounded post-stimulus radius

During post-stimulus continuity, a returning persistent box may use
`POST_STIMULUS_REACQUIRE_FL`, currently 20 calibrated fly lengths. The rule runs before new
confirmation. A qualifying box resumes the stimulated application mating instead of becoming a
new one.

The radius is temporary and bounded:

- it applies only to the stimulated mating;
- it applies only during post-stimulus continuity;
- a box beyond the bound remains separate;
- ordinary later rejoins use the tighter normal limits.

This preserves the original onset, count, valid-order position, and delivered-stimulus record.

## Hard lock during the physical bout

The first radius fix acted after an event had already moved into pending rejoin. Later live sessions
showed that the pair could be split while the relay was still pulsing.

The monitor now arms a hard lock as soon as the relay accepts a bout. The planned lock covers:

```text
relay bout duration + POST_STIMULUS_HARD_LOCK_PADDING_SECONDS
```

The GUI follows the actual nonblocking relay state and replaces the provisional deadline with:

```text
observed relay completion + padding
```

For ten 500 ms pulses separated by nine 500 ms pauses, the planned bout is 9.5 seconds. With the
current three-second padding, the mating is protected for about 12.5 seconds from relay start.

While locked:

- automatic pair-loss exits are held;
- stimulus-corrupted missing frames do not lower lifetime pair-evidence validity;
- a displaced box may reattach within the temporary radius;
- the application mating object and stimulus history remain unchanged.

After the lock, the ordinary persistence, end, and pending-rejoin rules resume.

`mating_detector_v7/tests/test_stimulus_hard_lock.py` protects this behavior.

## Chained rebounds

Mating41 dropped out more than once after one vibration. Its box returned inside the original
continuity window, disappeared again, and returned just after that first deadline.

A protected resume now re-arms post-stimulus continuity from the resume time. This handles repeated
displacement while the pair settles:

```text
stimulus → dropout → protected resume → dropout → protected resume
```

Continuity does not stay open forever. It expires when the pair no longer returns within the bounded
window.

`mating_detector_v7/tests/test_post_stimulus_reacquire.py` covers the bounded radius and chained
rebound cases.

## Tracker-lineage handoff

Mating91 and mating93 exposed a later problem. A replacement tracker candidate could already be
visible near the active mating, but its relationship to that application mating was lost when the
old tracker event ended.

The monitor now captures a bounded candidate-to-mating lineage while both tracker events coexist. If
the replacement later passes persistence, it can resume the existing application mating.

A separate short-gap rule covers an unseparated replacement that begins within three seconds of the
observed end and within eight fly lengths. This rule is deliberately narrow:

- positive separation disables it;
- later candidates use ordinary rejoin rules;
- stale lineages are released when their host finalizes.

The application event records `lineage_id` and `tracker_event_history` so the handoff can be audited.
A per-lineage delivered-timepoint guard prevents the same schedule point from commanding the relay
twice.

Regression coverage lives in:

- `mating_detector_v7/tests/test_mating_lineage_continuity.py`;
- `mating_detector_v7/tests/test_offline_punishment_replay.py`;
- `mating_detector_v7/tests/test_replay_jetson_stimuli.py`.

## Historical stimulus replay

`tools/run_mating91_93_stimulus_replay.cmd` replays the human mating starts and physical Jetson
vibration times stored in `tools/mating91_93_ground_truth_and_jetson_stimuli.csv`.

Historical physical stimuli arm the same freeze and continuity state through
`observe_external_stimulus()`. They remain separate from outputs predicted by the current algorithm.
This lets the report detect a duplicate predicted vibration instead of treating the historical pulse
as a current success.

## Audit note for older sessions

In some historical sessions, shutdown coalesced a split fragment into the previous mating without
copying every punishment record into the older summary schema. The session `.log` still recorded the
physical relay bout.

For old-session hardware audits, use both:

- `.log` lines for controller starts and completions;
- `_summary.json` for the application-event state available in that schema.

Current session summaries preserve active, pending, discarded, and delivered-output information more
completely, but the log remains the direct software record of controller activity.

## Invariants to preserve

Any future continuity change should keep these rules:

1. One delivered bout belongs to one application mating.
2. A tracker ID change does not create a biological mating by itself.
3. A resumed mating keeps its original onset and valid-order position.
4. Stimulus-specific distance widening remains bounded in time and space.
5. Rejoin runs before new confirmation.
6. A genuinely separate pair outside the continuity bounds remains eligible for a new mating.
