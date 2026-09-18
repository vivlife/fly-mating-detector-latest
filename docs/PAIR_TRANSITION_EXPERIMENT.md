# Pair-transition experiment

This is an optional A/B profile for a specific pair-only failure: an old tracker lineage remains
attached to an application mating while a persistent new pair appears elsewhere. The normal live
launchers do not enable it.

Run it with:

```bash
./run_pair_transition_experiment.sh
```

The script keeps the base 10 FPS settings, model threshold, vibration lock, rejoin rules, and
120-second valid-duration floor. It changes only the transition-handoff rule described below.

## Transition rule

A persistent candidate may replace an active mating only when every condition is true:

1. The active mating has existed for at least 120 seconds.
2. Its own pair-box anchor has been absent for at least two seconds.
3. The candidate passes the normal eight-second persistence gate.
4. The candidate is more than eight calibrated fly lengths from the old anchor.
5. The old mating is not hard-locked by a vibration.
6. The old mating is not inside post-stimulus continuity.

The old mating ends at the candidate's retrospective onset. The candidate then becomes the next
application mating with a new valid-order position and stimulus schedule.

The JSON records:

- `end_method: "transition"` on the old event;
- `transition_successor_app_id` on the old event;
- `transition_from_app_id` on the new event.

Candidates within eight fly lengths continue through the ordinary lineage and rejoin paths. This
keeps the bounded tracker-handoff behavior used for mating91 and mating93.

## What this rule cannot fix

The rule needs a persistent pair-model box. It cannot recover a mating the model never detects.

It also does not lower the 120-second valid-duration floor. Control3 contains a human-scored
60-second mating, but mating91 contains a known 69.6-second false event with stronger pair evidence.
Lowering the global floor would therefore trade one recovered event for a known false count. Short
ambiguous events remain in `discarded_matings` for review and retraining.

At the recorded 0.35 confidence threshold, targeted replays did not recover Control3's missing
3/4, 5/6, or 9/10 transitions. The stable baseline and transition-handoff profile produced the same
events in those windows. The same replays did not add duplicate outputs to mating91 or mating93.

This profile is therefore isolated for comparison. It is not the default live fix for Control3.

## Run the 5070 comparison

Put the exact Control3, mating91, and mating93 videos in one Windows folder. From an activated
`pytorch_env` in the repository root, run:

```bat
tools\run_pair_transition_5070_compare.cmd "C:\Users\crick\Downloads"
```

The first pass infers each video once and saves a JSONL detection cache. The tool then sends those
same detections through:

- `stable_baseline`;
- `transition_handoff`.

It uses the calibration recorded for each Jetson session and writes:

```text
pair_transition_control3_mating91_93_5070\
  pair_transition_replay_events.csv
  pair_transition_replay_scores.json
```

The command defaults to `WITHOUT.pt`, 10 FPS, and pair confidence 0.35. To select another compatible
model and FPS, pass them as the second and third arguments:

```bat
tools\run_pair_transition_5070_compare.cmd "C:\Users\crick\Downloads" "C:\path\to\model.engine" 10
```

Keep the stable live profile unless the transition variant recovers held-out true matings without
adding false events or duplicate stimuli on the continuity cases.
