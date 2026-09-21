# Why the every-other-mating vibration keeps misfiring (ov1-ov7)

Written 2026-07-28. Sources: the seven `ov*_summary.json` + `ov*.log` files from the Jetson,
checked against your hand scoring in `vib_every_other_mate_ov.xlsx`.

## Short answer

You're right that it's the model. But the reason a small model error turns into a ruined
session is the program, and that part is a two-line config change.

The detector is good almost all the time: across the 70 matings you hand-scored, it held a
pair box over 98.1% of the real mating time, and its count matched yours exactly on 68 of
them. It is not broadly broken.

What it does do, a few times per session, is go completely blind for one to two minutes
while the pair is still mating. When that happens the program ends the mating, counts it,
and then counts the second half as a *new* mating. That single extra count flips the
odd/even parity for every mating afterwards, which is why you see a skip followed by a
double. It also restarts the 8-minute clock, which is why ov7 fired at 15.5 minutes.

So: the model needs retraining on the blind spots, and until then the program's 18-second
recovery window is far too short to ride out a 2-minute blackout.

## What actually happened, mating by mating

Every protocol error in the six sessions you hand-scored. Nothing else went wrong.
(ov8 has a log but no row in the sheet, so it isn't checked here.)

| Session | true # | What you saw | What actually caused it |
|---|---|---|---|
| ov4 | 6 | no vibration | The male dismounted at 7:52, before the 8:00 mark. Not a program error — your sheet already says "end early". |
| ov5 | 11 | no vibration | Model went blind for 2:12, then 0:58, then 0:39 inside one 15:59 mating. It made 4 separate records; the one that counted died at 5:35, before the 8-minute mark. |
| ov5 | 17 | no vibration | Mating truly lasted 4:30. Not a program error. |
| ov6 | 9 | no vibration | A phantom mating at 4:49:40 stole protocol number 9, so the program called this one #10. Even number, odd schedule, not selected. |
| ov6 | 10 | vibration when there shouldn't be one | Same parity flip. The program called it #11, which the odd schedule does select. |
| ov7 | 5 | vibration at 15.5 min | A 1:46 blackout split the mating in two. Fragment 2 became count #6 (even, so selected) and started a fresh 8-minute clock. 8:00 into fragment 2 is 15:45 into the real mating. |

Five real errors out of roughly 35 vibration opportunities. That is about a 7% per-mating
error rate, not the "more than half" it feels like — but the feeling is correct, because
one count error poisons every mating after it. ov7 broke at mating 5 of 5, ov4 at 6 of 14,
ov6 at 9 of 13, ov5 at 11 of 19. You lose roughly half of each session to a single early
mistake. **That amplification, not the error rate, is the thing worth fixing first.**

## The two model failures

### 1. It goes blind mid-mating

Nine times across the scored matings, the model stopped producing a pair box in the middle
of a mating that was still going. Eight of those gaps were longer than the program's
18-second recovery window:

```
ov5 true#11   2:12      ov5 true#11   0:39
ov7 true#5    1:46      ov5 true#14   0:36
ov6 true#9    1:22      ov2 true#6    0:32
ov6 true#9    1:17      ov5 true#11   0:58
```

This is your hypothesis, confirmed. The gaps cluster in the late, long matings, and both
records on either side of a gap have high confidence (0.94 and 0.96 across the ov7 split).
The model isn't degrading gradually — it recognizes the pair, then hits a posture it has
never seen and outputs nothing at all, then picks it up again.

There's a second piece of evidence for how often this happens at a smaller scale: the
program logged 96 successful recoveries across these six sessions, at a median gap of 11.3
seconds. So the model drops the pair for ~10 seconds well over a hundred times per night.
The recovery window absorbs those. It's only the 30-second-plus blackouts that break through.

### 2. It hallucinates a mating that isn't happening

Two records in ov6 counted as valid matings with nothing under them in your scoring:

- event 17 at 4:49:40, lasting 5:33, pair evidence 0.90
- event 25 at 8:08:09, lasting 13:03, pair evidence 0.76

Each added +1 to the protocol count. The first is what broke ov6 at mating 9. The second
flipped parity back, which is the only reason matings 11-13 look correct.

One caveat you should settle with your own eyes: I can't tell from the logs whether these
are model false positives or real matings your scoring missed. Event 17's numbers (5:33
long, 0.90 evidence) sit inside the range of your confirmed real matings (4:18 to 19:42
long, 0.86 to 0.99 evidence), so it's genuinely ambiguous. Event 25 at 0.76 is below every
confirmed real mating, so that one looks like a false positive. Both are worth two minutes
of scrubbing — the fix is different depending on the answer.

Worth knowing: **you cannot filter these out by duration.** The phantoms are 5:33 and 13:03;
your real matings run 4:18 to 19:42. Raising the 4-minute validity floor would throw away
real matings before it caught a phantom.

## Why the program turns a 2-minute blackout into a ruined session

Three settings interact, all from `run_main.sh`:

- `FLY_MATING_PAIR_COVERAGE_END=1` with a 50-second window at 70%. A mating ends when the
  pair box is missing from more than 30% of a rolling 50-second window. This is the only
  end condition in pair-only mode.
- `FLY_MATING_REJOIN_SECONDS=18`. After an end, a returning box within 18 seconds and 6 fly
  lengths reattaches to the *same* mating record, so no new count and the 8-minute clock
  keeps running. Past 18 seconds the mating is finalized for good.
- The protocol number is `ended_mating_count() + 1`. Every valid completed mating consumes
  one number, and there is no way to correct it mid-session.

So a 106-second blackout in ov7 produced: mating ends → 18-second window expires → finalized
and counted → pair reappears → confirmed as a brand-new mating → count goes to 6 → 6 is even,
the schedule selects it → new 8-minute clock → buzz at 15:45.

The logic itself is fine. It's calibrated for a model that blinks for 10 seconds, not 2 minutes.

## What to do

### 1. Raise the recovery window (do this first, it's 20 minutes of work)

The measurement that makes this safe: the longest blackout inside a real mating was 2:12,
and the shortest real gap between two matings, across 64 observed gaps, was 3:30. Those two
populations don't overlap.

In `run_main.sh`:

```bash
export FLY_MATING_REJOIN_SECONDS=150     # was 18
```

150 seconds bridges every blackout you've recorded and still sits a minute below the
shortest real inter-mating gap. The 6-fly-length distance check still applies, so a new
mating that starts somewhere else in the arena won't be absorbed.

Be honest about the margin: 132 seconds versus 210 seconds is only 1.6x. This trades a
split risk for a merge risk. Two matings of the same pair, back to back within 2.5 minutes,
would now merge into one count. That never happened in these seven sessions, but it's the
failure mode to watch for. Run it offline against the ov5/ov6/ov7 videos before trusting it live.

### 2. Turn the weak-box safety net back on

`FLY_MATING_PAIR_SUSTAIN_CONF` is currently 0.35, the same as `PAIR_CONF`. When they're
equal the sustain path in `monitor.py` is dead code (`_event_has_live_pair_evidence`, line 309).
There's an already-built mechanism for exactly your failure mode and it's switched off.

```bash
export FLY_MATING_PAIR_SUSTAIN_CONF=0.10   # was 0.35
```

Confirming a *new* mating still needs 0.35, so this can't create new phantoms. It only lets
an already-confirmed mating stay alive on a weak detection — which is precisely what a male
in a strange posture produces. Note that it also loosens the evidence gate that has to pass
before a vibration fires, which I'd call the right trade, but you should know it's happening.

### 3. Retrain — `harvest_blind_gaps.py` does the extraction

Sample inside the blackout gaps themselves, not across the whole mating. The model already
handles the rest of those matings at 0.94+ confidence. What it needs are the specific
postures where it output nothing at all.

`analysis/ov_vibration/harvest_blind_gaps.py` has the nine blind windows built in, converts
each to a video file and timestamp, cuts a padded context clip, and pulls the most visually
different frames from the blind span. Copy the whole `analysis/ov_vibration` folder to the
5070 (it needs `ovlogs/` beside it for the segment boundaries), then:

```
python harvest_blind_gaps.py --videos D:\path\to\ov_videos --plan-only   # see the plan first
python harvest_blind_gaps.py --videos D:\path\to\ov_videos
```

Measured run over all nine windows: 228 frames in 11 seconds off the USB drive.

| Window | Blind | Kept |
|---|---|---|
| ov5 m11 (the 2:12 blackout) | 2:12 | 30 |
| ov7 m5 | 1:46 | 30 |
| ov6 m9 | 1:22 | 26 |
| ov6 m9 | 1:17 | 30 |
| ov5 m11 | 0:58 | 18 |
| ov5 m14 tail | 0:55 | 28 |
| ov5 m11 | 0:39 | 22 |
| ov5 m14 | 0:36 | 19 |
| ov2 m6 | 0:32 | 25 |

`--max 30` is a ceiling, not a target. Selection is farthest-point sampling: each pick is the
frame least like everything already picked, and it stops as soon as the best remaining
candidate is closer than `--diff-floor` to something already chosen. Seven of the nine
windows stopped early. When it says 18, the gap genuinely only holds 18 different-looking
frames — take the 18.

One thing worth knowing about how it measures "different looking". A plain gray thumbnail
does not work on this footage: the arena is static and fills the frame, so two frames with
the flies in completely different places still scored 0.005 apart on a 0-to-2 scale. The
script subtracts a per-window background (the pixel-wise median, which is the empty arena)
and compares the residual, which is just the flies. Median distance between two frames then
comes out around 1.5, so the numbers track fly position and posture. `--diff-floor` defaults
to 0.5, about a third of typical. Every run prints the actual spread per window, so you can
raise the floor for fewer and more distinct frames with evidence rather than by feel.

Labeling: every `mid` and `tail` frame is a mating pair the model failed to see. The pair
was confirmed immediately before each gap, and after it too for the `mid` ones, so there is
no ambiguity about what is in the frame. The manifest at `frames.csv` marks each one
`mating_pair`.

Head gaps (the 23-45 s before the model picks a mating up) are in the table but off by
default behind `--include-heads`. Near a mount the pair may genuinely not be a stable mating
yet, and labeling those as pairs risks teaching it to fire early. ov1, which ran with zero
protocol errors, has four of them, so they are not by themselves a fault.

Hard negatives, only if scrubbing confirms they're not real matings:

| Clip | Window |
|---|---|
| `ov6_..._v2.mp4` | 1:49:40 to 1:55:12 |
| `ov6_..._v3.mp4` | 2:08:09 to 2:21:11 |

### 4. Make a miscount survivable

This is the real fix and it's the one you haven't got yet. All three items above reduce how
often the count goes wrong. None of them stop a single wrong count from destroying the rest
of the session.

Two options worth considering:

- A live mating counter in the GUI with manual +1 / -1 correction, so you can fix the parity
  when you notice a phantom instead of losing the night.
- Log the count decision loudly enough that a post-hoc correction is possible — you already
  have this in `valid_mating_number` on each stimulus record, so a session can be re-scored
  after the fact even when the live parity was wrong.

## Things that are working, so don't change them

- The 4-minute validity floor correctly discarded 33 to 75 junk records per session
  (short false positives of 20-60 seconds). Leave it at 240s.
- The 18-second-ish recovery rescued 108 real dropouts. The mechanism is right, only the
  duration is wrong.
- The stimulus evidence gate refused to fire on ov4 mating 6 because the pair had genuinely
  separated at 7:52. That's correct behavior.
- ov1 and ov2 ran 9 and 10 matings with zero protocol errors. The system does work when the
  model holds.

## How to reproduce this analysis

The repository tooling is in `analysis/ov_vibration/`. Session logs and summaries are ignored by
git, so copy them beside the tools or pass their folder explicitly:

```
cd ~/Downloads/MAIN_mating/analysis/ov_vibration
python3 diagnose_ov.py --all ./ovlogs   # per-mating alignment, parity drift, every skip reason
python3 gaps_ov.py                      # blackout gaps vs real gaps, coverage, phantoms
python3 clips_ov.py                     # session time -> video file and timestamp
python3 harvest_blind_gaps.py --videos <dir>   # cut clips + pull retraining frames
```

The saved outputs `ov_diagnosis.txt`, `ov_gaps.txt`, and `ov_clips.txt` are retained in
[the pre-cleanup source snapshot](https://github.com/vivlife/fly-mating-detector-latest/tree/47e3334f24737cfa57394a95e7f06ee34c39b17a/analysis/ov_vibration).
The current tree keeps the scripts used to reproduce those outputs.
Add a session by dropping its `_summary.json` and `.log` into `ovlogs/` and adding a row to
the xlsx; the scripts pick it up automatically.

Validation check: the script recomputes each session's valid-mating count from scratch and
matches the program's own `n_valid_completed_matings` on all 7 sessions, and its
reconstructed protocol numbers match the numbers the program stamped on every delivered
stimulus. So the numbering above is what the program actually used, not a guess.
