# Live continuity logic validation

This record summarizes the 2026-07-21 continuity checks against the stable live lineage and the
historical sessions on the Lexar drive.

## Checks performed

- The stimulated mating is locked for the relay bout plus three seconds.
- A vibration cannot create a second mating count or a second schedule for the same application event.
- A displaced return uses the bounded post-stimulus radius and preserves the original onset and
  punishment record.
- A return that starts inside the ordinary rejoin window may finish the normal persistence gate just
  after the window without splitting into a new mating.
- The timing remains seconds-based at 5, 10, 25, and 30 FPS.

## Live-log audit

Twenty-one post-fix live logs contained 119 physical punishment bouts. They contained exactly 119 hard
lock arms and 119 observed actuator completions. No mating exit occurred before the corresponding
completion plus the three-second padding. No application mating id received two hard locks. Seventeen
post-stimulus reacquisitions were observed across eight sessions and retained their original id.

These checks use the `.log` files as the hardware record. Older summaries can omit a punishment when a
split fragment is coalesced during shutdown, so summary punishment counts are not used as relay truth.

## Historical state replays

`mating41` exercises the displaced chained-rebound case: the same mating returned at 7.77 fly lengths,
then again at 8.16 fly lengths just beyond the original continuity deadline. The bounded radius catches
both returns and the first return re-arms protection for the second. The application mating object,
original onset, count, and delivered-punishment record remain unchanged.

`mating88` exercises the confirmation-boundary case. A replacement box began 12.06 seconds after the old
event exited, inside the 18-second rejoin window, but completed confirmation 19.99 seconds after the exit.
The current logic holds that candidate long enough to finish normal confirmation and resumes the old
mating instead of counting a new one.

`mating91` exercises lineage capture. A replacement tracker candidate was born beside the confirmed
mating before its old tracker event exited. The current logic preserves that bounded relationship and
lets the persistent alias resume the same application mating rather than later creating a second count.

`mating93` exercises the short-gap boundary. The replacement began 1.607 seconds after the observed end
at 6.15 fly lengths, just outside the old 6.0-fly-length reach. The new three-second/eight-fly-length
handoff rule rejoins it only because there was no positive separation. Tests also pin that a replacement
after three seconds or after observed separation remains separate.

## Detector-plus-monitor replay

Frames 28000 through 34499 of `mating88_20260720_143656_083590.mp4` were run through the bundled
`WITHOUT.pt` with the fixed-10-FPS live settings. The same cached boxes were then scored by the
pre-fix and current monitor logic.

- Pre-fix: two valid mating events, 24.3-426.5 s and 440.5-600.0 s.
- Current: one valid mating event, 24.3-600.0 s.
- The current event survived five internal exit/rejoin cycles, including a 21.9-second
  exit-to-confirmation gap, without changing its application id or count.

The offline model did not have sufficient live pair evidence at the scheduled three-minute frame in this
sub-window, so it correctly recorded a skipped stimulus. This replay validates the identity/rejoin path;
the physical lock path is validated separately by the 119 live bouts and the deterministic hard-lock
tests.

## Remaining biological ambiguity

With one pair model and no independent fly identities, the program cannot perfectly distinguish a
stimulus-displaced pair from a genuinely different mount that begins very soon and nearby. The logic
therefore uses bounded assumptions: 12.5 seconds of hard lock for the standard 10-pulse bout, 20 fly
lengths only during post-stimulus protection, and ordinary persistence before a pending event can resume.
Those bounds fix the observed failures without making continuity unlimited.
