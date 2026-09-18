# Custom stimulus schedules

The `aviv_mating` package includes an editable six-mating launcher, but every target and time
remains editable.
During-mating vibration, after-mating vibration, and optogenetics are independent schedules. All
three select matings by valid biological order, not internal tracker IDs.

## Prefilled experiment

Open `six_mating_vibration_optional_opto.py` in VS Code and click the **Run Python File** triangle.

The GUI starts with:

- `Stop after = 6`
- `During mating at (min) = 8`
- `During pulse on valid mating(s) = 6`
- `After valid mating ends = Yes`
- `wait = 30 s`
- `on valid = 1-5`

Change the delay before starting if the protocol needs another value. Mating selections accept
`All`, `3`, `1,3,5`, or `2-6`.

With these defaults, valid matings 1–5 each receive one relay bout after their final end. Valid
mating 6 receives one bout eight minutes after its onset and no post-end bout. **Pulses**, **Pulse
(ms)**, **Gaps**, and **Gap between pulses (ms)** control the pattern used for every bout in the
session. The default is ten 500 ms pulses separated by nine 500 ms gaps, or 9.5 seconds total.
Selecting `No` for **Gaps** keeps the relay on continuously between the selected pulses.

## Vibration selection

The during-mating and after-mating rows have separate target fields. Selecting a mating in one row
does not select it in the other.

Examples:

| Entry | Meaning |
| --- | --- |
| `All` | Every valid mating |
| `6` | Valid mating 6 only |
| `1,3,5` | Valid matings 1, 3, and 5 |
| `2-6` | Every valid mating from 2 through 6 |

`Vibrations = No` disables both vibration schedules for a control trial. It does not disable mating
counting or optogenetics.

## Optogenetic schedule

Optogenetics is independent from the vibration controls. The default launcher leaves
`Optogenetics = No`, preselects valid mating `6`, and preloads this schedule:

- `8 min: Light ON`
- `28 min: Light OFF`

To run that protocol, change **Optogenetics** to `Yes` before starting. The light turns on eight
minutes into valid mating 6 and remains on until minute 28. If that mating ends first, the program
sends OFF immediately.

The **on valid** field accepts the same number, list, range, and `All` forms as vibration.
**Schedule…** opens a minute-based editor. For example, `2 ON`, `4 OFF`, `6 ON`, `9 OFF` creates
two light intervals.

An ON transition uses the same scheduled-frame pair-evidence check as a vibration. If the selected
mating is not credible at that time, the transition is skipped rather than delivered late. OFF
transitions, mating-end shutoff, session stop, and window close use the fail-safe OFF path.

The GUI refuses to start an enabled optogenetic session when the Arduino is unavailable, hardware
outputs are disabled, or a selected mating exceeds a positive **Stop after** target. The summary
JSON records every transition, skip, end-triggered shutoff, and same-mating resume under
`optogenetics`.

## When an after-mating timer begins

The program schedules an after-mating bout only after the monitor has:

1. observed the mating end;
2. allowed the normal rejoin window to expire without the same pair returning; and
3. confirmed that the event passes the minimum-duration and pair-evidence gates.

The timer is anchored to the observed end time. If the requested delay expires before rejoin and
validity are resolved, the bout starts as soon as the event becomes final. It never fires while the
event could still rejoin or be discarded. Count auto-stop waits for required post-end bouts to
finish.

## Valid mating order

An internal tracker event may split, rejoin, or receive a new ID. Those changes do not assign a new
experimental mating number. Valid order comes from finalized application matings that pass:

- the minimum duration;
- the lifetime pair-evidence fraction;
- the final rejoin decision.

The same valid-order number is written to stimulus records, displayed in the GUI, and used by the
count target.
