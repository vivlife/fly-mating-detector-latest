#!/usr/bin/env python3
"""Measure the two gap populations that decide whether REJOIN_SECONDS can be raised.

  A) DROPOUT gaps  - blind time between two program records that both sit inside the
                     SAME hand-scored mating. These are model blindness; the rejoin
                     window must be longer than these to stop splitting one mating.
  B) REAL gaps     - time between the end of one true mating and the start of the next.
                     The rejoin window must stay shorter than these or two real matings
                     merge into one count.

Also reports pair-box coverage per true mating (how much of each real mating the program
actually held) and phantom valid matings (a counted mating with no true mating under it).
"""

from __future__ import annotations

import glob
import os

from diagnose_ov import load_truth, load_program, overlap, fmt, fmt_mmss

OVLOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ovlogs")


def main() -> None:
    truth = load_truth()
    dropout_gaps: list[tuple[str, int, float]] = []
    real_gaps: list[tuple[str, int, float]] = []
    coverage_rows: list[tuple[str, int, float, float, int]] = []
    phantoms: list[tuple[str, str, float, float, float]] = []

    for path in sorted(glob.glob(os.path.join(OVLOGS, "ov*_summary.json"))):
        name = os.path.basename(path).split("_")[0]
        if name not in truth:
            continue
        session = truth[name]
        _data, program = load_program(path)
        scored_end = max((t.end_s for t in session.matings if t.end_s), default=0.0)

        for index, true_mating in enumerate(session.matings):
            if true_mating.end_s is None:
                continue
            hits = sorted(
                [p for p in program
                 if overlap(p.start_s, p.end_s, true_mating.start_s, true_mating.end_s) > 20],
                key=lambda p: p.start_s)

            # A) blind gaps between consecutive program records inside this true mating
            for first, second in zip(hits, hits[1:]):
                if first.end_s is not None:
                    dropout_gaps.append((name, true_mating.number, second.start_s - first.end_s))

            # coverage: how much of the true mating any program record actually held
            held = sum(overlap(p.start_s, p.end_s, true_mating.start_s, true_mating.end_s)
                       for p in hits)
            true_duration = true_mating.end_s - true_mating.start_s
            coverage_rows.append((name, true_mating.number, held / true_duration,
                                  true_duration, len([h for h in hits if h.valid])))

            # B) real inter-mating gap
            if index + 1 < len(session.matings):
                nxt = session.matings[index + 1]
                real_gaps.append((name, true_mating.number, nxt.start_s - true_mating.end_s))

        # phantoms: valid counted matings with no true mating under them, inside the
        # hand-scored stretch of the session only
        for p in program:
            if not p.valid or p.end_s is None or p.start_s > scored_end:
                continue
            if any(overlap(p.start_s, p.end_s, t.start_s, t.end_s) > 20
                   for t in session.matings):
                continue
            phantoms.append((name, p.event_id, p.start_s, p.duration_s or 0.0,
                             p.pair_evidence or 0.0))

    print("=" * 92)
    print("A) DROPOUT GAPS -- blind time inside ONE true mating (these cause splits)")
    print("=" * 92)
    for name, number, gap in sorted(dropout_gaps, key=lambda r: -r[2]):
        flag = "  <-- SPLIT: longer than the 18 s rejoin window" if gap > 18 else ""
        print(f"   {name} true#{number:<3} gap {fmt_mmss(gap):>7}{flag}")
    if dropout_gaps:
        worst = max(g for _, _, g in dropout_gaps)
        print(f"\n   n = {len(dropout_gaps)}, longest = {fmt_mmss(worst)}")

    print()
    print("=" * 92)
    print("B) REAL INTER-MATING GAPS -- the ceiling on how long the rejoin window may be")
    print("=" * 92)
    ordered = sorted(real_gaps, key=lambda r: r[2])
    for name, number, gap in ordered[:12]:
        print(f"   {name} after true#{number:<3} gap {fmt_mmss(gap):>8}")
    if ordered:
        print(f"   ... n = {len(ordered)}, SHORTEST REAL GAP = {fmt_mmss(ordered[0][2])} "
              f"({ordered[0][0]} after #{ordered[0][1]})")

    print()
    print("=" * 92)
    print("C) PAIR-BOX COVERAGE per true mating -- how much of each real mating was held")
    print("=" * 92)
    for name, number, cover, duration, n_valid in sorted(coverage_rows, key=lambda r: r[2]):
        if cover < 0.95:
            print(f"   {name} true#{number:<3} held {cover*100:5.1f}% of {fmt_mmss(duration):>6} "
                  f"({n_valid} counted record(s))")
    if coverage_rows:
        mean = sum(c for _, _, c, _, _ in coverage_rows) / len(coverage_rows)
        under = sum(1 for _, _, c, _, _ in coverage_rows if c < 0.95)
        print(f"\n   mean coverage {mean*100:.1f}%   |   {under}/{len(coverage_rows)} "
              f"true matings held below 95%")

    print()
    print("=" * 92)
    print("D) PHANTOM VALID MATINGS -- counted, but no true mating underneath")
    print("=" * 92)
    for name, event_id, start, duration, evidence in phantoms:
        print(f"   {name} event {event_id:>3}  at {fmt(start):>9}  lasted {fmt_mmss(duration):>6}  "
              f"pair evidence {evidence:.2f}   -> +1 to the protocol count")
    if not phantoms:
        print("   (none)")


if __name__ == "__main__":
    main()
