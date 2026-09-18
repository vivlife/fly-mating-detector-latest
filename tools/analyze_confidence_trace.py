#!/usr/bin/env python3
"""Inspect pair-model confidence immediately after each recorded mating end.

Usage: ``python tools/analyze_confidence_trace.py TRACE.csv [seconds_after_end] [fps]``

For each frame that records an event end, the script summarizes the following
window (30 seconds by default). Little or no pair evidence points to detector
dropout. Evidence below the live threshold suggests a threshold issue. Sustained
evidence above the threshold means lifecycle logic ended an event while the model
still saw the pair.
"""
import csv
import sys


def main():
    """Read CLI arguments and print one post-end confidence summary per event."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    seconds_after = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    window = max(1, int(seconds_after * fps))

    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("empty trace")
        return

    ends = [i for i, r in enumerate(rows) if r.get("ended_app_id")]
    print(f"{len(rows)} frames, {len(ends)} mating end(s); window = {window} frames (~{seconds_after:.0f}s)\n")

    for i in ends:
        seg = rows[i + 1: i + 1 + window]
        if not seg:
            continue
        confs = [float(r["best_conf"]) for r in seg if r["best_conf"]]
        any_box = sum(1 for r in seg if r["n_boxes"] not in ("", "0"))
        strong = sum(1 for r in seg if r["present_at_confirm"] == "1")
        pct_box = 100.0 * any_box / len(seg)
        pct_strong = 100.0 * strong / len(seg)
        max_c = max(confs) if confs else 0.0
        mean_c = sum(confs) / len(confs) if confs else 0.0

        if pct_box < 25:
            verdict = "MODEL missed it"
        elif pct_strong < 40:
            verdict = "THRESHOLD too high (box seen but weak)"
        else:
            verdict = "PROGRAM ended a healthy mating"

        end_app = rows[i]["ended_app_id"]
        t_end = rows[i]["t"]
        print(f"end app_id={end_app:<4} frame={rows[i]['frame']:<7} t={t_end:>8}s  "
              f"box_present={pct_box:5.1f}%  >=0.35={pct_strong:5.1f}%  "
              f"max_conf={max_c:.2f} mean_conf={mean_c:.2f}  -> {verdict}")


if __name__ == "__main__":
    main()
