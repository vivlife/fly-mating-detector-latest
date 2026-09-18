#!/usr/bin/env python3
"""Compare every training run under a folder at its own best epoch, on one table.

Ultralytics keeps the last epoch in the console but saves best.pt from whichever epoch scored
highest, so reading the tail of results.csv compares the wrong rows. This picks each run's best
mAP50 epoch, which is the checkpoint that actually got saved.

    python compare_runs.py C:\\Users\\crick\\Downloads\\mating_train_v1 [more dirs...]

Recall is the column to watch for this detector: it tracks how often the pair is found at all,
which is the failure that splits a mating in two and breaks the every-other-vibration schedule.
Precision tracks phantom matings. mAP50-95 mostly reflects box tightness and matters least here.
"""

from __future__ import annotations

import csv
import os
import sys


def find_column(row: dict, fragment: str) -> str | None:
    for name in row:
        if fragment in name:
            return name
    return None


def best_row(path: str):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    key = find_column(rows[0], "mAP50(B)")
    if key is None:
        return None
    try:
        return max(rows, key=lambda r: float(r[key])), len(rows)
    except (TypeError, ValueError):
        return None


def main() -> int:
    roots = sys.argv[1:]
    if not roots:
        print(__doc__)
        return 1

    found = []
    for root in roots:
        for directory, _subdirs, names in os.walk(root):
            if "results.csv" in names:
                found.append(os.path.join(directory, "results.csv"))
    if not found:
        print(f"no results.csv under {', '.join(roots)}")
        return 1

    print(f"{'run':<34} {'epochs':>7} {'best':>5} {'precision':>10} {'recall':>8} "
          f"{'mAP50':>8} {'mAP50-95':>9}")
    print("-" * 88)
    table = []
    for path in sorted(found):
        result = best_row(path)
        if result is None:
            print(f"{os.path.basename(os.path.dirname(path))[:32]:<34} unreadable")
            continue
        row, epochs = result
        name = os.path.basename(os.path.dirname(path))[:32]

        def value(fragment):
            column = find_column(row, fragment)
            try:
                return float(row[column])
            except (TypeError, ValueError, KeyError):
                return float("nan")

        entry = (name, epochs, int(float(row.get("epoch", 0))),
                 value("precision"), value("recall"),
                 value("mAP50(B)"), value("mAP50-95"))
        table.append(entry)
        print(f"{entry[0]:<34} {entry[1]:>7} {entry[2]:>5} {entry[3]:>10.4f} "
              f"{entry[4]:>8.4f} {entry[5]:>8.4f} {entry[6]:>9.4f}")

    if table:
        top_recall = max(table, key=lambda e: e[4])
        top_map = max(table, key=lambda e: e[5])
        print()
        print(f"  best recall : {top_recall[0]} ({top_recall[4]:.4f})")
        print(f"  best mAP50  : {top_map[0]} ({top_map[5]:.4f})")
        print()
        print("  These are measured on the val split, which is mostly frames the detector")
        print("  already handled. They cannot tell you whether it holds a pair through a")
        print("  two-minute blackout -- only the ov7 replay does that.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
