#!/usr/bin/env python3
"""Rank the still-unlabeled harvested frames by how unlike the others they are.

The harvest wrote a `nearest_neighbour_d2` for every frame it kept: the distance from that
frame to the closest other frame in the same window, on a scale where 0 is an identical
picture and about 2 is nothing in common. A frame with a high value is genuinely a different
view; a low one is close to something already in the set.

Use it to decide whether more labeling is worth it. If everything left in a window scores low,
the window really has nothing new to offer and you are done with it. If some frames still
score high, those are the ones to open next -- and only those, so the set does not fill up
with the same picture.

    python next_to_label.py --frames <harvested_frames> --labels <ov_labels> --top 5

Reads frames.csv from the harvest output; changes nothing.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict


def labeled_stems(*roots: str) -> set[str]:
    """Every image stem that already has a .txt somewhere under these folders."""
    found = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for directory, _subdirs, names in os.walk(root):
            for name in names:
                if name.startswith("._") or not name.lower().endswith(".txt"):
                    continue
                stem = name[:-4]
                for suffix in (".png", ".jpg", ".jpeg"):
                    if stem.lower().endswith(suffix):
                        stem = stem[: -len(suffix)]
                        break
                found.add(stem)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True,
                        help="the harvest output folder (must contain frames.csv)")
    parser.add_argument("--labels", default=None,
                        help="folder holding the .txt files, if not beside the images")
    parser.add_argument("--top", type=int, default=5,
                        help="how many candidates to show per window (default 5)")
    args = parser.parse_args()

    manifest = os.path.join(args.frames, "frames.csv")
    if not os.path.exists(manifest):
        print(f"no frames.csv in {args.frames}")
        return 1

    done = labeled_stems(args.labels, args.frames)
    windows = defaultdict(list)
    with open(manifest) as handle:
        for row in csv.DictReader(handle):
            stem = os.path.splitext(row["png"])[0]
            try:
                distance = float(row["nearest_neighbour_d2"])
            except (TypeError, ValueError):
                distance = float("nan")
            windows[row["tag"]].append({"stem": stem, "d2": distance,
                                        "labeled": stem in done})

    print(f"{'window':<26} {'labeled':>8} {'left':>5} | distinctness of what is LEFT")
    print(f"{'':<26} {'':>8} {'':>5} | {'best':>6} {'median':>7} {'worst':>6}")
    print("-" * 78)

    suggestions = []
    for tag in sorted(windows):
        rows = windows[tag]
        left = sorted([r for r in rows if not r["labeled"]],
                      key=lambda r: -r["d2"])
        n_done = len(rows) - len(left)
        if left:
            values = [r["d2"] for r in left]
            print(f"{tag:<26} {n_done:>8} {len(left):>5} | {values[0]:>6.2f} "
                  f"{values[len(values) // 2]:>7.2f} {values[-1]:>6.2f}")
            suggestions.append((tag, left[: args.top]))
        else:
            print(f"{tag:<26} {n_done:>8} {0:>5} | all labeled")

    print()
    print(f"Most distinct unlabeled frame(s) per window, up to {args.top} each:")
    for tag, picks in suggestions:
        print(f"\n  {tag}")
        for pick in picks:
            print(f"    {pick['d2']:5.2f}   {pick['stem']}.png")

    print("\nRule of thumb on the scale: below about 0.5 the frame is close to one you already")
    print("have. Above 1.0 it is a clearly different view and worth opening. The number covers")
    print("the whole arena though, so a high score can come from other flies moving rather than")
    print("from the pair changing position -- glance before you box.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
