#!/usr/bin/env python3
"""Show what is actually inside one or more YOLO datasets, grouped by where each frame came from.

Staged datasets encode provenance in the filename -- `baseline_train__...`, `review_negative_..._fp_...`,
`mating31_frame...` -- so grouping by that prefix shows the composition without needing the
original manifest. For each group it reports how many frames are positives (at least one box)
and how many are negatives (a label file with no box), which is the distinction that decides
whether a dataset still contains its hard negatives.

    python inspect_dataset.py C:\\Users\\crick\\Downloads\\UPDATED_hard_negative_ablation_v1\\datasets\\without_training_hard_negatives
    python inspect_dataset.py DIR1 DIR2 DIR3      # compare several
"""

from __future__ import annotations

import os
import re
import sys
from collections import defaultdict

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def provenance(name: str) -> str:
    """Group key for a staged filename: the part that says where the frame came from."""
    stem = os.path.splitext(name)[0]
    if "__" in stem:                       # baseline_train__..., review_negative_mating10__fp_...
        return stem.split("__", 1)[0]
    match = re.match(r"(.+?)_frame\d", stem)
    if match:
        return match.group(1)
    match = re.match(r"([A-Za-z]+\d*)", stem)
    return match.group(1) if match else stem


def label_path(image: str) -> str | None:
    parts = image.replace("\\", "/").split("/")
    if "images" in parts:
        position = len(parts) - 1 - parts[::-1].index("images")
        parts[position] = "labels"
        candidate = os.path.splitext("/".join(parts))[0] + ".txt"
        if os.path.exists(candidate):
            return candidate
    beside = os.path.splitext(image)[0] + ".txt"
    return beside if os.path.exists(beside) else None


def boxes_in(path: str) -> int:
    with open(path) as handle:
        return sum(1 for line in handle if line.strip())


def inspect(root: str) -> None:
    print("=" * 96)
    print(root)
    print("=" * 96)
    if not os.path.isdir(root):
        print("  not a folder\n")
        return

    groups: dict[str, dict] = defaultdict(
        lambda: {"positive": 0, "negative": 0, "unlabeled": 0, "boxes": 0,
                 "splits": defaultdict(int)})
    totals = {"positive": 0, "negative": 0, "unlabeled": 0, "boxes": 0}
    per_split = defaultdict(int)

    for split in SPLITS:
        image_dir = os.path.join(root, "images", split)
        if not os.path.isdir(image_dir):
            continue
        for name in sorted(os.listdir(image_dir)):
            if name.startswith("._") or os.path.splitext(name)[1].lower() not in IMAGE_SUFFIXES:
                continue
            per_split[split] += 1
            key = provenance(name)
            group = groups[key]
            group["splits"][split] += 1
            label = label_path(os.path.join(image_dir, name))
            if label is None:
                group["unlabeled"] += 1
                totals["unlabeled"] += 1
            else:
                count = boxes_in(label)
                if count:
                    group["positive"] += 1
                    group["boxes"] += count
                    totals["positive"] += 1
                    totals["boxes"] += count
                else:
                    group["negative"] += 1
                    totals["negative"] += 1

    if not per_split:
        print("  no images/train, images/val or images/test here\n")
        return

    print(f"  splits: " + "  ".join(f"{s}={per_split[s]}" for s in SPLITS if per_split[s])
          + f"   total={sum(per_split.values())}")
    print(f"  {totals['positive']} positive, {totals['negative']} negative (empty label), "
          f"{totals['unlabeled']} unlabeled, {totals['boxes']} boxes\n")

    print(f"  {'came from':<34} {'frames':>7} {'pos':>6} {'neg':>6} {'no lbl':>7}   splits")
    for key in sorted(groups, key=lambda k: -sum(groups[k]["splits"].values())):
        group = groups[key]
        frames = sum(group["splits"].values())
        spread = ",".join(f"{s}:{group['splits'][s]}" for s in SPLITS if group["splits"][s])
        print(f"  {key:<34} {frames:>7} {group['positive']:>6} {group['negative']:>6} "
              f"{group['unlabeled']:>7}   {spread}")
    print()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for root in sys.argv[1:]:
        inspect(root)
    print("neg = a label file with no box in it: a deliberate 'no mating pair here' example.")
    print("A dataset that kept its hard negatives shows a non-zero neg count.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
