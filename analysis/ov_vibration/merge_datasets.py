#!/usr/bin/env python3
"""Merge several YOLO datasets plus newly labeled frames into one training set.

Everything trains in a single run, but train/val/test stay separated. That separation is the
point: frames from one mating are seconds apart and look nearly identical, so a clip that
lands in both train and val makes the validation score meaningless. This dataset's existing
split was built clip-by-clip with zero overlap, and a naive merge destroys it.

Sources
  --dataset DIR   a YOLO root: images/{train,val,test} + labels/{train,val,test}.
                  Splits are carried across as-is. Repeatable.
  --new DIR       newly labeled frames, searched recursively, so pointing at
                  harvested_frames\\ picks up every window folder. Repeatable.
  --new-labels D  where the .txt files are, if they are not beside the images -- an unzipped
                  makesense export, say. Matched to images by filename stem. Repeatable.

Labeling only a subset of the harvested frames is expected. The two cases are treated
differently, because they mean different things:

  no .txt at all    the frame was never opened in makesense. SKIPPED. Writing it out with an
                    empty label would assert there is no mating pair in it, when every one of
                    these frames was harvested precisely because there is.
  empty .txt        the frame was opened and deliberately not boxed. KEPT AS A NEGATIVE.

Safety, all reported before anything is written:
  - deduplicates by image content hash, so the same frame staged twice is kept once
  - prefixes every file with its source, so identical basenames can't overwrite each other
  - checks every label is class 0, since this is a single-class detector
  - infers a clip for every frame and REFUSES to write if one clip lands in two splits

Nothing is ever modified in place; sources are only read.

    python merge_datasets.py --dataset ...\\without_training_hard_negatives ^
                             --dataset ...\\UPDATED_retrain_hardpositives_v1 ^
                             --new ...\\harvested_frames ^
                             --new-test-sessions ov7 ^
                             --out ...\\mating_dataset_merged_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
from collections import Counter, defaultdict

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def image_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_clip(name: str) -> str:
    """Best guess at which recording a frame came from, so splits can be checked for leakage.

    Handles the three naming styles in play:
      ov5_m11_mid_18513_07_t7742.4.png            -> ov5        (harvested blind-gap frames)
      baseline_train__mating_20260626_1631_..._frame36346.jpg -> mating_20260626_1631
      mating31_frame001234.jpg                    -> mating31
    Anything unrecognized falls back to the name with trailing frame/time digits stripped, and
    every mapping is printed so it can be eyeballed before writing.
    """
    stem = os.path.splitext(os.path.basename(name))[0]

    session = re.match(r"(ov\d+)_m\d+_", stem)
    if session:
        return session.group(1)

    # Staged names look like "<provenance>__<original>". The original usually carries the clip
    # ("baseline_1_train__mating_20260626_1631_..._frame36346"), so prefer it. Harvested
    # false-positive frames do not ("review_negative_mating39__fp_f0000319_t00031.9_conf0.779"),
    # and there the clip only exists in the provenance prefix. Reading the wrong end there
    # collapses every review-negative into one key and reports leakage that is not real.
    prefix, separator, rest = stem.partition("__")
    body = rest if separator else stem

    frame = re.match(r"(.+?)_frame\d+", body)
    if frame:
        return frame.group(1)

    if separator:
        clip = re.sub(r"^(review_negative|review_positive|positive|negative|baseline)_",
                      "", prefix)
        clip = re.sub(r"^\d+_", "", clip)
        if clip:
            return clip

    return re.sub(r"[_-]?\d{3,}.*$", "", body) or body


def build_label_index(roots: list[str]) -> dict[str, str]:
    """Index every .txt under the given folders by filename stem.

    makesense hands back a single flat zip of .txt files, but the harvested frames live in one
    folder per blind window, so matching by stem is the only thing that lines them up. Both
    `frame_07_t7742.4.txt` and `frame_07_t7742.4.png.txt` map to the same stem, since some
    labeling tools keep the image extension in the name.
    """
    index: dict[str, str] = {}
    for root in roots:
        for directory, _subdirs, names in os.walk(root):
            for name in names:
                if name.startswith("._") or not name.lower().endswith(".txt"):
                    continue
                stem = name[:-4]
                if stem.lower().endswith(tuple(IMAGE_SUFFIXES)):
                    stem = os.path.splitext(stem)[0]
                index.setdefault(stem, os.path.join(directory, name))
    return index


def label_for(image_path: str, index: dict[str, str] | None = None) -> str | None:
    """Find an image's YOLO .txt: beside it, under a parallel labels/ tree, or in the index."""
    stem = os.path.splitext(image_path)[0]
    for candidate in (stem + ".txt", image_path + ".txt"):
        if os.path.exists(candidate):
            return candidate
    parts = image_path.replace("\\", "/").split("/")
    if "images" in parts:
        position = len(parts) - 1 - parts[::-1].index("images")
        parts[position] = "labels"
        parallel = os.path.splitext("/".join(parts))[0] + ".txt"
        if os.path.exists(parallel):
            return parallel
    if index:
        return index.get(os.path.splitext(os.path.basename(image_path))[0])
    return None


def check_label(path: str) -> tuple[int, list[str]]:
    """Return (box count, complaints). An empty file is a background image, which is valid."""
    problems = []
    boxes = 0
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) < 5:
                problems.append(f"line {number}: expected 5+ fields, got {len(fields)}")
                continue
            if fields[0] != "0":
                problems.append(f"line {number}: class id {fields[0]}, expected 0")
            boxes += 1
    return boxes, problems


def collect_dataset(root: str, tag: str) -> list[dict]:
    """Read a YOLO root, keeping each frame in the split it is already in."""
    found = []
    for split in SPLITS:
        image_dir = os.path.join(root, "images", split)
        if not os.path.isdir(image_dir):
            continue
        for name in sorted(os.listdir(image_dir)):
            if name.startswith("._") or os.path.splitext(name)[1].lower() not in IMAGE_SUFFIXES:
                continue
            path = os.path.join(image_dir, name)
            found.append({"image": path, "label": label_for(path), "split": split,
                          "source": tag, "clip": infer_clip(name)})
    return found


def collect_new(root: str, tag: str, split_for_session: dict,
                index: dict[str, str]) -> list[dict]:
    """Read newly labeled frames from anywhere under root, assigning a split per session.

    A harvested frame that was never loaded into the labeling tool has no .txt. Those are
    DROPPED, not written out with an empty label: an empty label file is a positive claim that
    the image holds no mating pair, and every one of these frames was picked precisely because
    it does hold one. Turning "I didn't label this" into "there is nothing here" would train
    the model to miss exactly the blackouts it is meant to learn.
    """
    found = []
    for directory, _subdirs, names in os.walk(root):
        for name in sorted(names):
            if name.startswith("._") or os.path.splitext(name)[1].lower() not in IMAGE_SUFFIXES:
                continue
            path = os.path.join(directory, name)
            clip = infer_clip(name)
            label = label_for(path, index)
            boxes = check_label(label)[0] if label else 0
            found.append({"image": path, "label": label,
                          "split": split_for_session.get(clip, "train"),
                          "source": tag, "clip": clip, "is_new": True,
                          "window": os.path.basename(directory),
                          "state": "unlabeled" if label is None
                                   else ("empty" if boxes == 0 else "labeled")})
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", default=[],
                        help="a YOLO root with images/{train,val,test}; repeatable")
    parser.add_argument("--new", action="append", default=[],
                        help="folder of newly labeled frames, searched recursively; repeatable")
    parser.add_argument("--new-labels", action="append", default=[],
                        help="folder holding the .txt files for --new frames, e.g. an "
                             "unzipped makesense export. Matched to images by filename stem, "
                             "so the .txt files do not have to sit beside the images; "
                             "repeatable")
    parser.add_argument("--new-drop-empty-labels", action="store_true",
                        help="drop --new frames whose label file exists but has no box. By "
                             "default they are kept as negatives, because an empty label from "
                             "makesense means the frame was opened and deliberately not boxed")
    parser.add_argument("--new-val-sessions", default="",
                        help="comma-separated sessions from --new to put in val, e.g. ov6")
    parser.add_argument("--new-test-sessions", default="",
                        help="comma-separated sessions from --new to hold out as test, e.g. ov7")
    parser.add_argument("--out", required=True, help="output dataset root (must not exist)")
    parser.add_argument("--allow-unlabeled", action="store_true",
                        help="for --dataset roots only: treat images with no .txt as "
                             "background instead of stopping. Never applies to --new frames, "
                             "which are skipped rather than turned into negatives")
    parser.add_argument("--allow-name-collisions", action="store_true",
                        help="continue when the same filename appears in two sources with "
                             "different bytes, instead of stopping")
    parser.add_argument("--dry-run", action="store_true",
                        help="run every check and print the report, but copy nothing")
    args = parser.parse_args()

    if not args.dataset and not args.new:
        parser.error("give at least one --dataset or --new")
    if os.path.exists(args.out) and not args.dry_run:
        print(f"ERROR: {args.out} already exists. Pick a new --out; this never overwrites.")
        return 1

    split_for_session = {}
    for session in filter(None, (s.strip() for s in args.new_val_sessions.split(","))):
        split_for_session[session] = "val"
    for session in filter(None, (s.strip() for s in args.new_test_sessions.split(","))):
        split_for_session[session] = "test"

    # ------------------------------------------------------------------ collect
    records = []
    for root in args.dataset:
        if not os.path.isdir(root):
            print(f"ERROR: --dataset {root} is not a folder")
            return 1
        tag = os.path.basename(os.path.normpath(root))[:40]
        got = collect_dataset(root, tag)
        if not got:
            print(f"ERROR: {root} has no images/train, images/val or images/test")
            return 1
        print(f"  {tag:<44} {len(got):>5} frames  ({root})")
        records.extend(got)
    label_roots = list(args.new_labels) + list(args.new)
    index = build_label_index([r for r in label_roots if os.path.isdir(r)])
    if args.new_labels:
        print(f"  indexed {len(index)} label file(s) from "
              f"{', '.join(args.new_labels)}")

    new_records = []
    for root in args.new:
        if not os.path.isdir(root):
            print(f"ERROR: --new {root} is not a folder")
            return 1
        tag = os.path.basename(os.path.normpath(root))[:40]
        got = collect_new(root, tag, split_for_session, index)
        print(f"  {tag:<44} {len(got):>5} frames  ({root})")
        new_records.extend(got)

    # Only frames that were actually labeled go in. See collect_new for why an unlabeled
    # harvested frame must never become a negative.
    if new_records:
        by_window = defaultdict(Counter)
        for record in new_records:
            by_window[record["window"]][record["state"]] += 1
        print("\nnewly labeled frames, per window:")
        print(f"  {'window':<26} {'labeled':>8} {'no box':>8} {'not labeled':>12}  of")
        for window in sorted(by_window):
            counts = by_window[window]
            total = sum(counts.values())
            print(f"  {window:<26} {counts['labeled']:>8} {counts['empty']:>8} "
                  f"{counts['unlabeled']:>12}  {total:>3}")
        dropped = [r for r in new_records if r["state"] == "unlabeled"]
        empties = [r for r in new_records if r["state"] == "empty"]
        kept = [r for r in new_records if r["state"] == "labeled"]
        if dropped:
            print(f"\n  {len(dropped)} harvested frame(s) were never labeled -- SKIPPED, not "
                  f"written as negatives.")
        if empties:
            if args.new_drop_empty_labels:
                print(f"  {len(empties)} frame(s) have an empty label -- DROPPED "
                      f"(--new-drop-empty-labels).")
            else:
                kept.extend(empties)
                print(f"  {len(empties)} frame(s) have an empty label -- kept as NEGATIVES. "
                      f"You opened these in makesense and chose not to box them, so they are "
                      f"real 'no mating pair here' examples.")
        print(f"\n  keeping {len(kept)} of {len(new_records)} harvested frame(s)")
        if not kept:
            print("\nERROR: no harvested frame has a label. If the .txt files are in a "
                  "separate\nfolder from the images, point --new-labels at it.")
            return 1
        records.extend(kept)

    # ------------------------------------------------------------------ dedup
    print("\nhashing for duplicates ...")
    seen = {}
    unique, duplicates = [], []
    for record in records:
        digest = image_hash(record["image"])
        if digest in seen:
            duplicates.append((record, seen[digest]))
            continue
        seen[digest] = record
        record["hash"] = digest
        unique.append(record)
    print(f"  {len(unique)} unique, {len(duplicates)} duplicate frame(s) dropped")
    for record, kept in duplicates[:10]:
        print(f"    dropped {os.path.basename(record['image'])} "
              f"(same image as {os.path.basename(kept['image'])})")
    if len(duplicates) > 10:
        print(f"    ... and {len(duplicates) - 10} more")

    # Same filename, different bytes. Hash dedup cannot catch this, and it is the failure mode
    # when overlapping datasets re-encoded or resized a frame while staging it: the model then
    # sees what is really one frame twice, possibly boxed differently in each copy.
    by_name = defaultdict(list)
    for record in unique:
        by_name[os.path.basename(record["image"])].append(record)
    collisions = {name: rows for name, rows in by_name.items() if len(rows) > 1}
    if collisions:
        print(f"\n  WARNING: {len(collisions)} filename(s) appear in more than one source with "
              f"DIFFERENT image bytes.")
        print("  Hash dedup cannot merge these. If they are re-encoded copies of one frame, the "
              "model\n  will see it twice, and any disagreement between their labels is "
              "contradictory supervision.")
        for name, rows in list(collisions.items())[:8]:
            print(f"    {name}")
            for row in rows:
                boxes = check_label(row["label"])[0] if row["label"] else "no label"
                print(f"       {row['source']:<24} split={row['split']:<5} boxes={boxes}")
        if len(collisions) > 8:
            print(f"    ... and {len(collisions) - 8} more")
        print("  Drop the redundant --dataset, or pass --allow-name-collisions to continue.")
        if not args.allow_name_collisions:
            return 1

    # ------------------------------------------------------------------ labels
    unlabeled = [r for r in unique if r["label"] is None]
    complaints = []
    backgrounds = 0
    total_boxes = 0
    for record in unique:
        if record["label"] is None:
            continue
        boxes, problems = check_label(record["label"])
        total_boxes += boxes
        if boxes == 0:
            backgrounds += 1
        for problem in problems:
            complaints.append(f"{record['label']}: {problem}")

    print(f"\nlabels: {total_boxes} boxes, {backgrounds} empty (background), "
          f"{len(unlabeled)} image(s) with no .txt at all")
    if complaints:
        print(f"\n  {len(complaints)} bad label line(s) -- this is a single-class detector, "
              f"every class id must be 0:")
        for line in complaints[:15]:
            print(f"    {line}")
        print("\n  Fix these before training; wrong class ids train a model that predicts "
              "a class the program never reads.")
        return 1
    if unlabeled and not args.allow_unlabeled:
        print(f"\n  {len(unlabeled)} image(s) have no label file. YOLO reads those as pure "
              f"background. If that is what you meant, re-run with --allow-unlabeled:")
        for record in unlabeled[:10]:
            print(f"    {record['image']}")
        if len(unlabeled) > 10:
            print(f"    ... and {len(unlabeled) - 10} more")
        return 1

    # ------------------------------------------------------------------ leakage
    clips_by_split = defaultdict(set)
    for record in unique:
        clips_by_split[record["split"]].add(record["clip"])
    leaks = []
    for first in range(len(SPLITS)):
        for second in range(first + 1, len(SPLITS)):
            a, b = SPLITS[first], SPLITS[second]
            shared = clips_by_split[a] & clips_by_split[b]
            if shared:
                leaks.append((a, b, sorted(shared)))

    counts = Counter(r["split"] for r in unique)
    print("\nsplit:")
    for split in SPLITS:
        print(f"  {split:<6} {counts[split]:>5} frames from "
              f"{len(clips_by_split[split]):>3} clip(s)")

    if leaks:
        print("\nSTOPPING -- the same clip is in more than one split:")
        for a, b, shared in leaks:
            print(f"  {a} and {b} share: {', '.join(shared[:8])}"
                  f"{' ...' if len(shared) > 8 else ''}")
        print("\nFrames from one mating are seconds apart and look almost identical, so this")
        print("makes the validation score measure memorization instead of generalization.")
        print("Move the whole clip to one side with --new-val-sessions / --new-test-sessions,")
        print("or fix the source datasets, then run again.")
        return 1
    print("\n  no clip appears in more than one split")

    if args.dry_run:
        print("\ndry run, nothing written")
        return 0

    # ------------------------------------------------------------------ write
    for split in SPLITS:
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    manifest_path = os.path.join(args.out, "merge_manifest.csv")
    with open(manifest_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "source", "clip", "source_image", "source_label",
                         "out_image", "out_label", "sha256"])
        used = set()
        for record in unique:
            base = os.path.basename(record["image"])
            name = f"{record['source']}__{base}"
            while name in used:                       # hashes differ, so keep both
                name = f"dup{len(used)}_{name}"
            used.add(name)
            stem = os.path.splitext(name)[0]
            out_image = os.path.join(args.out, "images", record["split"], name)
            out_label = os.path.join(args.out, "labels", record["split"], stem + ".txt")
            shutil.copy2(record["image"], out_image)
            if record["label"]:
                shutil.copy2(record["label"], out_label)
            else:
                open(out_label, "w").close()          # explicit background
            writer.writerow([record["split"], record["source"], record["clip"],
                             record["image"], record["label"] or "", out_image, out_label,
                             record["hash"]])

    # Absolute, forward-slashed. A relative "path: ." resolves against the current working
    # directory, not the yaml's own folder, so training from anywhere else looks for
    # images/ under the wrong root and fails with a missing-path error.
    root = os.path.abspath(args.out).replace("\\", "/")
    with open(os.path.join(args.out, "data.yaml"), "w") as handle:
        handle.write(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                     "names:\n  0: mating_pair\n")

    print(f"\nwrote {len(unique)} frames to {args.out}")
    print(f"  data.yaml, merge_manifest.csv (every frame's origin)")
    print("\nTrain with:")
    print(f"  yolo detect train model=yolov8s.pt data={os.path.join(args.out, 'data.yaml')} "
          f"epochs=150 patience=30 imgsz=640 batch=-1 seed=42 device=0")
    print("\nyolov8s is the architecture UPDATED.pt and WITHOUT.pt use -- keep it, or the new")
    print("model differs from the old one by size as well as by data and the comparison means")
    print("nothing. yolov8s.pt (not a checkpoint of yours) is the stock COCO-pretrained file,")
    print("so this restarts cleanly instead of fine-tuning a fine-tune. Use pretrained=False")
    print("only to A/B it: with a few thousand images, random init normally comes out worse.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
