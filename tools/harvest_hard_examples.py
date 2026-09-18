#!/usr/bin/env python3
"""Harvest labeled detector failures and coverage frames from scored videos.

The script compares model output with human mating intervals and writes four
possible buckets:

* ``hard_positives``: weak pair boxes during a labeled mating;
* ``blackouts``: labeled mating frames with no pair box;
* ``hard_negatives``: pair boxes outside all labeled matings;
* ``mating_coverage``: one model-independent frame from each coverage interval.

Blackout and coverage frames have no generated label because a person must draw
the box. Hard-positive labels come from the weak model box and still require
review. Hard-negative labels are empty background labels. Time spacing limits
near-duplicate frames, and ``--holdout`` excludes entire videos from training.

Run the command on the computer that holds the model and videos:

  python3 harvest_hard_examples.py \
      --gt ground_truth_41plus.csv \
      --video-dir ~/Downloads/m41 \
      --model ~/Downloads/UPDATED.pt \
      --out ~/Downloads/harvest_41plus \
      --holdout mating49,mating50 \
      --coverage-spacing 30

To add 30-second coverage frames to an existing harvest without inference:

  python3 harvest_hard_examples.py \
      --gt ground_truth_41plus.csv \
      --video-dir ~/Downloads/m41 \
      --out ~/Downloads/harvest_41plus \
      --holdout mating49,mating50 \
      --coverage-only --coverage-spacing 30 --resume
"""

import argparse
import csv
import glob
import os
import sys


# --------------------------- ground truth ---------------------------

def _to_seconds(t):
    """'1:07:34' / '07:34' / '452' -> seconds. Returns None for blanks / 'x' placeholders."""
    t = (t or "").strip()
    if not t or t.lower() == "x":
        return None
    parts = t.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def load_ground_truth(path):
    """Parse video_filename,n_true,m1s,m1e,... into {clip: [(start_s, end_s), ...]}.

    Tolerant of the Excel exports we keep hitting: a UTF-8 BOM and stray title rows before the real
    header. We scan for the row that actually starts with 'video_filename'."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header_i = None
    for i, row in enumerate(rows):
        if row and row[0].strip().lstrip("﻿").lower() == "video_filename":
            header_i = i
            break
    if header_i is None:
        raise SystemExit(f"no 'video_filename' header row found in {path}")
    gt = {}
    for row in rows[header_i + 1:]:
        if not row or not row[0].strip():
            continue
        clip = row[0].strip()
        times = row[2:]  # skip video_filename, n_true
        intervals = []
        for j in range(0, len(times) - 1, 2):
            s, e = _to_seconds(times[j]), _to_seconds(times[j + 1])
            if s is not None and e is not None:
                intervals.append((s, e))
        if intervals:
            gt[clip] = intervals
    return gt


def find_video(video_dir, clip):
    """Match the clip name to its (possibly timestamped) file: exact 'clip.mp4' wins, else 'clip_*.mp4'.
    The trailing separator stops mating4 from grabbing mating41's file."""
    exact = os.path.join(video_dir, f"{clip}.mp4")
    if os.path.exists(exact):
        return exact
    hits = sorted(glob.glob(os.path.join(video_dir, f"{clip}_*.mp4")))
    return hits[0] if hits else None


def in_any_interval(t, intervals):
    """Return whether a timestamp falls inside any labeled mating interval."""
    return any(s <= t <= e for s, e in intervals)


def classify_frame(inside, has_detection, best_conf, strong, fp_conf):
    """Pure bucket decision: 'hard_positives' | 'blackouts' | 'hard_negatives' | None.

    Kept free of any model/video/IO so it can be unit-tested directly. The whole point of anchoring to
    ground truth is here: `inside` (does a labelled mating cover this instant) is what separates a weak
    box worth keeping from a phantom worth keeping, and a blackout worth hand-labelling from a correct
    silence worth skipping."""
    if inside:
        if not has_detection:
            return "blackouts"          # true mating, model saw nothing -> must hand-label
        if best_conf < strong:
            return "hard_positives"     # true mating, weak box -> auto-label the box
        return None                     # already confident and correct -> teaches nothing
    if has_detection and best_conf >= fp_conf:
        return "hard_negatives"         # no mating here, model fired anyway -> background
    return None                         # correctly silent outside a mating -> teaches nothing


# --------------------------- harvest ---------------------------

def stamp(t):
    """seconds -> 'H-MM-SS' for filenames."""
    t = int(round(t))
    return f"{t // 3600}-{(t % 3600) // 60:02d}-{(t % 60):02d}"


def periodic_coverage_targets(intervals, spacing_seconds):
    """Yield one midpoint frame per spacing-sized slice of each labelled mating.

    Midpoints avoid the human-labelled onset/end boundaries, where a one-frame timing disagreement is most
    likely. A mating shorter than the requested spacing still contributes its midpoint.
    """
    if spacing_seconds <= 0:
        return
    for mating_index, (start, end) in enumerate(intervals, start=1):
        duration = end - start
        if duration <= 0:
            continue
        first = start + min(spacing_seconds / 2.0, duration / 2.0)
        target = first
        while target < end:
            yield mating_index, start, end, target
            target += spacing_seconds


def _image_files(directory):
    """Return supported image paths directly inside a bucket directory."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if os.path.splitext(name)[1].lower() in extensions
    ]


def repair_unlabeled_positive_bucket(out_dir, bucket):
    """Remove dangerous empty labels while preserving every real hand-written label.

    Older copies of this harvester created an empty .txt beside blackout images. YOLO interprets that as a
    verified background image, which teaches the exact opposite of the intended signal. Empty labels are
    removed and their images are visibly prefixed. Non-empty labels are never changed.
    """
    directory = os.path.join(out_dir, bucket)
    os.makedirs(directory, exist_ok=True)
    repaired = 0
    already_unlabeled = 0
    hand_labeled = 0
    for image_path in _image_files(directory):
        stem, _ = os.path.splitext(image_path)
        label_path = stem + ".txt"
        if os.path.isfile(label_path) and os.path.getsize(label_path) > 0:
            hand_labeled += 1
            continue
        if os.path.isfile(label_path):
            os.remove(label_path)
        name = os.path.basename(image_path)
        if name.startswith("UNLABELED_"):
            already_unlabeled += 1
            continue
        destination = os.path.join(directory, "UNLABELED_" + name)
        if os.path.exists(destination):
            raise SystemExit(f"refusing to overwrite existing file while repairing {bucket}: {destination}")
        os.rename(image_path, destination)
        repaired += 1

    marker = os.path.join(directory, "READ_ME_FIRST.txt")
    with open(marker, "w") as handle:
        handle.write(
            "These are POSITIVE mating frames that still need human boxes around EVERY visible mating pair.\n"
            "Use class 0 for every box, including simultaneous mating pairs in the same image.\n"
            "Do NOT train on an UNLABELED image as-is: a missing/empty label means background to YOLO.\n"
            "Images with a non-empty .txt label were preserved and are already hand-labelled.\n"
        )
    return {
        "repaired": repaired,
        "already_unlabeled": already_unlabeled,
        "hand_labeled": hand_labeled,
    }


def repair_manual_positive_buckets(out_dir):
    """Remove accidental empty labels from buckets that require human boxes."""
    repairs = {
        bucket: repair_unlabeled_positive_bucket(out_dir, bucket)
        for bucket in ("blackouts", "mating_coverage")
    }
    hard_positive_dir = os.path.join(out_dir, "hard_positives")
    if os.path.isdir(hard_positive_dir):
        marker = os.path.join(hard_positive_dir, "REVIEW_REQUIRED.txt")
        with open(marker, "w") as handle:
            handle.write(
                "These .txt files are MODEL PSEUDO-LABELS, not verified human labels.\n"
                "Review/correct every box and add EVERY other visible mating pair before training.\n"
                "The temporal ground truth proves a mating exists, but not that the model chose the right pair.\n"
            )
    return repairs


def _coverage_key(clip, mating_index, target_time):
    """Build the stable manifest key for one periodic coverage target."""
    return clip, int(mating_index), round(float(target_time), 3)


def _existing_coverage_keys(manifest_path):
    """Read coverage keys already written during a resumable harvest."""
    if not os.path.isfile(manifest_path):
        return set()
    keys = set()
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                keys.add(_coverage_key(row["video"], row["mating_index"], row["target_time_s"]))
            except (KeyError, TypeError, ValueError):
                continue
    return keys


def harvest_periodic_coverage(args, gt, holdout):
    """Save model-independent positive frames throughout every non-held-out mating."""
    if args.coverage_spacing <= 0:
        return {"new": 0, "existing": 0, "missing": 0, "manifest": None}

    import cv2

    directory = os.path.join(args.out, "mating_coverage")
    os.makedirs(directory, exist_ok=True)
    manifest_name = "coverage_manifest.preview.csv" if args.dry_run else "coverage_manifest.csv"
    manifest_path = os.path.join(args.out, manifest_name)
    existing = set() if args.dry_run else _existing_coverage_keys(manifest_path)
    append = bool(args.resume and os.path.isfile(manifest_path) and not args.dry_run)
    mode = "a" if append else "w"
    header = [
        "video", "mating_index", "interval_start_s", "interval_end_s", "target_time_s",
        "actual_time_s", "frame_index", "image", "needs_hand_label",
    ]
    new_count = 0
    existing_count = 0
    missing_count = 0

    with open(manifest_path, mode, encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if mode == "w" or os.path.getsize(manifest_path) == 0:
            writer.writerow(header)
        for clip, intervals in sorted(gt.items()):
            if clip in holdout:
                print(f"[coverage holdout] {clip}: skipped")
                continue
            video = find_video(args.video_dir, clip)
            if not video:
                print(f"[coverage missing] {clip}: no video in {args.video_dir}")
                continue
            cap = cv2.VideoCapture(video)
            if not cap.isOpened():
                print(f"[coverage unreadable] {clip}: {video}")
                cap.release()
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            clip_new = 0
            clip_existing = 0
            clip_missing = 0
            for mating_index, start, end, target in periodic_coverage_targets(
                    intervals, args.coverage_spacing):
                key = _coverage_key(clip, mating_index, target)
                if key in existing:
                    existing_count += 1
                    clip_existing += 1
                    continue
                frame_index = max(0, int(round(target * fps)))
                if frame_count:
                    frame_index = min(frame_index, frame_count - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    missing_count += 1
                    clip_missing += 1
                    continue
                actual_time = frame_index / fps
                base = f"UNLABELED_{clip}_m{mating_index:02d}_{stamp(actual_time)}"
                image_name = base + ".jpg"
                image_path = os.path.join(directory, image_name)
                if not args.dry_run and not os.path.exists(image_path):
                    if not cv2.imwrite(image_path, frame):
                        raise SystemExit(f"failed to write coverage image: {image_path}")
                writer.writerow([
                    clip, mating_index, f"{start:.3f}", f"{end:.3f}", f"{target:.3f}",
                    f"{actual_time:.3f}", frame_index, image_name, 1,
                ])
                handle.flush()
                existing.add(key)
                new_count += 1
                clip_new += 1
            cap.release()
            print(
                f"[coverage done] {clip}: new={clip_new} existing={clip_existing} "
                f"unreadable={clip_missing}"
            )

    return {
        "new": new_count,
        "existing": existing_count,
        "missing": missing_count,
        "manifest": manifest_path,
    }


def _write_coverage_readme(args, holdout, result, repairs):
    """Describe a coverage-only addition and any repaired labels."""
    path = os.path.join(args.out, "COVERAGE_README.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"""# Periodic mating coverage supplement

Ground truth: `{os.path.basename(args.gt)}`  |  held out: {sorted(holdout) or 'none'}

One frame was selected from the midpoint of every {args.coverage_spacing:g}-second slice of each labelled
mating. This selection does not use model confidence, so it adds the confident, ordinary positive examples
that failure-only mining skipped.

- New coverage images this pass: {result['new']}
- Coverage targets already present: {result['existing']}
- Targets that could not be read: {result['missing']}
- Blackout images repaired from unsafe empty labels: {repairs['blackouts']['repaired']}
- Existing hand-labelled blackout images preserved: {repairs['blackouts']['hand_labeled']}

Every `UNLABELED_*.jpg` in `mating_coverage/` and `blackouts/` is a **positive** image that still needs human
boxes around every visible mating pair (class 0). Do not put an unlabeled image into YOLO training:
missing/empty label means background. Non-empty hand-written labels were preserved. Pseudo-labels in
`hard_positives/` also require human review. The named holdout videos remain excluded.
""")


def augment_existing_harvest(args):
    """Add missing periodic coverage frames to an existing harvest folder."""
    if os.path.isdir(args.out) and os.listdir(args.out) and not args.resume:
        raise SystemExit(
            f"--out {args.out} is not empty. Add --resume to supplement it without overwriting existing files."
        )
    os.makedirs(args.out, exist_ok=True)
    gt = load_ground_truth(args.gt)
    holdout = {clip.strip() for clip in args.holdout.split(",") if clip.strip()}
    repairs = repair_manual_positive_buckets(args.out)
    result = harvest_periodic_coverage(args, gt, holdout)
    _write_coverage_readme(args, holdout, result, repairs)
    print("\n=== incremental coverage supplement ===")
    print(f"  new coverage frames       {result['new']}")
    print(f"  existing targets skipped {result['existing']}")
    print(f"  unreadable targets        {result['missing']}")
    print(f"  repaired blackout images {repairs['blackouts']['repaired']}")
    print(f"  manifest -> {result['manifest']}")
    print("\nNEXT: hand-label every UNLABELED image in mating_coverage/ and blackouts/.")


def harvest(args):
    """Run inference, classify candidates, select frames, and write the dataset."""
    import cv2                       # imported here so --help works without the heavy deps
    from ultralytics import YOLO

    gt = load_ground_truth(args.gt)
    holdout = {c.strip() for c in args.holdout.split(",") if c.strip()}

    # Fresh-directory guard: a rerun with different settings must not blend into a stale harvest
    # (old images linger and quietly pollute the retrain set). Refuse a non-empty --out unless --force.
    if os.path.isdir(args.out) and os.listdir(args.out) and not args.force:
        raise SystemExit(f"--out {args.out} exists and is not empty. Use a fresh dir or pass --force.")

    print(f"model (mining THIS model's failures): {args.model}")
    print("  buckets reflect where THIS model is wrong -- harvest with the model you will retrain from.")
    model = YOLO(args.model)

    buckets = ["hard_positives", "blackouts", "hard_negatives"]
    for b in buckets:
        os.makedirs(os.path.join(args.out, b), exist_ok=True)
    # Blackout frames are real matings the model missed. Keep an instruction file
    # beside them so they cannot be mistaken for ready-made background examples.
    with open(os.path.join(args.out, "blackouts", "READ_ME_FIRST.txt"), "w") as rf:
        rf.write("These frames are UNLABELLED on purpose (the model saw nothing during a real mating).\n"
                 "Draw the pair box (class 0) for each, THEN move them into training.\n"
                 "Do NOT train on them as-is: no label == background == the opposite of the point.\n"
                 "Filenames are prefixed UNLABELED_ so they are easy to spot and filter.\n")
    manifest_path = os.path.join(args.out, "manifest.csv")
    mf = open(manifest_path, "w", newline="")
    mw = csv.writer(mf)
    mw.writerow(["video", "time_s", "bucket", "conf", "needs_hand_label", "box_xywhn"])

    # per-bucket minimum seconds between saved frames (blackouts spaced wider to stay hand-labelable)
    spacing = {"hard_positives": args.pos_spacing, "blackouts": args.blackout_spacing,
               "hard_negatives": args.neg_spacing}
    totals = {b: 0 for b in buckets}

    for clip, intervals in sorted(gt.items()):
        if clip in holdout:
            print(f"[holdout] {clip}: skipped (kept out of training)")
            continue
        video = find_video(args.video_dir, clip)
        if not video:
            print(f"[missing] {clip}: no video in {args.video_dir}")
            continue
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(fps / args.fps_sample)))
        last_saved = {b: -1e9 for b in buckets}
        kept = {b: 0 for b in buckets}
        fi = 0
        while True:
            if args.limit_per_video and sum(kept.values()) >= args.limit_per_video:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                break
            t = fi / fps
            inside = in_any_interval(t, intervals)

            res = model(frame, conf=args.weak_lo, verbose=False)[0]
            confs = res.boxes.conf.tolist() if res.boxes is not None else []
            best = max(range(len(confs)), key=lambda k: confs[k]) if confs else None
            best_conf = confs[best] if best is not None else 0.0

            bucket = classify_frame(inside, best is not None, best_conf, args.strong, args.fp_conf)
            box = res.boxes.xywhn[best].tolist() if bucket == "hard_positives" else None

            if bucket and (t - last_saved[bucket]) >= spacing[bucket]:
                last_saved[bucket] = t
                kept[bucket] += 1
                totals[bucket] += 1
                base = f"{clip}_{stamp(t)}"
                if bucket == "hard_positives":
                    base += f"_c{best_conf:.2f}"
                elif bucket == "blackouts":
                    base = "UNLABELED_" + base                 # obvious + filterable; no label written
                img_path = os.path.join(args.out, bucket, base + ".jpg")
                if not args.dry_run:
                    cv2.imwrite(img_path, frame)
                    if bucket != "blackouts":
                        # A blackout needs a human-drawn positive box before training.
                        with open(os.path.join(args.out, bucket, base + ".txt"), "w") as tf:
                            if box is not None:                # hard positive: class 0, normalized xywh
                                tf.write(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
                            # hard_negatives get an empty file on purpose = background
                needs_hand = 1 if bucket in {"blackouts", "hard_positives"} else 0
                mw.writerow([clip, f"{t:.1f}", bucket, f"{best_conf:.3f}", needs_hand,
                             "" if box is None else " ".join(f"{v:.4f}" for v in box)])
            fi += stride
            if n_frames and fi >= n_frames:
                break
        cap.release()
        print(f"[done] {clip}: pos={kept['hard_positives']} blackout={kept['blackouts']} "
              f"neg={kept['hard_negatives']}")

    mf.close()
    repairs = repair_manual_positive_buckets(args.out)
    coverage = harvest_periodic_coverage(args, gt, holdout)
    _write_readme(args, totals, holdout, coverage)
    if args.coverage_spacing > 0:
        _write_coverage_readme(args, holdout, coverage, repairs)
    print("\n=== harvest totals ===")
    for b in buckets:
        print(f"  {b:15s} {totals[b]}")
    print(f"  manifest -> {manifest_path}")
    if totals["blackouts"]:
        print(f"\n  NEXT: hand-label the {totals['blackouts']} frames in blackouts/ (draw the pair box).")
        print("  hard_positives/ are pseudo-labelled (review all); hard_negatives/ are background (empty).")
    if coverage["new"]:
        print(f"  ALSO: hand-label the {coverage['new']} frames in mating_coverage/.")


def _write_readme(args, totals, holdout, coverage):
    """Write bucket definitions, settings, counts, and review requirements."""
    p = os.path.join(args.out, "HARVEST_README.md")
    coverage_section = ""
    if args.coverage_spacing > 0:
        coverage_section = f"""
- **mating_coverage/** ({coverage['new']}) — one model-independent frame from each
  {args.coverage_spacing:g}-second slice of every true mating. These are `UNLABELED_*.jpg` files with no
  label; HAND-LABEL all of them. This adds ordinary confident examples skipped by failure-only mining.
"""
    with open(p, "w") as f:
        f.write(f"""# Harvest for retraining

Model: `{os.path.basename(args.model)}`  |  GT: `{os.path.basename(args.gt)}`  |  held out: {sorted(holdout) or 'none'}

Sampled ~{args.fps_sample} fps; kept only frames the model got wrong or was unsure on.

- **hard_positives/** ({totals['hard_positives']}) — true mating, model gave a weak box (< {args.strong}).
  Pseudo-labelled with the model's highest-confidence box. HUMAN-REVIEW every label and add any other
  simultaneously mating pairs before training.
- **blackouts/** ({totals['blackouts']}) — true mating, model saw nothing. Files are `UNLABELED_*.jpg` with
  **no label file on purpose**. HAND-LABEL each (draw the pair box, class 0), THEN move it into training.
  Do not train on them as-is: no/empty label trains as background — the opposite of the point. This is the
  bucket that fixes the splits.
- **hard_negatives/** ({totals['hard_negatives']}) — no mating, model fired anyway. Empty label = background.
  Teaches the model NOT to fire here (the phantom overcounts).
{coverage_section}

Labels are YOLO format (`0 xc yc w h`, normalized), single class `mating_pair`. Drop the labelled buckets
straight into the retrain set.

Caveats:
- These buckets are **this model's** failures. Harvest with the model you will retrain from — a different
  model fails on different frames.
- `--holdout` only kept the named clips out of THIS harvest. It does not prove they were absent from earlier
  harvests or tuning, so treat them as a retraining holdout, not a pristine final test set.
- hard_positives are the model's own boxes (pseudo-labels): ground truth proves a mating exists at that time,
  not that the box is spatially right or that every simultaneous pair was included. Review all of them.
""")


def main():
    """Parse command-line arguments and run full or coverage-only harvesting."""
    ap = argparse.ArgumentParser(description="GT-anchored hard-example harvester for mating retraining.")
    ap.add_argument("--gt", required=True, help="ground truth CSV (video_filename,n_true,m1s,m1e,...)")
    ap.add_argument("--video-dir", required=True, help="folder with the (timestamped) mp4s")
    ap.add_argument("--model", help="pair-box model .pt or .engine; not needed with --coverage-only")
    ap.add_argument("--out", required=True, help="output folder for harvest buckets + manifests")
    ap.add_argument("--holdout", default="", help="comma-sep clip names to keep OUT of training")
    ap.add_argument("--fps-sample", type=float, default=2.0, help="frames/sec to sample (default 2)")
    ap.add_argument("--weak-lo", type=float, default=0.05, help="floor conf to count any detection")
    ap.add_argument("--strong", type=float, default=0.35, help="at/above this the model is 'already right'")
    ap.add_argument("--fp-conf", type=float, default=0.25, help="outside-interval detection >= this = negative")
    ap.add_argument("--pos-spacing", type=float, default=2.0, help="min seconds between hard positives")
    ap.add_argument("--blackout-spacing", type=float, default=5.0, help="min seconds between blackout frames")
    ap.add_argument("--neg-spacing", type=float, default=3.0, help="min seconds between hard negatives")
    ap.add_argument("--limit-per-video", type=int, default=0, help="cap saved frames per video (0 = no cap)")
    ap.add_argument("--coverage-spacing", type=float, default=0.0,
                    help="also hand-label one frame per N-second slice of every true mating (30 recommended)")
    ap.add_argument("--coverage-only", action="store_true",
                    help="skip model inference; only add periodic positive coverage frames")
    ap.add_argument("--resume", action="store_true",
                    help="safely add --coverage-only results to an existing harvest")
    ap.add_argument("--dry-run", action="store_true",
                    help="count/plan buckets + write the manifest, but no images/labels. Still runs "
                         "every model inference (that IS the slow part) -- not a metadata-only preview.")
    ap.add_argument("--force", action="store_true", help="allow writing into a non-empty --out dir")
    args = ap.parse_args()
    if not os.path.isfile(args.gt):
        sys.exit(f"no GT file: {args.gt}")
    if args.coverage_only:
        if args.coverage_spacing <= 0:
            sys.exit("--coverage-only requires --coverage-spacing greater than zero")
        augment_existing_harvest(args)
    else:
        if args.resume:
            sys.exit("--resume is only supported with --coverage-only; use a fresh --out for model mining")
        if not args.model:
            sys.exit("--model is required unless --coverage-only is used")
        harvest(args)


if __name__ == "__main__":
    main()
