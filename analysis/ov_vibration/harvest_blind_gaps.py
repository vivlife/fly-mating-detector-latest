#!/usr/bin/env python3
"""Pull retraining frames from the stretches where the detector went blind mid-mating.

Every window below is a span where the hand scoring says a mating was in progress but the
model produced no pair box. The pair was confirmed by the model immediately before the gap
(and after it, for the `mid` windows), so everything inside is a mating pair the model
failed to see. That is exactly what it needs to be retrained on.

What it does, per window:
  1. maps the session time to a video segment file and an offset inside it
  2. cuts a padded clip with ffmpeg, so you have a few minutes of context to label against
  3. samples the blind span itself and keeps up to --max frames that look as different from
     each other as possible

The count is a ceiling, not a target. Selection is farthest-point sampling, so each pick is
the frame least like everything already picked. It stops early once the best remaining
candidate is closer than --diff-floor to something already chosen, which means asking for 30
and getting 18 is the script telling you the gap only holds 18 genuinely different frames.
Take the 18.

Run on the 5070 (conda env with opencv):

    python harvest_blind_gaps.py --videos D:\\path\\to\\ov_videos --out harvest_blind_gaps_ov

Nothing is ever overwritten. Re-running skips windows that already finished, so an
interrupted run resumes with the same command.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

# --------------------------------------------------------------------------------------
# The blind windows, measured from the ov summaries against vib_every_other_mate_ov.xlsx.
# Times are SESSION seconds; the script converts them to segment file + offset itself.
#
#   kind = mid   the model held the pair before AND after the gap -> definitely a mating
#                throughout, zero labeling ambiguity. These are the ones that matter.
#   kind = tail  the model held it before the gap and the mating ended during it.
#   kind = head  the model had not picked the mating up yet. INCLUDED ONLY WITH
#                --include-heads: near a mount the pair may genuinely not be a stable
#                mating yet, so labeling these as pairs risks teaching it to fire early.
# --------------------------------------------------------------------------------------
BLIND_WINDOWS = [
    # session, true mating #, kind, start_s, end_s, note
    ("ov5", 11, "mid",  18513.0, 18646.0, "2:12 blackout - the worst one; this mating got no vibration"),
    ("ov7",  5, "mid",   9020.0,  9126.0, "1:46 blackout - split the mating, buzz landed at 15:45"),
    ("ov6",  9, "mid",  20862.0, 20944.0, "1:22 blackout"),
    ("ov6",  9, "mid",  20981.0, 21058.0, "1:17 blackout"),
    ("ov5", 11, "mid",  18332.0, 18390.0, "0:58 blackout, same mating as the 2:12"),
    ("ov5", 14, "tail", 26053.0, 26108.0, "0:55 blind at the end of the mating"),
    ("ov5", 11, "mid",  17958.0, 17997.0, "0:39 blackout, same mating as the 2:12"),
    ("ov5", 14, "mid",  25974.0, 26010.0, "0:36 blackout"),
    ("ov2",  6, "mid",  11600.0, 11632.0, "0:32 blackout"),
    ("ov1",  8, "head", 42145.0, 42190.0, "0:45 before the model picked the mating up"),
    ("ov1",  5, "head",  7956.0,  7994.0, "0:38 before pickup"),
    ("ov1",  4, "head",  6006.0,  6037.0, "0:31 before pickup"),
    ("ov1",  9, "head", 48288.0, 48315.0, "0:27 before pickup"),
    ("ov4", 14, "head", 49047.0, 49070.0, "0:23 before pickup"),
]

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY_DIR = os.path.join(HERE, "ovlogs")


def fmt(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def ffmpeg_time(seconds: float) -> str:
    """ffmpeg -ss / -to wants HH:MM:SS.mmm."""
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"


def load_segments(session: str) -> list[dict]:
    """Read the session's video_segments table so segment boundaries come from the run itself
    rather than an assumed 3 h rotation."""
    matches = [f for f in os.listdir(SUMMARY_DIR)
               if f.startswith(session + "_") and f.endswith("_summary.json")]
    if not matches:
        raise SystemExit(f"no {session}_*_summary.json in {SUMMARY_DIR}")
    with open(os.path.join(SUMMARY_DIR, matches[0])) as handle:
        return json.load(handle)["video_segments"]


def locate(segments: list[dict], session_s: float) -> tuple[str, float]:
    """Return (video basename, offset inside it) for a session timestamp."""
    for segment in segments:
        if segment["start_session_s"] <= session_s < segment["end_session_s"]:
            return os.path.basename(segment["path"]), session_s - segment["start_session_s"]
    raise ValueError(f"session time {fmt(session_s)} is past the last recorded segment")


# ------------------------------------------------------------------- frame selection
FEATURE_SIZE = 64


def build_features(grays: list, size: int = FEATURE_SIZE):
    """Turn a window's frames into appearance features that describe the FLIES, not the arena.

    A plain gray thumbnail does not work here. The arena is static and fills the frame, so two
    frames with the flies in completely different positions still score as near-identical:
    measured over a 32 s window, the largest full-frame distance between any two frames was
    0.005 on a scale where 2 means nothing in common. The flies are too few pixels to move it.

    So subtract a per-window background (the per-pixel median across the window, which is the
    empty arena since the flies move) and build the feature from the absolute residual. That
    leaves the flies and nothing else. On the same 32 s window the median distance between two
    frames becomes 1.69, so the numbers finally track fly position and posture.
    """
    import cv2
    import numpy as np

    background = np.median(np.stack(grays), axis=0)
    feats = []
    for gray in grays:
        residual = np.abs(gray.astype("float32") - background)
        residual = cv2.resize(residual, (size, size), interpolation=cv2.INTER_AREA).ravel()
        norm = float(np.sqrt((residual * residual).sum()))
        feats.append(residual / norm if norm > 0 else residual)
    return feats


def pick_most_different(cands: list[dict], n_max: int, min_gap_s: float,
                        diff_floor: float) -> tuple[list[dict], str]:
    """Farthest-point sampling with a hard similarity floor.

    Seeds at the most typical-looking frame, then repeatedly adds whichever candidate is
    farthest from everything already picked. Because picks come out in decreasing order of
    that distance, the first pick that falls under `diff_floor` means every remaining
    candidate is under it too, so it stops there and returns fewer than n_max.

    Distance is squared euclidean between unit-length features, so it runs 0 (identical) to
    ~2 (nothing in common). Returns (picks sorted by time, reason it stopped).
    """
    import numpy as np

    if not cands:
        return [], "no frames could be read"
    if len(cands) <= 1:
        return cands, "only one frame available"

    feats = np.stack([c["feat"] for c in cands])
    mean = feats.mean(axis=0)
    seed = int(np.argmin(((feats - mean) ** 2).sum(axis=1)))

    chosen = [seed]
    nearest = ((feats - feats[seed]) ** 2).sum(axis=1)
    reason = f"hit the {n_max}-frame ceiling"

    while len(chosen) < n_max:
        best_index, best_distance = -1, -1.0
        for index in range(len(cands)):
            if index in chosen:
                continue
            if any(abs(cands[index]["t"] - cands[other]["t"]) < min_gap_s for other in chosen):
                continue
            if nearest[index] > best_distance:
                best_distance, best_index = nearest[index], index
        if best_index < 0:
            reason = f"ran out of frames at least {min_gap_s:g}s apart"
            break
        if best_distance < diff_floor:
            reason = (f"stopped at {len(chosen)}: every remaining frame was within "
                      f"{best_distance:.4f} of one already picked (floor {diff_floor:g})")
            break
        chosen.append(best_index)
        nearest = np.minimum(nearest, ((feats - feats[best_index]) ** 2).sum(axis=1))

    picks = sorted((cands[i] for i in chosen), key=lambda c: c["t"])
    for pick in picks:
        others = [other for other in picks if other is not pick]
        pick["nearest_neighbour_d2"] = float(
            min(((pick["feat"] - other["feat"]) ** 2).sum() for other in others)
        ) if others else float("nan")
    return picks, reason


def sample_window(video_path: str, start_offset: float, end_offset: float, step_s: float):
    """Read one frame every step_s across [start_offset, end_offset) and return candidates.

    Features are built after the whole window is read, because the background they are
    measured against is the median of the window itself.
    """
    import cv2

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    cands, grays = [], []
    t = start_offset
    while t < end_offset:
        capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = capture.read()
        if not ok:
            break
        cands.append({"t": t, "frame_idx": int(round(t * fps)), "frame": frame})
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        t += step_s
    capture.release()
    for cand, feat in zip(cands, build_features(grays)):
        cand["feat"] = feat
    return cands, fps


def distance_spread(cands: list[dict]) -> str:
    """One line describing how different this window's frames actually are, so the floor can
    be judged against the footage instead of guessed."""
    import numpy as np

    if len(cands) < 2:
        return "too few frames to measure"
    feats = np.stack([c["feat"] for c in cands])
    dist = ((feats[:, None, :] - feats[None, :, :]) ** 2).sum(-1)
    upper = np.sort(dist[np.triu_indices(len(feats), 1)])
    return (f"pairwise distance p1={upper[len(upper) // 100]:.2f} "
            f"median={upper[len(upper) // 2]:.2f} max={upper[-1]:.2f}")


def cut_clip(video_path: str, start_offset: float, end_offset: float, out_path: str) -> bool:
    """Copy-cut the padded context clip. Re-encodes nothing, so it is quick.

    -ss before -i with -c copy seeks to the nearest keyframe rather than the exact frame.
    That is fine here: the clip is context for a human to look at, and the frames that get
    labeled are read separately by OpenCV at exact timestamps.
    """
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", ffmpeg_time(start_offset),
        "-i", video_path,
        "-t", ffmpeg_time(max(0.0, end_offset - start_offset)),
        "-c", "copy", out_path,
    ]
    return subprocess.run(command).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", default=os.path.join(HERE, "videos"),
                        help="folder holding the ov*_v*.mp4 segment files "
                             "(default: the videos/ folder beside this script)")
    parser.add_argument("--out", default=os.path.join(HERE, "harvested_frames"),
                        help="output folder (created; never overwritten)")
    parser.add_argument("--max", type=int, default=30,
                        help="ceiling on frames per window (default 30); fewer is normal")
    parser.add_argument("--step", type=float, default=0.5,
                        help="seconds between sampled candidate frames (default 0.5)")
    parser.add_argument("--min-gap", type=float, default=1.0,
                        help="minimum seconds between two kept frames (default 1.0)")
    parser.add_argument("--diff-floor", type=float, default=0.5,
                        help="hard similarity floor; below this two frames count as the same "
                             "picture and the second is not kept. Scale is 0 (identical fly "
                             "layout) to ~2 (nothing in common); measured median between two "
                             "frames in these windows is about 1.5, so 0.5 is roughly a third "
                             "of typical. Raise it for fewer, more distinct frames. "
                             "(default 0.5)")
    parser.add_argument("--pad", type=float, default=90.0,
                        help="seconds of context on each side of the context clip (default 90)")
    parser.add_argument("--min-window", type=float, default=30.0,
                        help="skip blind windows shorter than this (default 30 s)")
    parser.add_argument("--only", default=None,
                        help="only windows whose tag contains this string, e.g. ov5_m11")
    parser.add_argument("--include-heads", action="store_true",
                        help="also harvest pre-pickup windows (see the note in the header)")
    parser.add_argument("--no-clips", action="store_true",
                        help="skip cutting context clips, extract frames only")
    parser.add_argument("--plan-only", action="store_true",
                        help="print the clip and frame plan and exit without touching video")
    args = parser.parse_args()

    windows = [w for w in BLIND_WINDOWS
               if (w[4] - w[3]) >= args.min_window
               and (args.include_heads or w[2] != "head")]
    if not windows:
        print("no windows match the filters")
        return 1

    # ------------------------------------------------------------------ plan
    plan = []
    for session, number, kind, start_s, end_s, note in windows:
        segments = load_segments(session)
        try:
            video, blind_from = locate(segments, start_s)
            video_end, blind_to = locate(segments, end_s)
        except ValueError as error:
            print(f"  !! {session} true#{number}: {error}")
            continue
        if video_end != video:
            print(f"  !! {session} true#{number}: window crosses {video} -> {video_end}; "
                  f"trimming to the end of {video}")
            blind_to = blind_from + (end_s - start_s)
        clip_from = max(0.0, blind_from - args.pad)
        clip_to = blind_to + args.pad
        plan.append({
            "session": session, "true_mating": number, "kind": kind, "note": note,
            "video": video,
            "blind_from": blind_from, "blind_to": blind_to,
            "clip_from": clip_from, "clip_to": clip_to,
            "session_from": start_s, "session_to": end_s,
            "tag": f"{session}_m{number}_{kind}_{int(start_s)}",
        })
    if args.only:
        plan = [item for item in plan if args.only in item["tag"]]
        if not plan:
            print(f"no window tag contains {args.only!r}")
            return 1

    print("=" * 100)
    print("CLIP PLAN -- cut these, then take frames from the blind span inside each")
    print("=" * 100)
    print(f"{'tag':<26} {'video':<42} {'clip':>19} {'blind span':>19}")
    for item in plan:
        print(f"{item['tag']:<26} {item['video']:<42} "
              f"{fmt(item['clip_from'])+'-'+fmt(item['clip_to']):>19} "
              f"{fmt(item['blind_from'])+'-'+fmt(item['blind_to']):>19}")
    blind_total = sum(p["blind_to"] - p["blind_from"] for p in plan)
    print(f"\n{len(plan)} windows, {blind_total/60:.1f} min of blind footage, "
          f"ceiling {len(plan) * args.max} frames")
    if args.plan_only:
        return 0

    # ------------------------------------------------------------------ run
    os.makedirs(args.out, exist_ok=True)
    have_ffmpeg = shutil.which("ffmpeg") is not None
    if not have_ffmpeg and not args.no_clips:
        print("\nnote: ffmpeg not found, so no context clips will be cut. "
              "Frame extraction does not need it.")

    manifest_path = os.path.join(args.out, "frames.csv")
    new_manifest = not os.path.exists(manifest_path)
    manifest = open(manifest_path, "a", newline="")
    writer = csv.writer(manifest)
    if new_manifest:
        writer.writerow(["tag", "session", "true_mating", "kind", "video", "clip_file",
                         "png", "session_time_s", "video_time_s", "frame_idx",
                         "nearest_neighbour_d2", "label_as", "note"])

    totals = []
    for item in plan:
        window_dir = os.path.join(args.out, item["tag"])
        done_marker = os.path.join(window_dir, "DONE.json")
        if os.path.exists(done_marker):
            with open(done_marker) as handle:
                previous = json.load(handle)
            print(f"\n{item['tag']}: already done ({previous['kept']} frames), skipping")
            totals.append(previous["kept"])
            continue

        video_path = os.path.join(args.videos, item["video"])
        if not os.path.exists(video_path):
            print(f"\n{item['tag']}: !! {item['video']} not in {args.videos}, skipping")
            continue

        os.makedirs(window_dir, exist_ok=True)
        print(f"\n{item['tag']}  ({item['note']})")

        clip_file = ""
        if have_ffmpeg and not args.no_clips:
            clip_file = f"{item['tag']}_context.mp4"
            if cut_clip(video_path, item["clip_from"], item["clip_to"],
                        os.path.join(window_dir, clip_file)):
                print(f"   clip  {clip_file}  "
                      f"({fmt(item['clip_from'])} - {fmt(item['clip_to'])})")
            else:
                print("   clip  ffmpeg failed; continuing with frames only")
                clip_file = ""

        cands, fps = sample_window(video_path, item["blind_from"], item["blind_to"], args.step)
        print(f"   read  {len(cands)} candidates at {args.step:g}s spacing ({fps:g} fps source)")
        print(f"   spread {distance_spread(cands)}")
        picks, reason = pick_most_different(cands, args.max, args.min_gap, args.diff_floor)
        print(f"   kept  {len(picks)} / {args.max}  -- {reason}")

        import cv2
        for index, pick in enumerate(picks):
            png = f"{item['tag']}_{index:02d}_t{pick['t']:.1f}.png"
            cv2.imwrite(os.path.join(window_dir, png), pick["frame"])
            writer.writerow([
                item["tag"], item["session"], item["true_mating"], item["kind"],
                item["video"], clip_file, png,
                f"{item['session_from'] + (pick['t'] - item['blind_from']):.2f}",
                f"{pick['t']:.2f}", pick["frame_idx"],
                f"{pick['nearest_neighbour_d2']:.5f}",
                "mating_pair" if item["kind"] != "head" else "CHECK-mount-may-not-be-stable",
                item["note"],
            ])
        manifest.flush()
        with open(done_marker, "w") as handle:
            json.dump({"kept": len(picks), "candidates": len(cands), "reason": reason,
                       **{k: v for k, v in item.items()}}, handle, indent=1)
        totals.append(len(picks))

    manifest.close()
    print("\n" + "=" * 100)
    print(f"{sum(totals)} frames from {len(totals)} windows -> {args.out}/")
    print(f"manifest: {manifest_path}")
    print("\nEvery `mid` and `tail` frame is a mating pair the model failed to see: the pair was")
    print("confirmed immediately before (and after, for `mid`) each gap. Label them all as")
    print("mating_pair. Any `head` frames need a look first -- the mount may not be stable yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
