#!/usr/bin/env python3
"""Build an FP32 engine from a retrained checkpoint, replay a whole session offline, and score
the result against the hand-scored ground truth.

This answers the only question that matters after retraining: on real footage, how many matings
does the program find, does it get their count right, and would the every-other-mating vibration
have landed on the right ones.

Three steps, each skippable:
  1. export   <weights>.pt -> <weights>_fp32.engine   (TensorRT, half=False)
  2. replay   run offline_runner over the session video with the live settings
  3. score    line the result up against vib_every_other_mate_ov.xlsx

The replay uses the SAME configuration the live Jetson ran (run_main.sh), including the
per-session fly length the live run measured. Change one of those and the comparison against
the live baseline stops meaning anything.

The vibration is handled with --observed-stimulus-at-frame. The relay physically shook the
plate for about 9.5 s during the live run, and the pair scatters while it does. The frames where
that happened are read out of the session's own summary and handed to the runner, which arms
the same hard lock the live program used. The buzz is replayed as an OBSERVED event, not a
predicted one, so it protects the mating without being scored as an output the model earned.

    python validate_model.py --weights runs\\detect\\train\\weights\\best.pt --session ov7

ov7 is the default because it is the only session whose entire ground truth (all 5 matings)
fits inside one 3-hour segment, and because it contains the 1:46 blackout that split true
mating 5. If the retrained model holds that mating together, the fix worked.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY_DIR = os.path.join(HERE, "ovlogs")

# Exactly what run_main.sh exports. The replay is only comparable to the live run if these match.
LIVE_ENV = {
    "FLY_MATING_PAIR_ONLY": "1",
    "FLY_MATING_PAIR_CONF": "0.35",
    "FLY_MATING_PAIR_SUSTAIN_CONF": "0.35",
    "FLY_MATING_REJOIN_SECONDS": "18",
    "FLY_MATING_END_GRACE_SECONDS": "10",
    "FLY_MATING_POST_STIMULUS_CONTINUITY_S": "60",
    "FLY_MATING_POST_STIMULUS_LOCK_PADDING_S": "3",
    "FLY_MATING_POST_STIMULUS_REACQUIRE_FL": "20",
    "FLY_MATING_PERSIST_FRACTION": "0.8",
    "FLY_MATING_PERSIST_WINDOW_S": "8",
    "FLY_MATING_PERSIST_MIN_S": "8",
    "FLY_MATING_PERSIST_GAP_S": "0.6",
    "FLY_MATING_SAME_MATING_REACQUIRE_FL": "6",
    "FLY_MATING_REJOIN_DISTANCE_FL": "2.5",
    "FLY_MATING_REJOIN_SHORT_GAP_S": "3",
    "FLY_MATING_REJOIN_SHORT_GAP_REACQUIRE_FL": "8",
    "FLY_MATING_PAIR_ONLY_ACTIVE_REACQUIRE_FL": "3",
    "FLY_MATING_PAIR_ONLY_EXCLUSIVE_CONFIRMATION": "1",
    "FLY_MATING_MIN_VALID_DURATION_S": "240",
    "FLY_MATING_STIMULATED_MIN_VALID_DURATION_S": "120",
    "FLY_MATING_PAIR_COVERAGE_END": "1",
    "FLY_MATING_PAIR_END_WINDOW_SECONDS": "50",
    "FLY_MATING_PAIR_END_FRACTION": "0.70",
    "FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION": "0.70",
    "FLY_MATING_VERIFY_ENABLED": "0",
    "FLY_MATING_REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS": "1",
    "FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S": "5",
    "FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION": "0.70",
    "FLY_MATING_PUNISHMENT_OUTPUTS": "0",   # offline: no relay, the buzz is replayed as observed
}


def session_summary(session: str) -> dict:
    matches = glob.glob(os.path.join(SUMMARY_DIR, f"{session}_*_summary.json"))
    if not matches:
        raise SystemExit(f"no {session}_*_summary.json in {SUMMARY_DIR}")
    with open(matches[0]) as handle:
        return json.load(handle)


def session_plan(session: str, segment: int) -> dict:
    """Pull the live run's own numbers: video file, fly length, fps, and buzz frames."""
    data = session_summary(session)
    segments = data["video_segments"]
    if segment > len(segments):
        raise SystemExit(f"{session} has {len(segments)} segment(s), asked for v{segment}")
    chosen = segments[segment - 1]
    fps = data["fps"]
    start, end = chosen["start_session_s"], chosen["end_session_s"]

    buzz_frames = []
    for record in list(data.get("matings", [])) + list(data.get("discarded_matings", [])):
        for punishment in record.get("punishments", []):
            when = punishment.get("delivery_session_time_s")
            if punishment.get("delivered") and when is not None and start <= when < end:
                buzz_frames.append(int(round((when - start) * fps)))
    return {
        "video": os.path.basename(chosen["path"]),
        "fly_length_px": data["fly_length_px"],
        "fps": fps,
        "segment_start_s": start,
        "segment_end_s": end,
        "buzz_frames": sorted(buzz_frames),
        "live_valid_matings": data["n_valid_completed_matings"],
    }


def export_engine(weights: str, out_path: str) -> str:
    """FP32 TensorRT engine. half=False on purpose: this is a correctness check, and FP16
    rounding is one more thing that could explain a difference. Ship FP16 once it passes."""
    from ultralytics import YOLO

    print(f"exporting {weights} -> FP32 engine (this takes a few minutes)")
    produced = YOLO(weights).export(format="engine", half=False, imgsz=640,
                                    device=0, simplify=False, workspace=2)
    produced = str(produced)
    if os.path.abspath(produced) != os.path.abspath(out_path):
        os.replace(produced, out_path)
    print(f"  wrote {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="retrained .pt to export and test")
    parser.add_argument("--model", help="use this .pt/.engine directly, skipping the export")
    parser.add_argument("--session", default="ov7", help="ov1, ov2, ov4-ov8 (default ov7)")
    parser.add_argument("--segment", type=int, default=1,
                        help="which _v# file to replay (default 1)")
    parser.add_argument("--videos", default=os.path.join(HERE, "videos"),
                        help="folder holding the session videos")
    parser.add_argument(
        "--package",
        default=os.path.abspath(os.path.join(HERE, "..", "..")),
        help="folder containing mating_detector_v7 (default: repository root)",
    )
    parser.add_argument("--out", default=os.path.join(HERE, "validation"),
                        help="where to put the summary and report")
    parser.add_argument("--tag", default="retrained", help="name for this run's output files")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="stop early; useful for a quick smoke test")
    parser.add_argument("--no-buzz-replay", action="store_true",
                        help="do NOT replay the live vibrations (they will look like "
                             "unexplained dropouts; only for comparison)")
    parser.add_argument("--score-only", action="store_true",
                        help="skip export and replay, just score an existing summary")
    args = parser.parse_args()

    plan = session_plan(args.session, args.segment)
    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, f"{args.session}_v{args.segment}_{args.tag}.json")

    print(f"session {args.session} segment v{args.segment}")
    print(f"  video          : {plan['video']}")
    print(f"  fly length     : {plan['fly_length_px']:.3f} px   (as measured live)")
    print(f"  fps            : {plan['fps']:g}")
    print(f"  live vibrations: {len(plan['buzz_frames'])} at frame(s) "
          f"{', '.join(str(f) for f in plan['buzz_frames']) or 'none'}")
    print(f"  live baseline  : {plan['live_valid_matings']} valid matings over the whole session")

    if not args.score_only:
        model = args.model
        if not model:
            if not args.weights:
                parser.error("give --weights (to export) or --model (to use as-is)")
            engine = os.path.splitext(args.weights)[0] + "_fp32.engine"
            model = engine if os.path.exists(engine) else export_engine(args.weights, engine)
            if os.path.exists(engine) and model == engine:
                print(f"  model          : {engine}")
        video = os.path.join(args.videos, plan["video"])
        if not os.path.exists(video):
            print(f"\nERROR: {video} not found. Point --videos at the folder holding it.")
            return 1

        # The replay runs `python -m mating_detector_v7.offline_runner`, so --package must be
        # the folder CONTAINING the mating_detector_v7 package, not the package itself.
        package = os.path.abspath(args.package)
        if not os.path.isdir(os.path.join(package, "mating_detector_v7")):
            print(f"\nERROR: no mating_detector_v7 package under {package}")
            print("Copy the MAIN_mating folder to this machine, then pass its path:")
            print("    --package <folder containing mating_detector_v7>")
            return 1

        command = [
            sys.executable, "-m", "mating_detector_v7.offline_runner", video,
            "--mating-model", model,
            "--pair-conf", LIVE_ENV["FLY_MATING_PAIR_CONF"],
            "--fly-length-px", f"{plan['fly_length_px']:.6f}",
            "--fps", str(int(plan["fps"])),
            "--no-verify",
            "--summary", summary_path,
        ]
        if plan["buzz_frames"] and not args.no_buzz_replay:
            command += ["--observed-stimulus-at-frame"] + [str(f) for f in plan["buzz_frames"]]
        if args.max_frames:
            command += ["--max-frames", str(args.max_frames)]

        env = dict(os.environ)
        env.update(LIVE_ENV)
        env["FLY_MATING_MATING_MODEL"] = model
        env["PYTHONPATH"] = package + os.pathsep + env.get("PYTHONPATH", "")

        print(f"\nreplaying (a full 3 h segment is about {int(plan['fps']) * 10800:,} frames)")
        print("  " + " ".join(command))
        result = subprocess.run(command, env=env, cwd=package)
        if result.returncode != 0:
            print("\nthe replay failed; nothing was scored")
            return result.returncode

    if not os.path.exists(summary_path):
        print(f"\nERROR: no summary at {summary_path}")
        return 1

    # ---------------------------------------------------------------- score
    sys.path.insert(0, HERE)
    from diagnose_ov import load_truth, diagnose

    report = diagnose(args.session, summary_path, load_truth())
    report_path = os.path.join(args.out, f"{args.session}_v{args.segment}_{args.tag}.txt")
    with open(report_path, "w") as handle:
        handle.write(report)
    print("\n" + report)
    print(f"report written to {report_path}")
    print("\nOnly matings inside this segment can be scored. Rows past the end of "
          f"v{args.segment} will read as MISSED because the video stops, not because the model did.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
