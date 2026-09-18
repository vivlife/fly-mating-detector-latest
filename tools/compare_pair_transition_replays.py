"""Compare stable lifecycle logic with the optional pair-transition handoff.

The command runs Control3, mating91, and mating93 through both configurations
using one shared detection cache. It matches predicted events to the labeled
starts, counts false and missed events, records transition-based ends, and reports
delivered and historically observed vibrations. The model is run once per video;
the second configuration reuses the cached boxes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, Iterable, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.replay_jetson_stimuli import (  # noqa: E402
    find_video,
    load_protocol,
    stimulus_frames,
)


VARIANTS = {
    "stable_baseline": {
        "FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF": "0",
        "FLY_MATING_MIN_VALID_DURATION_S": "120",
    },
    "transition_handoff": {
        "FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF": "1",
        "FLY_MATING_PAIR_ONLY_TRANSITION_MIN_HOST_S": "120",
        "FLY_MATING_PAIR_ONLY_TRANSITION_HOST_ABSENCE_S": "2",
        "FLY_MATING_PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL": "8",
        "FLY_MATING_MIN_VALID_DURATION_S": "120",
    },
}

CALIBRATED_FLY_LENGTHS = {
    "control3": 33.6,
    "mating91": 31.210254725009854,
    "mating93": 28.999310336626973,
}
DEFAULT_PAIR_CONF = 0.35


def live_environment(pair_conf: float, variant: str) -> dict:
    """Return the fixed live settings plus one named handoff variant."""
    environment = os.environ.copy()
    environment.update({
        "FLY_MATING_PAIR_ONLY": "1",
        "FLY_MATING_PAIR_CONF": str(pair_conf),
        "FLY_MATING_PAIR_SUSTAIN_CONF": str(pair_conf),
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
        "FLY_MATING_PAIR_COVERAGE_END": "1",
        "FLY_MATING_PAIR_END_WINDOW_SECONDS": "50",
        "FLY_MATING_PAIR_END_FRACTION": "0.70",
        "FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION": "0.70",
        "FLY_MATING_VERIFY_ENABLED": "0",
        "FLY_MATING_YOLO_DEVICE": "0",
        "FLY_MATING_YOLO_HALF": "0",
        "FLY_MATING_PUNISHMENT_OUTPUTS": "1",
        "FLY_MATING_REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS": "1",
        "FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S": "8",
        "FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION": "0.80",
        "FLY_MATING_PULSE_MIN_MS": "500",
        "FLY_MATING_PULSE_MAX_MS": "500",
        "FLY_MATING_PAUSE_MIN_MS": "500",
        "FLY_MATING_PAUSE_MAX_MS": "500",
        "FLY_MATING_PULSES_PER_PUNISHMENT": "10",
    })
    environment.update(VARIANTS[variant])
    return environment


def load_schedules(path: Path) -> Dict[str, List[float]]:
    """Read unique scheduled stimulus minutes for each protocol video."""
    schedules: Dict[str, set] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("schedule_minutes") or "").strip()
            if raw:
                schedules.setdefault(row["video_key"].strip(), set()).add(float(raw))
    return {key: sorted(values) for key, values in schedules.items()}


def runner_command(
    record: dict,
    source: Path,
    model: Path,
    jsonl_path: Path,
    summary_path: Path,
    fps: int,
    fly_length_px: float,
    pair_conf: float,
    schedule: List[float],
    using_cache: bool,
) -> List[str]:
    """Build one offline-runner command for inference or cached replay."""
    command = [sys.executable, "-m", "mating_detector_v7.offline_runner"]
    if using_cache:
        command.extend(["--report", str(source)])
    else:
        command.extend([
            str(source),
            "--mating-model", str(model),
            "--out", str(jsonl_path),
        ])
    command.extend([
        "--summary", str(summary_path),
        "--fps", str(fps),
        "--fly-length-px", str(fly_length_px),
        "--pair-conf", str(pair_conf),
        "--no-verify",
    ])
    if schedule:
        command.append("--punish-at")
        command.extend(str(value) for value in schedule)
    frames = stimulus_frames(record, fps)
    if frames:
        command.append("--observed-stimulus-at-frame")
        command.extend(str(frame) for frame in frames)
    return command


def match_events(record: dict, summary: dict, tolerance_s: float) -> tuple:
    """Match predicted starts to labeled starts and return rows plus counts."""
    predicted = list(summary.get("matings", []))
    truths = list(record["ground_truth"])
    unused = set(range(len(predicted)))
    rows = []
    true_positives = 0
    for truth in truths:
        candidates = sorted(
            unused,
            key=lambda index: abs(
                float(predicted[index]["start_time_s"]) - float(truth["start_s"])
            ),
        )
        match_index: Optional[int] = candidates[0] if candidates else None
        if (match_index is not None
                and abs(float(predicted[match_index]["start_time_s"]) - truth["start_s"])
                <= tolerance_s):
            event = predicted[match_index]
            unused.remove(match_index)
            true_positives += 1
            status = "matched"
            start_error = float(event["start_time_s"]) - truth["start_s"]
        else:
            event = None
            status = "missed"
            start_error = None
        rows.append({
            "video_key": record["video_key"],
            "ground_truth_mating": truth["mating"],
            "ground_truth_start_s": truth["start_s"],
            "status": status,
            "app_id": "" if event is None else event.get("app_id", ""),
            "predicted_start_s": "" if event is None else event.get("start_time_s", ""),
            "start_error_s": "" if start_error is None else round(start_error, 3),
            "end_time_s": "" if event is None else event.get("end_time_s", ""),
            "end_method": "" if event is None else event.get("end_method", ""),
            "transition_from_app_id": (
                "" if event is None else event.get("transition_from_app_id", "")
            ),
            "delivered_vibrations": (
                0 if event is None else sum(
                    bool(item.get("delivered")) for item in event.get("punishments", [])
                )
            ),
        })
    for index in sorted(unused):
        event = predicted[index]
        rows.append({
            "video_key": record["video_key"],
            "ground_truth_mating": "",
            "ground_truth_start_s": "",
            "status": "false_positive",
            "app_id": event.get("app_id", ""),
            "predicted_start_s": event.get("start_time_s", ""),
            "start_error_s": "",
            "end_time_s": event.get("end_time_s", ""),
            "end_method": event.get("end_method", ""),
            "transition_from_app_id": event.get("transition_from_app_id", ""),
            "delivered_vibrations": sum(
                bool(item.get("delivered")) for item in event.get("punishments", [])
            ),
        })
    score = {
        "ground_truth_count": len(truths),
        "predicted_count": len(predicted),
        "true_positives": true_positives,
        "false_positives": len(unused),
        "false_negatives": len(truths) - true_positives,
        "transition_ends": sum(
            event.get("end_method") == "transition" for event in predicted
        ),
        "delivered_vibrations": sum(
            bool(item.get("delivered"))
            for event in predicted
            for item in event.get("punishments", [])
        ),
        "observed_stimuli_applied": sum(
            bool(item.get("applied")) for item in summary.get("observed_stimuli", [])
        ),
    }
    return rows, score


def write_rows(path: Path, rows: Iterable[dict]) -> None:
    """Write event-level comparison rows to CSV."""
    rows = list(rows)
    fields = [
        "variant", "video_key", "ground_truth_mating", "ground_truth_start_s",
        "status", "app_id", "predicted_start_s", "start_error_s", "end_time_s",
        "end_method", "transition_from_app_id", "delivered_vibrations",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    """Parse model, protocol, video, cache, and matching options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--fly-length-px", type=float, default=32.0)
    parser.add_argument("--pair-conf", type=float, default=DEFAULT_PAIR_CONF)
    parser.add_argument("--match-tolerance-s", type=float, default=30.0)
    parser.add_argument("--force-inference", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Run both variants for each video and write event and score reports."""
    arguments = parse_args(argv)
    if not arguments.model.is_file():
        raise FileNotFoundError(f"Model not found: {arguments.model}")
    arguments.out.mkdir(parents=True, exist_ok=True)
    cache_dir = arguments.out / "detection_cache"
    cache_dir.mkdir(exist_ok=True)
    protocol = load_protocol(arguments.protocol)
    schedules = load_schedules(arguments.protocol)
    all_rows = []
    scores = {}
    model_tag = arguments.model.stem.replace(" ", "_")

    for key, record in protocol.items():
        video = find_video(arguments.video_dir, record["video_prefix"])
        jsonl_path = cache_dir / f"{key}_{model_tag}.jsonl"
        for variant_index, variant in enumerate(VARIANTS):
            variant_dir = arguments.out / variant
            variant_dir.mkdir(exist_ok=True)
            summary_path = variant_dir / f"{key}_{model_tag}_summary.json"
            force_this_inference = arguments.force_inference and variant_index == 0
            using_cache = jsonl_path.is_file() and not force_this_inference
            source = jsonl_path if using_cache else video
            command = runner_command(
                record,
                source,
                arguments.model,
                jsonl_path,
                summary_path,
                arguments.fps,
                CALIBRATED_FLY_LENGTHS.get(key, arguments.fly_length_px),
                arguments.pair_conf,
                schedules.get(key, []),
                using_cache,
            )
            mode = "cached detections" if using_cache else arguments.model.name
            print(f"[{variant}] {key}: {mode}", flush=True)
            subprocess.run(
                command,
                check=True,
                cwd=REPO_ROOT,
                env=live_environment(arguments.pair_conf, variant),
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows, score = match_events(record, summary, arguments.match_tolerance_s)
            for row in rows:
                row["variant"] = variant
            all_rows.extend(rows)
            scores.setdefault(variant, {})[key] = score

    for variant_scores in scores.values():
        variant_scores["all_videos"] = {
            field: sum(score[field] for score in variant_scores.values())
            for field in (
                "ground_truth_count",
                "predicted_count",
                "true_positives",
                "false_positives",
                "false_negatives",
                "transition_ends",
                "delivered_vibrations",
                "observed_stimuli_applied",
            )
        }

    rows_path = arguments.out / "pair_transition_replay_events.csv"
    scores_path = arguments.out / "pair_transition_replay_scores.json"
    write_rows(rows_path, all_rows)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(f"A/B replay complete: {rows_path}")
    print(f"Scores: {scores_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
