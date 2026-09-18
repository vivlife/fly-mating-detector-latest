"""Replay Jetson recordings while preserving their physical vibration times.

Protocol rows contain human mating starts and the stimuli delivered during the
original Jetson run. The script converts those times to frames and passes them to
the offline runner as observed stimuli. It can also schedule a fresh predicted
stimulus, allowing the report to distinguish historical hardware output from what
the current logic would request.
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


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def _float_or_none(value: str) -> Optional[float]:
    """Parse an optional numeric CSV cell."""
    value = (value or "").strip()
    return None if not value else float(value)


def load_protocol(path: Path) -> Dict[str, dict]:
    """Load one-row-per-GT/stimulus CSV into one replay record per video."""
    videos: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["video_key"].strip()
            record = videos.setdefault(key, {
                "video_key": key,
                "video_prefix": row["video_prefix"].strip(),
                "ground_truth": {},
                "stimuli": [],
            })
            ground_truth_number = (row.get("ground_truth_mating") or "").strip()
            ground_truth_start = _float_or_none(row.get("ground_truth_start_s", ""))
            if ground_truth_number and ground_truth_start is not None:
                record["ground_truth"][int(ground_truth_number)] = ground_truth_start
            vibration_time = _float_or_none(row.get("jetson_vibration_s", ""))
            if vibration_time is not None:
                record["stimuli"].append({
                    "time_s": vibration_time,
                    "role": (row.get("vibration_role") or "").strip(),
                    "ground_truth_mating": (
                        int(ground_truth_number) if ground_truth_number else None
                    ),
                })
    for record in videos.values():
        record["ground_truth"] = [
            {"mating": number, "start_s": start}
            for number, start in sorted(record["ground_truth"].items())
        ]
        record["stimuli"].sort(key=lambda item: item["time_s"])
    return videos


def stimulus_frames(record: dict, fps: int) -> List[int]:
    """Convert observed stimulus seconds to unique, sorted frame numbers."""
    return sorted({int(round(item["time_s"] * fps)) for item in record["stimuli"]})


def find_video(video_dir: Path, prefix: str) -> Path:
    """Find exactly one supported video whose stem begins with a protocol prefix."""
    exact = [
        path for path in video_dir.glob(prefix + ".*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    ]
    if len(exact) == 1:
        return exact[0]
    if not exact:
        loose = [
            path for path in video_dir.glob(prefix + "*.*")
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        ]
        if len(loose) == 1:
            return loose[0]
        exact = loose
    if not exact:
        raise FileNotFoundError(f"No video beginning with {prefix!r} in {video_dir}")
    raise RuntimeError(f"Multiple videos match {prefix!r}: {', '.join(str(p) for p in exact)}")


def live_environment(pair_conf: float) -> dict:
    """Return the fixed environment used by the historical Jetson replay."""
    env = os.environ.copy()
    env.update({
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
        "FLY_MATING_MIN_VALID_DURATION_S": "120",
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
    return env


def build_runner_command(
    record: dict,
    source: Path,
    model: Path,
    summary_path: Path,
    jsonl_path: Path,
    fps: int,
    fly_length_px: float,
    pair_conf: float,
    using_cache: bool,
) -> List[str]:
    """Build an offline-runner command with observed and predicted stimuli separated."""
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
        "--punish-at", "3.0",
        "--no-verify",
    ])
    frames = stimulus_frames(record, fps)
    if frames:
        command.append("--observed-stimulus-at-frame")
        command.extend(str(frame) for frame in frames)
    return command


def _format_seconds(value: Optional[float]) -> str:
    """Format optional seconds for a compact CSV report."""
    if value is None:
        return ""
    value = max(0.0, float(value))
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds = value % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def comparison_rows(record: dict, summary: dict, tolerance_s: float) -> List[dict]:
    """Compare labeled starts, physical stimuli, and replayed output decisions."""
    predicted = list(summary.get("matings", []))
    unused = set(range(len(predicted)))
    rows = []
    stimuli_by_gt: Dict[int, List[dict]] = {}
    unmatched_stimuli = []
    for stimulus in record["stimuli"]:
        number = stimulus.get("ground_truth_mating")
        if number is None:
            unmatched_stimuli.append(stimulus)
        else:
            stimuli_by_gt.setdefault(number, []).append(stimulus)

    for truth in record["ground_truth"]:
        candidates = sorted(
            unused,
            key=lambda index: abs(float(predicted[index]["start_time_s"]) - truth["start_s"]),
        )
        match_index = candidates[0] if candidates else None
        if (match_index is not None
                and abs(float(predicted[match_index]["start_time_s"]) - truth["start_s"])
                <= tolerance_s):
            match = predicted[match_index]
            unused.remove(match_index)
            start_error = float(match["start_time_s"]) - truth["start_s"]
            predicted_buzzes = [
                punishment.get("delivery_session_time_s")
                for punishment in match.get("punishments", [])
                if punishment.get("delivered")
            ]
            status = "matched"
        else:
            match = None
            start_error = None
            predicted_buzzes = []
            status = "missed"
        actual = stimuli_by_gt.get(truth["mating"], [])
        rows.append({
            "video_key": record["video_key"],
            "ground_truth_mating": truth["mating"],
            "ground_truth_start_s": truth["start_s"],
            "ground_truth_start_hms": _format_seconds(truth["start_s"]),
            "offline_status": status,
            "offline_app_id": "" if match is None else match.get("app_id", ""),
            "offline_start_s": "" if match is None else match.get("start_time_s", ""),
            "offline_start_error_s": "" if start_error is None else round(start_error, 3),
            "offline_vibration_s": ";".join(str(value) for value in predicted_buzzes),
            "jetson_vibration_s": ";".join(str(item["time_s"]) for item in actual),
            "jetson_vibration_roles": ";".join(item["role"] for item in actual),
            "lineage_id": "" if match is None else match.get("lineage_id", ""),
            "tracker_event_history": (
                "" if match is None else ";".join(match.get("tracker_event_history", []))
            ),
        })

    for index in sorted(unused):
        match = predicted[index]
        rows.append({
            "video_key": record["video_key"],
            "ground_truth_mating": "",
            "ground_truth_start_s": "",
            "ground_truth_start_hms": "",
            "offline_status": "false_positive",
            "offline_app_id": match.get("app_id", ""),
            "offline_start_s": match.get("start_time_s", ""),
            "offline_start_error_s": "",
            "offline_vibration_s": ";".join(
                str(punishment.get("delivery_session_time_s"))
                for punishment in match.get("punishments", [])
                if punishment.get("delivered")
            ),
            "jetson_vibration_s": "",
            "jetson_vibration_roles": "",
            "lineage_id": match.get("lineage_id", ""),
            "tracker_event_history": ";".join(match.get("tracker_event_history", [])),
        })
    for stimulus in unmatched_stimuli:
        rows.append({
            "video_key": record["video_key"],
            "ground_truth_mating": "",
            "ground_truth_start_s": "",
            "ground_truth_start_hms": "",
            "offline_status": "jetson_unmatched_vibration",
            "offline_app_id": "",
            "offline_start_s": "",
            "offline_start_error_s": "",
            "offline_vibration_s": "",
            "jetson_vibration_s": stimulus["time_s"],
            "jetson_vibration_roles": stimulus["role"],
            "lineage_id": "",
            "tracker_event_history": "",
        })
    return rows


def write_comparison(path: Path, rows: Iterable[dict]) -> None:
    """Write the replay comparison table with a stable column order."""
    rows = list(rows)
    fields = [
        "video_key", "ground_truth_mating", "ground_truth_start_s",
        "ground_truth_start_hms", "offline_status", "offline_app_id",
        "offline_start_s", "offline_start_error_s", "offline_vibration_s",
        "jetson_vibration_s", "jetson_vibration_roles", "lineage_id",
        "tracker_event_history",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    """Parse protocol, model, video, output, and cache options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--fly-length-px", type=float, default=32.0)
    parser.add_argument("--pair-conf", type=float, default=0.35)
    parser.add_argument("--match-tolerance-s", type=float, default=30.0)
    parser.add_argument("--force-inference", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Run or reuse detections for every protocol video and write comparisons."""
    arguments = parse_args(argv)
    if not arguments.model.is_file():
        raise FileNotFoundError(f"Model not found: {arguments.model}")
    arguments.out.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(arguments.protocol)
    all_rows = []
    for key, record in protocol.items():
        video = find_video(arguments.video_dir, record["video_prefix"])
        model_tag = arguments.model.stem.replace(" ", "_")
        jsonl_path = arguments.out / f"{key}_{model_tag}.jsonl"
        summary_path = arguments.out / f"{key}_{model_tag}_summary.json"
        using_cache = jsonl_path.is_file() and not arguments.force_inference
        source = jsonl_path if using_cache else video
        command = build_runner_command(
            record,
            source,
            arguments.model,
            summary_path,
            jsonl_path,
            arguments.fps,
            arguments.fly_length_px,
            arguments.pair_conf,
            using_cache,
        )
        mode = "cached detections" if using_cache else arguments.model.name
        print(f"[{key}] {video.name} using {mode}", flush=True)
        subprocess.run(command, check=True, env=live_environment(arguments.pair_conf))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        all_rows.extend(comparison_rows(record, summary, arguments.match_tolerance_s))
    comparison_path = arguments.out / "mating91_93_replay_comparison.csv"
    write_comparison(comparison_path, all_rows)
    print(f"Replay complete: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
