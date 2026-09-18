"""Diagnose model and lifecycle failures on three labeled satiety recordings.

The validator runs the same 10 FPS pair-only settings used by the corresponding
live profile, then matches predicted events and vibrations to the protocol CSV.
Confidence traces determine whether each failure came from missing model evidence
or from lifecycle/output logic despite sustained evidence. Results are written as
CSV, JSON, and a plain-text report.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.compare_pair_transition_replays import live_environment  # noqa: E402


PAIR_CONF = 0.35
FPS = 10
PERSIST_WINDOW_SECONDS = 8.0
PERSIST_FRACTION = 0.80
MATCH_TOLERANCE_SECONDS = 90.0
STIMULUS_TOLERANCE_SECONDS = 60.0
MODEL_FAILURE = "RETRAIN_MODEL"
LOGIC_FAILURE = "TWEAK_CODE"
AMBIGUOUS_FAILURE = "REVIEW_AMBIGUOUS"


def optional_float(value: Optional[str]) -> Optional[float]:
    """Parse an optional numeric protocol cell."""
    value = (value or "").strip()
    return None if not value else float(value)


def parse_bool(value: str) -> bool:
    """Parse the accepted true spellings used in protocol CSV files."""
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_protocol(path: Path) -> Dict[str, dict]:
    """Group long-format truth, marker, and stimulus rows by video."""
    records: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["video_key"].strip()
            metadata = {
                "video_key": key,
                "video_filename": row["video_filename"].strip(),
                "condition_minutes": float(row["condition_minutes"]),
                "fly_length_px": float(row["fly_length_px"]),
                "declared_true_count": int(row["declared_true_count"]),
                "ground_truth_complete": parse_bool(row["ground_truth_complete"]),
            }
            record = records.setdefault(
                key,
                {
                    **metadata,
                    "truths": [],
                    "false_markers": [],
                    "observed_stimuli_s": [],
                },
            )
            for field, expected in metadata.items():
                if record[field] != expected:
                    raise ValueError(f"Inconsistent {field} for {key}")
            record_type = row["record_type"].strip()
            if record_type == "true_mating":
                record["truths"].append({
                    "mating_number": int(row["mating_number"]),
                    "start_s": float(row["start_s"]),
                    "end_s": optional_float(row["end_s"]),
                    "expected_stimulus": row["expected_stimulus"].strip(),
                    "expected_stimulus_s": float(row["expected_stimulus_s"]),
                    "annotation": row["annotation"].strip(),
                    "source_workbook": row["source_workbook"].strip(),
                    "source_row": int(row["source_row"]),
                })
            elif record_type == "false_positive_marker":
                record["false_markers"].append({
                    "start_s": float(row["start_s"]),
                    "expected_stimulus": row["expected_stimulus"].strip(),
                    "linked_observed_stimulus_s": float(
                        row["linked_observed_stimulus_s"]
                    ),
                    "annotation": row["annotation"].strip(),
                    "source_workbook": row["source_workbook"].strip(),
                    "source_row": int(row["source_row"]),
                })
            elif record_type == "observed_stimulus":
                record["observed_stimuli_s"].append(float(row["observed_stimulus_s"]))
            else:
                raise ValueError(f"Unknown record_type {record_type!r} for {key}")
    for record in records.values():
        record["truths"].sort(key=lambda item: item["start_s"])
        record["false_markers"].sort(key=lambda item: item["start_s"])
        record["observed_stimuli_s"].sort()
    return records


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest without loading the model into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_tag(value: str) -> str:
    """Replace filename-unsafe characters with underscores."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def cache_signature(video: Path, model: Path) -> dict:
    """Describe inputs and settings that make a detection cache reusable."""
    video_stat = video.stat()
    return {
        "video_name": video.name,
        "video_size": video_stat.st_size,
        "video_mtime_ns": video_stat.st_mtime_ns,
        "model_name": model.name,
        "model_sha256": sha256_file(model),
        "fps": FPS,
        "pair_conf": PAIR_CONF,
        "trace_floor": 0.05,
    }


def manifest_matches(path: Path, signature: dict) -> bool:
    """Return whether a cache manifest exactly matches the current inputs."""
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == signature
    except (OSError, json.JSONDecodeError):
        return False


def validation_environment() -> dict:
    """Return the fixed pair-transition profile used by this validation set."""
    environment = live_environment(PAIR_CONF, "transition_handoff")
    environment["FLY_MATING_YOLO_DEVICE"] = "0"
    environment["FLY_MATING_YOLO_HALF"] = "0"
    return environment


def runner_command(
    record: dict,
    source: Path,
    model: Path,
    jsonl_path: Path,
    trace_path: Path,
    summary_path: Path,
    using_cache: bool,
) -> List[str]:
    """Build an offline-runner command for inference or cached lifecycle replay."""
    command = [sys.executable, "-m", "mating_detector_v7.offline_runner"]
    if using_cache:
        command.extend(["--report", str(source)])
    else:
        command.extend([
            str(source),
            "--mating-model", str(model),
            "--out", str(jsonl_path),
            "--conf-trace", str(trace_path),
            "--conf-trace-floor", "0.05",
        ])
    command.extend([
        "--summary", str(summary_path),
        "--fps", str(FPS),
        "--fly-length-px", str(record["fly_length_px"]),
        "--pair-conf", str(PAIR_CONF),
        "--no-verify",
        "--punish-at", str(record["condition_minutes"]),
    ])
    if record["observed_stimuli_s"]:
        command.append("--observed-stimulus-at-frame")
        command.extend(
            str(round(value * FPS)) for value in record["observed_stimuli_s"]
        )
    return command


def run_video(
    record: dict,
    video_dir: Path,
    model: Path,
    out_dir: Path,
    force_inference: bool,
) -> Tuple[dict, Path, Path, str]:
    """Run or reuse one video and return its summary, trace, video, and model hash."""
    video = video_dir / record["video_filename"]
    if not video.is_file():
        raise FileNotFoundError(
            f"Required video missing: {video}\n"
            "The filename is intentionally exact so the zero-frame 26_8min attempt "
            "cannot be selected accidentally."
        )
    model_tag = safe_tag(model.stem)
    cache_dir = out_dir / "detection_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cache_dir / f"{record['video_key']}_{model_tag}.jsonl"
    trace_path = cache_dir / f"{record['video_key']}_{model_tag}_conf_trace.csv"
    manifest_path = cache_dir / f"{record['video_key']}_{model_tag}_manifest.json"
    signature = cache_signature(video, model)
    cache_valid = (
        not force_inference
        and jsonl_path.is_file()
        and trace_path.is_file()
        and manifest_matches(manifest_path, signature)
    )
    summary_path = out_dir / f"{record['video_key']}_{model_tag}_summary.json"
    stdout_path = out_dir / f"{record['video_key']}_{model_tag}.stdout.log"
    stderr_path = out_dir / f"{record['video_key']}_{model_tag}.stderr.log"
    source = jsonl_path if cache_valid else video
    mode = "cached detections" if cache_valid else model.name
    print(
        f"[{'replay' if cache_valid else 'infer '}] {record['video_key']}: {mode}",
        flush=True,
    )
    command = runner_command(
        record,
        source,
        model,
        jsonl_path,
        trace_path,
        summary_path,
        cache_valid,
    )
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        subprocess.run(
            command,
            check=True,
            cwd=REPO_ROOT,
            env=validation_environment(),
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
    if not cache_valid:
        manifest_path.write_text(
            json.dumps(signature, indent=2) + "\n", encoding="utf-8"
        )
    return (
        json.loads(summary_path.read_text(encoding="utf-8")),
        trace_path,
        video,
        signature["model_sha256"],
    )


def load_trace(path: Path) -> List[dict]:
    """Read the per-frame confidence trace into numeric records."""
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "frame": int(row["frame"]),
                "t": float(row["t"]),
                "present": int(row["present_at_confirm"]),
                "best_conf": optional_float(row["best_conf"]),
            })
    return rows


def trace_slice(trace: List[dict], start_s: float, end_s: float) -> List[dict]:
    """Return trace rows inside an inclusive time interval."""
    return [row for row in trace if start_s <= row["t"] <= end_s]


def evidence_metrics(
    trace: List[dict],
    start_s: float,
    end_s: float,
    due_s: Optional[float],
) -> dict:
    """Summarize model presence and confidence across a labeled interval."""
    rows = trace_slice(trace, start_s, end_s)
    window_frames = max(1, round(PERSIST_WINDOW_SECONDS * FPS))
    rolling: deque = deque()
    rolling_sum = 0
    max_window_fraction = 0.0
    for row in rows:
        rolling.append(row["present"])
        rolling_sum += row["present"]
        if len(rolling) > window_frames:
            rolling_sum -= rolling.popleft()
        if len(rolling) == window_frames:
            max_window_fraction = max(
                max_window_fraction, rolling_sum / window_frames
            )
    due_rows = (
        trace_slice(trace, due_s - PERSIST_WINDOW_SECONDS, due_s)
        if due_s is not None
        else []
    )
    confidences = [row["best_conf"] for row in rows if row["best_conf"] is not None]
    return {
        "interval_pair_fraction": (
            sum(row["present"] for row in rows) / len(rows) if rows else 0.0
        ),
        "max_8s_pair_fraction": max_window_fraction,
        "due_8s_pair_fraction": (
            sum(row["present"] for row in due_rows) / len(due_rows)
            if due_rows
            else 0.0
        ),
        "max_pair_conf": max(confidences) if confidences else None,
    }


def overlap_seconds(event: dict, truth: dict, video_end_s: float) -> float:
    """Return temporal overlap between one predicted event and one truth interval."""
    truth_end = truth["end_s"] if truth["end_s"] is not None else video_end_s
    event_end = event.get("end_time_s")
    if event_end is None:
        event_end = video_end_s
    return max(
        0.0,
        min(float(event_end), float(truth_end))
        - max(float(event["start_time_s"]), float(truth["start_s"])),
    )


def candidate_events(
    events: List[dict],
    truth: dict,
    video_end_s: float,
) -> List[dict]:
    """Return predicted events that overlap or start near a labeled mating."""
    truth_end = truth["end_s"] if truth["end_s"] is not None else video_end_s
    candidates = []
    for event in events:
        overlap = overlap_seconds(event, truth, video_end_s)
        onset_error = abs(float(event["start_time_s"]) - truth["start_s"])
        if overlap > 0.0 or onset_error <= MATCH_TOLERANCE_SECONDS:
            if (
                onset_error <= MATCH_TOLERANCE_SECONDS
                or overlap >= 0.25 * max(1.0, truth_end - truth["start_s"])
            ):
                candidates.append(event)
    return sorted(
        candidates,
        key=lambda event: (
            -overlap_seconds(event, truth, video_end_s),
            abs(float(event["start_time_s"]) - truth["start_s"]),
        ),
    )


def event_deliveries(event: dict) -> List[float]:
    """Return session times for delivered vibrations on one predicted event."""
    return [
        float(punishment["delivery_session_time_s"])
        for punishment in event.get("punishments", [])
        if punishment.get("delivered")
        and punishment.get("delivery_session_time_s") is not None
    ]


def classify_missing_event(metrics: dict) -> Tuple[str, str]:
    """Explain a missed mating from its pair-model evidence metrics."""
    if metrics["max_8s_pair_fraction"] >= PERSIST_FRACTION:
        return (
            AMBIGUOUS_FAILURE,
            "A pair box existed during the interval, but time-only ground truth cannot prove that it covered this mating.",
        )
    return (
        MODEL_FAILURE,
        "The engine never supplied the 8-second persistent evidence required to confirm this mating.",
    )


def classify_split(
    trace: List[dict],
    candidates: List[dict],
) -> Tuple[str, str]:
    """Explain why multiple predicted events overlapped one labeled mating."""
    ordered = sorted(candidates, key=lambda event: float(event["start_time_s"]))
    low_evidence_gaps = []
    for first, second in zip(ordered, ordered[1:]):
        gap_start = float(first.get("end_time_s") or first["start_time_s"])
        gap_end = float(second["start_time_s"])
        if gap_end <= gap_start:
            continue
        gap_rows = trace_slice(trace, gap_start, gap_end)
        fraction = (
            sum(row["present"] for row in gap_rows) / len(gap_rows)
            if gap_rows
            else 0.0
        )
        low_evidence_gaps.append((gap_end - gap_start, fraction))
    if low_evidence_gaps and any(
        duration > 18.0 and fraction < 0.30
        for duration, fraction in low_evidence_gaps
    ):
        return (
            MODEL_FAILURE,
            "One true mating was split after a detector dropout longer than the 18-second rejoin window, resetting its vibration clock.",
        )
    return (
        MODEL_FAILURE,
        "One true mating became separate app events after the engine box changed track or location outside safe rejoin association. Retrain before widening rejoin distances.",
    )


def classify_missed_stimulus(candidates: List[dict]) -> Tuple[str, str]:
    """Explain why an expected vibration was not delivered."""
    reasons = [
        str(punishment.get("skipped_reason") or "")
        for event in candidates
        for punishment in event.get("punishments", [])
        if not punishment.get("delivered")
    ]
    evidence_failures = [
        reason
        for reason in reasons
        if (
            "live pair evidence" in reason.lower()
            or "mating ended before punishment time" in reason.lower()
            or "no active tracker event" in reason.lower()
        )
    ]
    if evidence_failures:
        return (
            MODEL_FAILURE,
            "The scheduled output was withheld because the engine no longer supplied a live box for the same active mating: "
            + "; ".join(sorted(set(evidence_failures))),
        )
    if reasons:
        return (
            LOGIC_FAILURE,
            "The mating remained scheduled, but output was skipped for a non-model reason: "
            + "; ".join(sorted(set(reasons))),
        )
    return (
        LOGIC_FAILURE,
        "The mating remained active through its scheduled time, but no delivery or explicit skip was recorded.",
    )


def classify_merged(
    trace: List[dict],
    truths: List[dict],
) -> Tuple[str, str]:
    """Explain one predicted event spanning multiple labeled matings."""
    ordered = sorted(truths, key=lambda truth: truth["start_s"])
    gap_fractions = []
    for first, second in zip(ordered, ordered[1:]):
        if first["end_s"] is None or second["start_s"] <= first["end_s"]:
            continue
        gap_rows = trace_slice(trace, first["end_s"], second["start_s"])
        if not gap_rows:
            continue
        gap_fractions.append(
            sum(row["present"] for row in gap_rows) / len(gap_rows)
        )
    if gap_fractions and max(gap_fractions) >= 0.70:
        return (
            MODEL_FAILURE,
            "One app event bridged multiple true matings because the engine kept supplying pair boxes during the human-scored separation.",
        )
    if gap_fractions and max(gap_fractions) < 0.30:
        return (
            LOGIC_FAILURE,
            "One app event bridged multiple true matings even though engine pair evidence disappeared between them.",
        )
    return (
        AMBIGUOUS_FAILURE,
        "One app event spans multiple true matings, but the between-mating engine evidence is mixed or unavailable.",
    )


def join_ids(events: Iterable[dict]) -> str:
    """Format application event IDs for CSV output."""
    return ";".join(str(event.get("app_id", "")) for event in events)


def score_video(
    record: dict,
    summary: dict,
    trace: List[dict],
    video_end_s: float,
) -> Tuple[List[dict], dict]:
    """Score event and vibration outcomes for one labeled video."""
    events = list(summary.get("matings", []))
    result_rows: List[dict] = []
    matched_event_ids = set()
    primary_assignments: Dict[object, List[Tuple[dict, int]]] = {}
    accounted_deliveries = set()
    split_event_ids = set()
    issue_categories = set()
    counts = {
        "true_matings_labeled": len(record["truths"]),
        "true_matings_matched": 0,
        "missed_true_matings": 0,
        "false_positive_events": 0,
        "expected_vibrations": 0,
        "correct_vibrations": 0,
        "missed_vibrations": 0,
        "false_vibrations": 0,
        "split_true_matings": 0,
        "merged_event_groups": 0,
    }

    for truth in record["truths"]:
        candidates = candidate_events(events, truth, video_end_s)
        primary = candidates[0] if candidates else None
        program_due = (
            float(primary["start_time_s"]) + record["condition_minutes"] * 60.0
            if primary is not None
            else truth["expected_stimulus_s"]
        )
        metrics = evidence_metrics(
            trace,
            truth["start_s"],
            truth["end_s"] if truth["end_s"] is not None else video_end_s,
            program_due,
        )
        diagnosis = ""
        details = ""
        event_status = "matched" if primary is not None else "missed"
        if primary is None:
            counts["missed_true_matings"] += 1
            diagnosis, details = classify_missing_event(metrics)
            issue_categories.add(diagnosis)
        else:
            counts["true_matings_matched"] += 1
            for event in candidates:
                matched_event_ids.add(event.get("app_id"))
            if len(candidates) > 1:
                counts["split_true_matings"] += 1
                split_event_ids.update(
                    event.get("app_id") for event in candidates
                )
                event_status = "split"
                diagnosis, details = classify_split(trace, candidates)
                issue_categories.add(diagnosis)

        delivery_records = sorted(
            (event.get("app_id"), delivery)
            for event in candidates
            for delivery in event_deliveries(event)
            if (event.get("app_id"), round(delivery, 6))
            not in accounted_deliveries
        )
        deliveries = [delivery for _app_id, delivery in delivery_records]
        expected = truth["expected_stimulus"]
        due = truth["expected_stimulus_s"]
        stimulus_status = "not_scored"
        if expected == "deliver":
            counts["expected_vibrations"] += 1
            nearest = (
                min(delivery_records, key=lambda item: abs(item[1] - due))
                if delivery_records
                else None
            )
            if nearest is not None and abs(nearest[1] - due) <= STIMULUS_TOLERANCE_SECONDS:
                counts["correct_vibrations"] += 1
                stimulus_status = "correct"
                accounted_deliveries.add((nearest[0], round(nearest[1], 6)))
            else:
                counts["missed_vibrations"] += 1
                stimulus_status = "missed"
                if not diagnosis:
                    diagnosis, details = classify_missed_stimulus(candidates)
                    issue_categories.add(diagnosis)
        elif expected == "no_delivery_end_early":
            if deliveries:
                counts["false_vibrations"] += len(deliveries)
                accounted_deliveries.update(
                    (app_id, round(delivery, 6))
                    for app_id, delivery in delivery_records
                )
                stimulus_status = "false_delivery"
                diagnosis = LOGIC_FAILURE
                details = "A vibration was delivered after the human-scored mating ended early."
                issue_categories.add(diagnosis)
            else:
                stimulus_status = "correct_no_delivery"

        result_rows.append({
            "video_key": record["video_key"],
            "record_type": "true_mating",
            "ground_truth_mating": truth["mating_number"],
            "ground_truth_start_s": truth["start_s"],
            "ground_truth_end_s": (
                "" if truth["end_s"] is None else truth["end_s"]
            ),
            "expected_stimulus": expected,
            "expected_stimulus_s": due,
            "program_stimulus_s": round(program_due, 3),
            "matched_app_ids": join_ids(candidates),
            "predicted_start_s": (
                "" if primary is None else primary.get("start_time_s", "")
            ),
            "predicted_end_s": (
                "" if primary is None else primary.get("end_time_s", "")
            ),
            "predicted_stimulus_s": ";".join(str(value) for value in deliveries),
            "event_status": event_status,
            "stimulus_status": stimulus_status,
            "max_8s_pair_fraction": round(metrics["max_8s_pair_fraction"], 3),
            "due_8s_pair_fraction": round(metrics["due_8s_pair_fraction"], 3),
            "max_pair_conf": (
                "" if metrics["max_pair_conf"] is None
                else round(metrics["max_pair_conf"], 4)
            ),
            "diagnosis": diagnosis,
            "details": details,
            "annotation": truth["annotation"],
        })
        if primary is not None and primary.get("app_id") is not None:
            primary_assignments.setdefault(primary["app_id"], []).append(
                (truth, len(result_rows) - 1)
            )

    for assignments in primary_assignments.values():
        if len(assignments) <= 1:
            continue
        counts["merged_event_groups"] += 1
        diagnosis, details = classify_merged(
            trace, [truth for truth, _row_index in assignments]
        )
        issue_categories.add(diagnosis)
        for _truth, row_index in assignments:
            row = result_rows[row_index]
            row["event_status"] = "merged"
            if row["diagnosis"] and diagnosis not in row["diagnosis"].split(";"):
                row["diagnosis"] = f"{row['diagnosis']};{diagnosis}"
            elif not row["diagnosis"]:
                row["diagnosis"] = diagnosis
            row["details"] = " ".join(
                value for value in (row["details"], details) if value
            )

    predicted_deliveries = list(summary.get("punishments_delivered", []))
    for marker in record["false_markers"]:
        nearby_events = [
            event
            for event in events
            if abs(float(event["start_time_s"]) - marker["start_s"])
            <= MATCH_TOLERANCE_SECONDS
            or (
                float(event["start_time_s"]) <= marker["start_s"]
                <= float(event.get("end_time_s") or video_end_s)
            )
        ]
        linked = marker["linked_observed_stimulus_s"]
        nearby_deliveries = [
            (item.get("app_id"), float(item["session_time_s"]))
            for item in predicted_deliveries
            if item.get("session_time_s") is not None
            and abs(float(item["session_time_s"]) - linked)
            <= STIMULUS_TOLERANCE_SECONDS
        ]
        reproduced = bool(nearby_events or nearby_deliveries)
        diagnosis = MODEL_FAILURE if reproduced else ""
        if reproduced:
            issue_categories.add(diagnosis)
            counts["false_positive_events"] += len(nearby_events)
            counts["false_vibrations"] += len(nearby_deliveries)
            if nearby_events and nearby_deliveries:
                details = "The engine reproduced both the false event and its false output."
            elif nearby_events:
                details = (
                    "The engine reproduced the false mating event, but the output gate prevented "
                    "a delivery at the marked false-vibration time."
                )
            else:
                details = "The engine reproduced the marked false output."
            details += " Add this interval as a verified hard negative and retrain."
        else:
            details = (
                "The known Jetson false fire was not reproduced by this 5070 engine. Compare "
                "the exact engine/precision and Jetson inference before changing logic."
            )
        for event in nearby_events:
            matched_event_ids.add(event.get("app_id"))
        for app_id, delivery in nearby_deliveries:
            accounted_deliveries.add((app_id, round(delivery, 6)))
        result_rows.append({
            "video_key": record["video_key"],
            "record_type": "false_positive_marker",
            "ground_truth_mating": "",
            "ground_truth_start_s": marker["start_s"],
            "ground_truth_end_s": "",
            "expected_stimulus": marker["expected_stimulus"],
            "expected_stimulus_s": linked,
            "program_stimulus_s": "",
            "matched_app_ids": join_ids(nearby_events),
            "predicted_start_s": (
                "" if not nearby_events else nearby_events[0].get("start_time_s", "")
            ),
            "predicted_end_s": (
                "" if not nearby_events else nearby_events[0].get("end_time_s", "")
            ),
            "predicted_stimulus_s": ";".join(
                str(value) for _app_id, value in nearby_deliveries
            ),
            "event_status": "false_positive_reproduced" if reproduced else "not_reproduced",
            "stimulus_status": (
                "false_delivery" if nearby_deliveries else "no_false_delivery"
            ),
            "max_8s_pair_fraction": "",
            "due_8s_pair_fraction": "",
            "max_pair_conf": "",
            "diagnosis": diagnosis,
            "details": details,
            "annotation": marker["annotation"],
        })

    unmatched_events = [
        event for event in events if event.get("app_id") not in matched_event_ids
    ]
    if record["ground_truth_complete"]:
        for event in unmatched_events:
            counts["false_positive_events"] += 1
            issue_categories.add(MODEL_FAILURE)
            deliveries = event_deliveries(event)
            result_rows.append({
                "video_key": record["video_key"],
                "record_type": "unmatched_prediction",
                "ground_truth_mating": "",
                "ground_truth_start_s": "",
                "ground_truth_end_s": "",
                "expected_stimulus": "must_not_deliver",
                "expected_stimulus_s": "",
                "program_stimulus_s": "",
                "matched_app_ids": event.get("app_id", ""),
                "predicted_start_s": event.get("start_time_s", ""),
                "predicted_end_s": event.get("end_time_s", ""),
                "predicted_stimulus_s": ";".join(str(value) for value in deliveries),
                "event_status": "false_positive",
                "stimulus_status": "false_delivery" if deliveries else "no_delivery",
                "max_8s_pair_fraction": event.get("max_persistence", ""),
                "due_8s_pair_fraction": "",
                "max_pair_conf": "",
                "diagnosis": MODEL_FAILURE,
                "details": (
                    "A valid exported engine event matches no labeled mating. Treat its frames "
                    "as hard-negative candidates before changing continuity logic."
                ),
                "annotation": "",
            })

    if record["ground_truth_complete"]:
        all_deliveries = [
            (event.get("app_id"), delivery)
            for event in events
            for delivery in event_deliveries(event)
        ]
        for app_id, delivery in all_deliveries:
            key = (app_id, round(delivery, 6))
            if key in accounted_deliveries:
                continue
            counts["false_vibrations"] += 1
            diagnosis = (
                MODEL_FAILURE if app_id in split_event_ids else LOGIC_FAILURE
            )
            issue_categories.add(diagnosis)
            result_rows.append({
                "video_key": record["video_key"],
                "record_type": "unmatched_delivery",
                "ground_truth_mating": "",
                "ground_truth_start_s": "",
                "ground_truth_end_s": "",
                "expected_stimulus": "must_not_deliver",
                "expected_stimulus_s": "",
                "program_stimulus_s": "",
                "matched_app_ids": app_id,
                "predicted_start_s": "",
                "predicted_end_s": "",
                "predicted_stimulus_s": delivery,
                "event_status": "extra_delivery",
                "stimulus_status": "false_delivery",
                "max_8s_pair_fraction": "",
                "due_8s_pair_fraction": "",
                "max_pair_conf": "",
                "diagnosis": diagnosis,
                "details": (
                    "A delivered vibration matched no remaining labeled mating. "
                    "It came from a split event."
                    if app_id in split_event_ids
                    else "A delivered vibration matched no labeled mating."
                ),
                "annotation": "",
            })

    video_summary = {
        **counts,
        "video_filename": record["video_filename"],
        "condition_minutes": record["condition_minutes"],
        "predicted_valid_events": len(events),
        "ground_truth_complete": record["ground_truth_complete"],
        "declared_true_count": record["declared_true_count"],
        "scorable_true_count": len(record["truths"]),
        "unscored_declared_true_count": max(
            0, record["declared_true_count"] - len(record["truths"])
        ),
        "issue_categories": sorted(issue_categories),
        "findings": [
            {
                "record_type": row["record_type"],
                "ground_truth_mating": row["ground_truth_mating"],
                "event_status": row["event_status"],
                "stimulus_status": row["stimulus_status"],
                "diagnosis": row["diagnosis"],
                "details": row["details"],
            }
            for row in result_rows
            if row["diagnosis"]
        ],
    }
    return result_rows, video_summary


RESULT_FIELDS = [
    "video_key",
    "record_type",
    "ground_truth_mating",
    "ground_truth_start_s",
    "ground_truth_end_s",
    "expected_stimulus",
    "expected_stimulus_s",
    "program_stimulus_s",
    "matched_app_ids",
    "predicted_start_s",
    "predicted_end_s",
    "predicted_stimulus_s",
    "event_status",
    "stimulus_status",
    "max_8s_pair_fraction",
    "due_8s_pair_fraction",
    "max_pair_conf",
    "diagnosis",
    "details",
    "annotation",
]


def write_csv(path: Path, rows: Iterable[dict], fields: List[str]) -> None:
    """Write dictionaries using an explicit, stable field order."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def recommendation(issue_categories: set) -> str:
    """Choose retraining, code tuning, review, or no change from diagnoses."""
    has_model = MODEL_FAILURE in issue_categories
    has_logic = LOGIC_FAILURE in issue_categories
    if has_model and has_logic:
        return "RETRAIN_MODEL_FIRST_THEN_RETEST_CODE"
    if has_model:
        return "RETRAIN_MODEL_BEFORE_MORE_LOGIC_TUNING"
    if has_logic:
        return "TWEAK_CODE"
    if AMBIGUOUS_FAILURE in issue_categories:
        return "REVIEW_AMBIGUOUS_CASES"
    return "KEEP_CURRENT_CODE_AND_MODEL_ON_THESE_CASES"


def write_report(
    path: Path,
    model: Path,
    model_sha256: str,
    summaries: Dict[str, dict],
    final_recommendation: str,
) -> None:
    """Write the human-readable validation report."""
    lines = [
        "SATIETY 5070 SELF-VALIDATION",
        "============================",
        f"Model: {model}",
        f"Model SHA256: {model_sha256}",
        "Profile: pair_transition_experiment, fixed 10 FPS, pair confidence 0.35",
        "",
    ]
    for key, summary in summaries.items():
        lines.extend([
            key,
            "-" * len(key),
            f"Video: {summary['video_filename']}",
            f"Condition: {summary['condition_minutes']:g} minutes",
            (
                f"True matings matched: {summary['true_matings_matched']}/"
                f"{summary['true_matings_labeled']}"
            ),
            (
                f"Expected vibrations correct: {summary['correct_vibrations']}/"
                f"{summary['expected_vibrations']}"
            ),
            f"False-positive events: {summary['false_positive_events']}",
            f"False vibrations: {summary['false_vibrations']}",
            f"Split true matings: {summary['split_true_matings']}",
            f"Merged event groups: {summary['merged_event_groups']}",
            f"Issue categories: {', '.join(summary['issue_categories']) or 'none'}",
        ])
        if not summary["ground_truth_complete"]:
            lines.append(
                "Ground truth warning: workbook declares "
                f"{summary['declared_true_count']} true matings but only "
                f"{summary['scorable_true_count']} complete interval(s); "
                f"{summary['unscored_declared_true_count']} remain unscored."
            )
        lines.append("")
        if summary["findings"]:
            lines.append("Diagnosed findings:")
            for finding in summary["findings"]:
                mating = finding["ground_truth_mating"]
                label = (
                    f"mating {mating}" if mating != ""
                    else finding["record_type"]
                )
                lines.append(
                    f"- {label}: {finding['diagnosis']} — {finding['details']}"
                )
            lines.append("")
    lines.extend([
        "FINAL RECOMMENDATION",
        "--------------------",
        final_recommendation,
        "",
        "Decision rule:",
        "- RETRAIN_MODEL: missing/false pair boxes or detector dropout caused the failure.",
        "- TWEAK_CODE: sustained engine evidence existed, but lifecycle/output logic failed.",
        "- If both occur, retrain first and rerun these exact cached tests before tuning logic.",
        "",
        "See satiety_5070_validation_results.csv for each event and vibration decision.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None):
    """Parse protocol, videos, model, output, and cache options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--force-inference", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Validate every protocol video and write CSV, JSON, and text results."""
    arguments = parse_args(argv)
    if not arguments.model.is_file():
        raise FileNotFoundError(f"Exact engine/model not found: {arguments.model}")
    records = load_protocol(arguments.protocol)
    arguments.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    video_summaries = {}
    model_hashes = set()
    for key, record in records.items():
        summary, trace_path, _video, model_hash = run_video(
            record,
            arguments.video_dir,
            arguments.model,
            arguments.out,
            arguments.force_inference,
        )
        trace = load_trace(trace_path)
        video_end_s = trace[-1]["t"] if trace else 0.0
        rows, video_summary = score_video(record, summary, trace, video_end_s)
        all_rows.extend(rows)
        video_summaries[key] = video_summary
        model_hashes.add(model_hash)
        print(
            f"[score] {key}: {video_summary['true_matings_matched']}/"
            f"{video_summary['true_matings_labeled']} labeled matings, "
            f"{video_summary['correct_vibrations']}/"
            f"{video_summary['expected_vibrations']} expected vibrations",
            flush=True,
        )

    if len(model_hashes) != 1:
        raise RuntimeError("Model hash changed during validation")
    issue_categories = {
        category
        for summary in video_summaries.values()
        for category in summary["issue_categories"]
    }
    final_recommendation = recommendation(issue_categories)
    results_path = arguments.out / "satiety_5070_validation_results.csv"
    summary_path = arguments.out / "satiety_5070_validation_summary.json"
    report_path = arguments.out / "satiety_5070_validation_report.txt"
    write_csv(results_path, all_rows, RESULT_FIELDS)
    summary_path.write_text(
        json.dumps(
            {
                "model": str(arguments.model.resolve()),
                "model_sha256": next(iter(model_hashes)),
                "profile": "pair_transition_experiment",
                "fps": FPS,
                "pair_conf": PAIR_CONF,
                "videos": video_summaries,
                "issue_categories": sorted(issue_categories),
                "final_recommendation": final_recommendation,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(
        report_path,
        arguments.model.resolve(),
        next(iter(model_hashes)),
        video_summaries,
        final_recommendation,
    )
    print()
    print(report_path.read_text(encoding="utf-8"))
    print(f"Detailed CSV: {results_path}")
    print(f"Machine summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
