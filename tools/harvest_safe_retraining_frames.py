#!/usr/bin/env python3
"""Harvest diverse, human-review-only frames from genuinely new mating videos.

This tool is deliberately conservative:

* It trims ``--boundary-buffer`` seconds from both sides of every labeled mating.
* It excludes every delivered vibration bout found in the matching session summary.
* It selects visually different frames at least ``--min-gap`` seconds apart.
* It never creates YOLO label files. Positive frames must be boxed by a human, and
  negative candidates must be reviewed before anyone intentionally marks them as
  background.
* Entire videos named by ``--holdout`` are skipped, preventing frame-level leakage.

The ground-truth CSV may use either the historical wide format
``video_filename,n_true,m1s,m1e,...`` or the long satiety format with
``record_type=true_mating,start_s,end_s``. Long CSVs may also contain
``record_type=observed_stimulus`` rows, allowing exact physical-vibration
exclusion without copying the Jetson summary files.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass
class Cand:
    """A sampled video frame and the information used to rank it."""

    frame_idx: int
    t_sec: float
    conf: float
    feat: object = None


def _feature(frame):
    """Return a small normalized grayscale vector for visual comparison."""

    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32").ravel()
    norm = float((gray * gray).sum()) ** 0.5
    return gray / norm if norm > 0 else gray


def select_diverse(candidates: Sequence[Cand], target: int, min_gap_s: float) -> list[Cand]:
    """Select visually varied candidates while enforcing the requested time gap."""
    pool = [candidate for candidate in candidates if candidate.feat is not None]
    if len(pool) <= target:
        return sorted(pool, key=lambda candidate: candidate.t_sec)

    def distance_squared(first: Cand, second: Cand) -> float:
        """Measure visual distance between two normalized frame features."""

        return float(((first.feat - second.feat) ** 2).sum())

    mean_feature = sum(candidate.feat for candidate in pool) / float(len(pool))
    seed = min(
        pool,
        key=lambda candidate: float(((candidate.feat - mean_feature) ** 2).sum()),
    )
    chosen = [seed]
    nearest_distance = {
        id(candidate): distance_squared(candidate, seed)
        for candidate in pool
    }
    while len(chosen) < target:
        pick = None
        best_distance = -1.0
        for candidate in pool:
            if any(candidate is existing for existing in chosen):
                continue
            if any(
                abs(candidate.t_sec - existing.t_sec) < min_gap_s
                for existing in chosen
            ):
                continue
            if nearest_distance[id(candidate)] > best_distance:
                best_distance = nearest_distance[id(candidate)]
                pick = candidate
        if pick is None:
            break
        chosen.append(pick)
        for candidate in pool:
            candidate_distance = distance_squared(candidate, pick)
            if candidate_distance < nearest_distance[id(candidate)]:
                nearest_distance[id(candidate)] = candidate_distance
    return sorted(chosen, key=lambda candidate: candidate.t_sec)


def select_low_diverse(
    candidates: Sequence[Cand],
    target: int,
    min_gap_s: float,
    lowest_first: bool,
) -> list[Cand]:
    """Select confidence-extreme candidates, then maximize their visual diversity."""
    if not candidates or target <= 0:
        return []
    ordered = sorted(
        candidates,
        key=lambda candidate: candidate.conf,
        reverse=not lowest_first,
    )
    pool: list[Cand] = []
    for candidate in ordered:
        if all(abs(candidate.t_sec - existing.t_sec) >= min_gap_s for existing in pool):
            pool.append(candidate)
            if len(pool) >= target * 4:
                break
    if len(pool) <= target:
        return sorted(pool, key=lambda candidate: candidate.t_sec)
    return select_diverse(pool, target, min_gap_s)


@dataclass(frozen=True)
class MatingInterval:
    """One human-labeled mating interval in a source video."""

    mating_index: int
    start_s: float
    end_s: float


@dataclass(frozen=True)
class VideoGroundTruth:
    """Ground-truth metadata and mating intervals for one complete video."""

    key: str
    filename: str
    intervals: tuple[MatingInterval, ...]
    declared_count: int | None = None
    ground_truth_complete: bool = False


@dataclass(frozen=True)
class StimulusWindow:
    """A time range excluded because a physical stimulus was delivered."""

    start_s: float
    end_s: float
    source: str


@dataclass(frozen=True)
class SelectedFrame:
    """A harvested frame, its review category, and any mating membership."""

    category: str
    candidate: Cand
    mating_indices: tuple[int, ...]


def parse_seconds(value: str | float | int | None) -> float | None:
    """Parse seconds or H:M:S/M:S text; placeholders return ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"x", "n", "na", "n/a", "none", "ongoing"}:
        return None
    parts = text.split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 3:
        return numbers[0] * 3600.0 + numbers[1] * 60.0 + numbers[2]
    if len(numbers) == 2:
        return numbers[0] * 60.0 + numbers[1]
    if len(numbers) == 1:
        return numbers[0]
    return None


def _header_index(rows: Sequence[Sequence[str]]) -> int:
    """Find the actual CSV header after any leading notes or blank rows."""

    for index, row in enumerate(rows):
        normalized = {cell.strip().lstrip("\ufeff").lower() for cell in row}
        if "video_filename" in normalized or "video_key" in normalized:
            return index
    raise ValueError("No video_filename or video_key header row was found")


def _read_ground_truth_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a ground-truth CSV into a normalized header and row dictionaries."""

    with path.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.reader(handle))
    header_index = _header_index(raw_rows)
    header = [cell.strip().lstrip("\ufeff") for cell in raw_rows[header_index]]
    rows = [
        {header[index]: value for index, value in enumerate(row[: len(header)])}
        for row in raw_rows[header_index + 1 :]
        if row and any(cell.strip() for cell in row)
    ]
    return header, rows


def _clip_key(filename: str) -> str:
    """Return a filename stem suitable for matching videos and summaries."""

    name = Path(filename.strip()).name
    return Path(name).stem if name else ""


def _load_long_ground_truth(rows: Sequence[dict[str, str]]) -> dict[str, VideoGroundTruth]:
    """Parse the long, one-record-per-row ground-truth format."""

    grouped: dict[str, dict[str, object]] = {}
    for row in rows:
        key = (row.get("video_key") or "").strip()
        filename = (row.get("video_filename") or key).strip()
        if not key:
            key = _clip_key(filename)
        if not key:
            continue
        record = grouped.setdefault(
            key,
            {
                "filename": filename,
                "intervals": [],
                "declared_count": None,
                "complete": None,
            },
        )
        if filename:
            record["filename"] = filename
        declared = parse_seconds(row.get("declared_true_count") or row.get("n_true"))
        if declared is not None:
            record["declared_count"] = int(declared)
        complete_text = (row.get("ground_truth_complete") or "").strip().lower()
        if complete_text:
            record["complete"] = complete_text in {"1", "true", "yes", "y"}
        if (row.get("record_type") or "").strip().lower() != "true_mating":
            continue
        start = parse_seconds(row.get("start_s"))
        end = parse_seconds(row.get("end_s"))
        if start is None or end is None or end <= start:
            continue
        mating_number = parse_seconds(row.get("mating_number"))
        index = int(mating_number) if mating_number is not None else len(record["intervals"]) + 1
        record["intervals"].append(MatingInterval(index, start, end))

    parsed: dict[str, VideoGroundTruth] = {}
    for key, record in grouped.items():
        intervals = tuple(sorted(record["intervals"], key=lambda item: item.mating_index))
        declared_count = record["declared_count"]
        count_matches = declared_count is not None and declared_count == len(intervals)
        complete = bool(record["complete"]) and count_matches
        parsed[key] = VideoGroundTruth(
            key=key,
            filename=str(record["filename"]),
            intervals=intervals,
            declared_count=declared_count,
            ground_truth_complete=complete,
        )
    return parsed


def _load_wide_ground_truth(rows: Sequence[dict[str, str]]) -> dict[str, VideoGroundTruth]:
    """Parse the historical one-video-per-row ground-truth format."""

    records: dict[str, VideoGroundTruth] = {}
    for row in rows:
        filename = (row.get("video_filename") or row.get("video_key") or "").strip()
        key = (row.get("video_key") or "").strip() or _clip_key(filename)
        if not key:
            continue
        intervals: list[MatingInterval] = []
        mating_indices = sorted(
            {
                int(name[1:-1])
                for name in row
                if len(name) >= 3 and name.startswith("m") and name.endswith("s") and name[1:-1].isdigit()
            }
        )
        for index in mating_indices:
            start = parse_seconds(row.get(f"m{index}s"))
            end = parse_seconds(row.get(f"m{index}e"))
            if start is None or end is None or end <= start:
                continue
            intervals.append(MatingInterval(index, start, end))
        declared_value = parse_seconds(row.get("n_true"))
        declared_count = int(declared_value) if declared_value is not None else None
        count_matches = declared_count is not None and declared_count == len(intervals)
        complete_text = (row.get("ground_truth_complete") or "").strip().lower()
        ground_truth_complete = count_matches
        if complete_text:
            ground_truth_complete = (
                complete_text in {"1", "true", "yes", "y"}
                and count_matches
            )
        if key in records:
            raise ValueError(f"Duplicate ground-truth row for {key}")
        records[key] = VideoGroundTruth(
            key,
            filename,
            tuple(intervals),
            declared_count,
            ground_truth_complete,
        )
    return records


def load_ground_truth(path: Path) -> dict[str, VideoGroundTruth]:
    """Load either supported CSV format and index records by video key."""

    header, rows = _read_ground_truth_rows(path)
    if "record_type" in header:
        return _load_long_ground_truth(rows)
    return _load_wide_ground_truth(rows)


def find_video(video_dir: Path, record: VideoGroundTruth) -> Path | None:
    """Find the MP4 that best matches a ground-truth record."""

    requested = Path(record.filename)
    if requested.suffix.lower() == ".mp4":
        exact = video_dir / requested.name
        if exact.is_file():
            return exact
    exact_key = video_dir / f"{record.key}.mp4"
    if exact_key.is_file():
        return exact_key
    matches = sorted(video_dir.glob(f"{record.key}_*.mp4"))
    return matches[0] if matches else None


def index_summaries(summary_dir: Path) -> dict[str, list[Path]]:
    """Index session summaries by the video stem they describe."""

    indexed: dict[str, list[Path]] = {}
    for path in summary_dir.rglob("*_summary.json"):
        video_stem = path.name[: -len("_summary.json")]
        indexed.setdefault(video_stem, []).append(path)
    return indexed


def find_summary(video: Path, summaries: dict[str, list[Path]]) -> Path | None:
    """Return the unique session summary associated with a video."""

    matches = summaries.get(video.stem, [])
    if len(matches) > 1:
        joined = ", ".join(str(path) for path in matches)
        raise ValueError(f"Multiple summaries match {video.name}: {joined}")
    return matches[0] if matches else None


def _numeric(mapping: dict, *names: str) -> float | None:
    """Read the first usable numeric value from a set of field aliases."""

    for name in names:
        value = mapping.get(name)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def stimulus_windows_from_summary(
    summary: dict,
    default_duration_s: float,
    padding_s: float,
) -> list[StimulusWindow]:
    """Return physical stimulus intervals recorded in a session summary."""
    delivered: list[tuple[float, float, str]] = []
    for collection_name in ("matings", "active_matings", "pending_matings", "discarded_matings"):
        collection = summary.get(collection_name)
        if not isinstance(collection, list):
            continue
        for mating in collection:
            if not isinstance(mating, dict):
                continue
            punishments = mating.get("punishments")
            if not isinstance(punishments, list):
                continue
            for punishment in punishments:
                if not isinstance(punishment, dict) or punishment.get("delivered") is not True:
                    continue
                start = _numeric(
                    punishment,
                    "delivery_session_time_s",
                    "delivered_at_session_time_s",
                    "session_time_s",
                )
                if start is None:
                    continue
                duration = _numeric(punishment, "stimulus_duration_s", "duration_s")
                delivered.append(
                    (start, duration if duration is not None else default_duration_s, collection_name)
                )

    observed = summary.get("observed_stimuli")
    if isinstance(observed, list):
        for stimulus in observed:
            if not isinstance(stimulus, dict) or stimulus.get("applied") is False:
                continue
            start = _numeric(stimulus, "time_s", "session_time_s", "delivery_session_time_s")
            if start is None:
                continue
            duration = _numeric(stimulus, "stimulus_duration_s", "duration_s")
            delivered.append(
                (start, duration if duration is not None else default_duration_s, "observed_stimuli")
            )

    unique: dict[float, StimulusWindow] = {}
    for start, duration, source in delivered:
        key = round(start, 3)
        unique[key] = StimulusWindow(
            start_s=max(0.0, start - padding_s),
            end_s=start + max(0.0, duration) + padding_s,
            source=source,
        )
    return [unique[key] for key in sorted(unique)]


def stimulus_windows_from_ground_truth_csv(
    path: Path,
    default_duration_s: float,
    padding_s: float,
) -> tuple[dict[str, list[StimulusWindow]], set[str]]:
    """Load authoritative physical-vibration intervals from long or wide CSV data."""
    header, rows = _read_ground_truth_rows(path)

    windows: dict[str, list[StimulusWindow]] = {}
    complete_logs: set[str] = set()
    for row in rows:
        key = (row.get("video_key") or "").strip()
        filename = (row.get("video_filename") or key).strip()
        if not key:
            key = _clip_key(filename)
        if not key:
            continue

        complete_text = (row.get("stimulus_log_complete") or "").strip().lower()
        if complete_text in {"1", "true", "yes", "y"}:
            complete_logs.add(key)

        if "record_type" not in header:
            duration = parse_seconds(row.get("stimulus_duration_s"))
            if duration is None:
                duration = default_duration_s
            for value in (row.get("observed_stimuli_s") or "").split(";"):
                start = parse_seconds(value)
                if start is None:
                    continue
                windows.setdefault(key, []).append(
                    StimulusWindow(
                        start_s=max(0.0, start - padding_s),
                        end_s=start + max(0.0, duration) + padding_s,
                        source="ground_truth_csv",
                    )
                )
            continue

        record_type = (row.get("record_type") or "").strip().lower()
        if record_type not in {
            "observed_stimulus",
            "delivered_stimulus",
            "physical_vibration",
        }:
            continue

        start = None
        for name in (
            "observed_stimulus_s",
            "vibration_start_s",
            "stimulus_start_s",
            "delivery_session_time_s",
            "start_s",
        ):
            start = parse_seconds(row.get(name))
            if start is not None:
                break
        if start is None:
            continue

        duration = None
        for name in ("stimulus_duration_s", "vibration_duration_s", "duration_s"):
            duration = parse_seconds(row.get(name))
            if duration is not None:
                break
        if duration is None:
            duration = default_duration_s
        windows.setdefault(key, []).append(
            StimulusWindow(
                start_s=max(0.0, start - padding_s),
                end_s=start + max(0.0, duration) + padding_s,
                source="ground_truth_csv",
            )
        )

    return {
        key: merge_stimulus_windows(values)
        for key, values in windows.items()
    }, complete_logs


def merge_stimulus_windows(*collections: Iterable[StimulusWindow]) -> list[StimulusWindow]:
    """Merge duplicate summary/CSV windows while retaining their provenance."""
    merged: dict[float, StimulusWindow] = {}
    for window in (item for collection in collections for item in collection):
        key = round(window.start_s, 2)
        previous = merged.get(key)
        if previous is None:
            merged[key] = window
            continue
        sources = "+".join(sorted(set(previous.source.split("+") + window.source.split("+"))))
        merged[key] = StimulusWindow(
            start_s=min(previous.start_s, window.start_s),
            end_s=max(previous.end_s, window.end_s),
            source=sources,
        )
    return [merged[key] for key in sorted(merged)]


def time_in_windows(time_s: float, windows: Iterable[StimulusWindow]) -> bool:
    """Return whether a timestamp falls inside any excluded stimulus window."""

    return any(window.start_s <= time_s <= window.end_s for window in windows)


def core_mating_indices(
    time_s: float,
    intervals: Sequence[MatingInterval],
    boundary_buffer_s: float,
) -> tuple[int, ...]:
    """Return matings whose safe interior contains the requested timestamp."""

    return tuple(
        interval.mating_index
        for interval in intervals
        if interval.start_s + boundary_buffer_s
        <= time_s
        <= interval.end_s - boundary_buffer_s
    )


def outside_buffered_matings(
    time_s: float,
    intervals: Sequence[MatingInterval],
    boundary_buffer_s: float,
) -> bool:
    """Return whether a timestamp is safely outside every labeled mating."""

    return all(
        time_s < interval.start_s - boundary_buffer_s
        or time_s > interval.end_s + boundary_buffer_s
        for interval in intervals
    )


def negative_sampling_allowed(record: VideoGroundTruth) -> bool:
    """Only complete video-level labels can prove that an outside frame is negative."""
    return record.ground_truth_complete


def choose_frames(
    candidates_by_mating: dict[int, list[Cand]],
    negative_candidates: list[Cand],
    hard_confidence: float,
    hard_per_mating: int,
    diverse_per_mating: int,
    negative_per_video: int,
    min_gap_s: float,
    interval_membership: dict[int, tuple[int, ...]],
) -> list[SelectedFrame]:
    """Choose confidence-extreme and visually diverse frames without duplicates."""
    chosen: list[SelectedFrame] = []
    used_frames: set[int] = set()

    for mating_index in sorted(candidates_by_mating):
        available = [
            candidate
            for candidate in candidates_by_mating[mating_index]
            if candidate.frame_idx not in used_frames
        ]
        hard_pool = [candidate for candidate in available if candidate.conf < hard_confidence]
        hard = select_low_diverse(
            hard_pool,
            hard_per_mating,
            min_gap_s,
            lowest_first=True,
        )
        for candidate in hard:
            chosen.append(
                SelectedFrame(
                    "positive_hard",
                    candidate,
                    interval_membership.get(candidate.frame_idx, (mating_index,)),
                )
            )
            used_frames.add(candidate.frame_idx)

        ordinary_pool = [
            candidate
            for candidate in available
            if candidate.frame_idx not in used_frames
        ]
        diverse = select_diverse(ordinary_pool, diverse_per_mating, min_gap_s)
        for candidate in diverse:
            chosen.append(
                SelectedFrame(
                    "positive_diverse",
                    candidate,
                    interval_membership.get(candidate.frame_idx, (mating_index,)),
                )
            )
            used_frames.add(candidate.frame_idx)

    negatives = select_low_diverse(
        negative_candidates,
        negative_per_video,
        min_gap_s,
        lowest_first=False,
    )
    chosen.extend(SelectedFrame("negative_review_only", candidate, ()) for candidate in negatives)
    return sorted(chosen, key=lambda item: (item.candidate.t_sec, item.category))


def _format_time(time_s: float) -> str:
    """Format seconds as a filename-safe H-MM-SS timestamp."""

    total = int(round(time_s))
    return f"{total // 3600}-{(total % 3600) // 60:02d}-{total % 60:02d}"


def _prediction_confidence(model, frame, arguments) -> float:
    """Run one frame through the model and return its strongest confidence."""

    kwargs = {"conf": arguments.detect_floor, "verbose": False}
    if arguments.device:
        kwargs["device"] = arguments.device
    if arguments.imgsz:
        kwargs["imgsz"] = arguments.imgsz
    results = model.predict(frame, **kwargs)
    first = results[0] if results else None
    boxes = getattr(first, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0.0
    return max(float(value) for value in boxes.conf.tolist())


def scan_video(video: Path, record: VideoGroundTruth, stimulus_windows, model, arguments):
    """Sample one video, classify safe candidates, and select diverse frames."""

    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = frame_count / fps if frame_count else 0.0
    stride = max(1, int(round(fps * arguments.sample_every)))

    candidates_by_mating = {interval.mating_index: [] for interval in record.intervals}
    interval_membership: dict[int, tuple[int, ...]] = {}
    negative_candidates: list[Cand] = []
    excluded_stimulus = 0
    excluded_boundary = 0
    sampled = 0

    frame_index = 0
    while not frame_count or frame_index < frame_count:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            break
        time_s = frame_index / fps
        sampled += 1
        if time_in_windows(time_s, stimulus_windows):
            excluded_stimulus += 1
            frame_index += stride
            continue

        mating_indices = core_mating_indices(
            time_s,
            record.intervals,
            arguments.boundary_buffer,
        )
        negative_eligible = negative_sampling_allowed(record) and outside_buffered_matings(
            time_s,
            record.intervals,
            arguments.boundary_buffer,
        )
        if not mating_indices and not negative_eligible:
            excluded_boundary += 1
            frame_index += stride
            continue

        confidence = _prediction_confidence(model, frame, arguments)
        candidate = Cand(frame_index, time_s, confidence, _feature(frame))
        if mating_indices:
            interval_membership[frame_index] = mating_indices
            for mating_index in mating_indices:
                candidates_by_mating[mating_index].append(candidate)
        elif confidence >= arguments.negative_conf:
            negative_candidates.append(candidate)

        frame_index += stride

    capture.release()
    selected = choose_frames(
        candidates_by_mating=candidates_by_mating,
        negative_candidates=negative_candidates,
        hard_confidence=arguments.hard_conf,
        hard_per_mating=arguments.hard_per_mating,
        diverse_per_mating=arguments.diverse_per_mating,
        negative_per_video=arguments.negative_review_per_video,
        min_gap_s=arguments.min_gap,
        interval_membership=interval_membership,
    )
    return selected, {
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "sampled_frames": sampled,
        "stimulus_excluded_samples": excluded_stimulus,
        "boundary_excluded_samples": excluded_boundary,
        "positive_candidates": sum(len(values) for values in candidates_by_mating.values()),
        "negative_candidates": len(negative_candidates),
    }


def write_selected_frames(
    video: Path,
    clip_output: Path,
    selected: Sequence[SelectedFrame],
    manifest_writer,
    record: VideoGroundTruth,
    summary_path: Path | None,
    arguments,
) -> dict[str, int]:
    """Write selected JPEGs and append one manifest row per saved frame."""

    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot reopen video for writing: {video}")
    counts = {
        "positive_hard": 0,
        "positive_diverse": 0,
        "negative_review_only": 0,
    }
    for selection in selected:
        candidate = selection.candidate
        capture.set(cv2.CAP_PROP_POS_FRAMES, candidate.frame_idx)
        ok, frame = capture.read()
        if not ok:
            continue
        category_dir = clip_output / selection.category
        category_dir.mkdir(parents=True, exist_ok=True)
        prefix = "UNLABELED" if selection.category.startswith("positive_") else "REVIEW_ONLY"
        mating_text = (
            "m" + "-".join(str(index) for index in selection.mating_indices)
            if selection.mating_indices
            else "outside_gt"
        )
        filename = (
            f"{prefix}_{record.key}_{mating_text}_f{candidate.frame_idx:07d}_"
            f"t{_format_time(candidate.t_sec)}_c{candidate.conf:.3f}.jpg"
        )
        destination = category_dir / filename
        if not cv2.imwrite(str(destination), frame):
            raise RuntimeError(f"Failed to write {destination}")
        counts[selection.category] += 1
        manifest_writer.writerow(
            [
                record.key,
                video.name,
                selection.category,
                ";".join(str(index) for index in selection.mating_indices),
                candidate.frame_idx,
                f"{candidate.t_sec:.3f}",
                f"{candidate.conf:.4f}",
                filename,
                str(destination.relative_to(arguments.out)),
                str(summary_path or ""),
                arguments.boundary_buffer,
                arguments.min_gap,
                int(record.ground_truth_complete),
                1,
            ]
        )
    capture.release()
    return counts


def write_readme(output: Path, arguments, holdout: set[str]) -> None:
    """Write the human-review instructions beside the harvested frames."""

    (output / "TRAINING_FRAME_README.md").write_text(
        f"""# Safe retraining-frame harvest

Every image in this folder requires human review.

## Positive folders

`positive_hard/` contains the lowest-confidence or completely missed frames from the
human-labeled mating cores. `positive_diverse/` contains model-independent,
visually different mating frames. Draw class-0 boxes around **every visible genuine
mating pair in the entire image**. Do not train an `UNLABELED_` image as-is.

## Negative review folder

`negative_review_only/` is not training-ready. Keep a frame only when it is clearly
non-mating from a single still image and no genuine mating exists anywhere else in
the frame. Negative candidates are disabled automatically for videos whose declared
mating count is incomplete or inconsistent. Brief mounting/courtship that only
becomes negative after watching the future should be rejected. No empty label files
are generated automatically.

## Selection guardrails

- Mating boundary exclusion: {arguments.boundary_buffer:g} seconds on both sides
- Vibration exclusion: exact delivered bouts from the ground-truth CSV and/or
  matching summary, or {arguments.stimulus_default_duration:g} seconds when
  duration is absent
- Additional vibration padding: {arguments.stimulus_padding:g} seconds
- Minimum time between selected frames: {arguments.min_gap:g} seconds
- Hard positives per mating: {arguments.hard_per_mating}
- Diverse positives per mating: {arguments.diverse_per_mating}
- Negative review candidates per video: {arguments.negative_review_per_video}
- Entire-video holdouts: {sorted(holdout) or "none"}

Never move holdout-video frames into training. Split by whole video, not by frame.
""",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for the safe harvester."""

    parser = argparse.ArgumentParser(
        description="Safely harvest diverse reviewed frames from new mating videos."
    )
    parser.add_argument("--gt", required=True, type=Path, help="Human ground-truth CSV")
    parser.add_argument("--video-dir", required=True, type=Path, help="Folder containing MP4 videos")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        help="Folder containing matching *_summary.json files (default: --video-dir)",
    )
    parser.add_argument("--model", required=True, type=Path, help="Ultralytics .pt/.engine/.onnx model")
    parser.add_argument("--out", required=True, type=Path, help="Fresh output folder")
    parser.add_argument(
        "--holdout",
        default="",
        help="Comma-separated whole-video keys excluded from every output",
    )
    parser.add_argument("--sample-every", type=float, default=1.0, help="Candidate scan interval in seconds")
    parser.add_argument("--boundary-buffer", type=float, default=10.0)
    parser.add_argument("--stimulus-default-duration", type=float, default=10.0)
    parser.add_argument("--stimulus-padding", type=float, default=0.0)
    parser.add_argument("--min-gap", type=float, default=7.0)
    parser.add_argument("--hard-per-mating", type=int, default=8)
    parser.add_argument("--diverse-per-mating", type=int, default=12)
    parser.add_argument("--negative-review-per-video", type=int, default=5)
    parser.add_argument("--detect-floor", type=float, default=0.01)
    parser.add_argument("--hard-conf", type=float, default=0.35)
    parser.add_argument("--negative-conf", type=float, default=0.35)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--allow-missing-summary",
        action="store_true",
        help="Process videos with no summary; use only when you know no vibration occurred",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output folder")
    return parser


def validate_arguments(arguments) -> None:
    """Reject missing inputs and unsafe selection settings before inference."""

    for path, description in (
        (arguments.gt, "ground-truth CSV"),
        (arguments.video_dir, "video directory"),
        (arguments.model, "model"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if arguments.sample_every <= 0 or arguments.min_gap < 0:
        raise ValueError("--sample-every must be positive and --min-gap cannot be negative")
    if arguments.boundary_buffer < 0 or arguments.stimulus_padding < 0:
        raise ValueError("Exclusion buffers cannot be negative")
    for name in ("hard_per_mating", "diverse_per_mating", "negative_review_per_video"):
        if getattr(arguments, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")


def run(arguments) -> dict:
    """Run the complete harvest and return the recorded configuration."""

    from ultralytics import YOLO

    validate_arguments(arguments)
    arguments.gt = arguments.gt.resolve()
    arguments.video_dir = arguments.video_dir.resolve()
    arguments.summary_dir = (arguments.summary_dir or arguments.video_dir).resolve()
    arguments.model = arguments.model.resolve()
    arguments.out = arguments.out.resolve()
    holdout = {value.strip() for value in arguments.holdout.split(",") if value.strip()}

    if arguments.out.exists():
        if not arguments.force:
            raise FileExistsError(f"Output already exists: {arguments.out}; use --force to replace it")
        shutil.rmtree(arguments.out)
    arguments.out.mkdir(parents=True)

    ground_truth = load_ground_truth(arguments.gt)
    if not ground_truth:
        raise ValueError(f"No usable video rows were found in {arguments.gt}")
    unknown_holdouts = holdout - set(ground_truth)
    if unknown_holdouts:
        raise ValueError(f"Holdout names are absent from ground truth: {sorted(unknown_holdouts)}")

    summaries = index_summaries(arguments.summary_dir)
    csv_stimulus_windows, complete_csv_stimulus_logs = (
        stimulus_windows_from_ground_truth_csv(
            arguments.gt,
            arguments.stimulus_default_duration,
            arguments.stimulus_padding,
        )
    )
    model = YOLO(str(arguments.model))
    manifest_path = arguments.out / "harvest_manifest.csv"
    results: dict[str, dict] = {}
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(
            [
                "video_key",
                "video_file",
                "category",
                "mating_indices",
                "frame_index",
                "time_s",
                "model_confidence",
                "filename",
                "relative_path",
                "summary_path",
                "boundary_buffer_s",
                "minimum_gap_s",
                "ground_truth_complete",
                "requires_human_review",
            ]
        )
        for key, record in sorted(ground_truth.items()):
            if key in holdout:
                results[key] = {"status": "held_out"}
                print(f"[holdout] {key}: entire video skipped")
                continue
            video = find_video(arguments.video_dir, record)
            if video is None:
                results[key] = {"status": "missing_video"}
                print(f"[missing] {key}: no matching MP4")
                continue
            summary_path = find_summary(video, summaries)
            if (
                summary_path is None
                and key not in complete_csv_stimulus_logs
                and not arguments.allow_missing_summary
            ):
                raise FileNotFoundError(
                    f"No matching summary or complete CSV stimulus log for {video.name}. "
                    "One is required to exclude vibrations. Set stimulus_log_complete=1 "
                    "only when every physical vibration is listed in the CSV, "
                    "or use --allow-missing-summary only when no vibration occurred."
                )
            stimulus_windows = list(csv_stimulus_windows.get(key, ()))
            if summary_path is not None:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                stimulus_windows = merge_stimulus_windows(
                    stimulus_windows,
                    stimulus_windows_from_summary(
                        summary,
                        arguments.stimulus_default_duration,
                        arguments.stimulus_padding,
                    ),
                )
            print(
                f"[scan] {key}: {len(record.intervals)} mating(s), "
                f"{len(stimulus_windows)} delivered vibration(s), "
                f"ground-truth-complete={record.ground_truth_complete}"
            )
            selected, scan_stats = scan_video(
                video,
                record,
                stimulus_windows,
                model,
                arguments,
            )
            clip_output = arguments.out / key
            counts = write_selected_frames(
                video,
                clip_output,
                selected,
                writer,
                record,
                summary_path,
                arguments,
            )
            results[key] = {
                "status": "harvested",
                "video": str(video),
                "summary": str(summary_path or ""),
                "complete_csv_stimulus_log": key in complete_csv_stimulus_logs,
                "ground_truth_matings": len(record.intervals),
                "declared_true_count": record.declared_count,
                "ground_truth_complete": record.ground_truth_complete,
                "delivered_vibration_windows": [
                    {
                        "start_s": window.start_s,
                        "end_s": window.end_s,
                        "source": window.source,
                    }
                    for window in stimulus_windows
                ],
                "selected": counts,
                "scan": scan_stats,
            }
            print(
                f"[done] {key}: hard={counts['positive_hard']} "
                f"diverse={counts['positive_diverse']} "
                f"negative-review={counts['negative_review_only']}"
            )

    config = {
        "ground_truth": str(arguments.gt),
        "video_dir": str(arguments.video_dir),
        "summary_dir": str(arguments.summary_dir),
        "model": str(arguments.model),
        "holdout": sorted(holdout),
        "selection": {
            "sample_every_s": arguments.sample_every,
            "boundary_buffer_s": arguments.boundary_buffer,
            "stimulus_default_duration_s": arguments.stimulus_default_duration,
            "stimulus_padding_s": arguments.stimulus_padding,
            "min_gap_s": arguments.min_gap,
            "hard_per_mating": arguments.hard_per_mating,
            "diverse_per_mating": arguments.diverse_per_mating,
            "negative_review_per_video": arguments.negative_review_per_video,
            "detect_floor": arguments.detect_floor,
            "hard_conf": arguments.hard_conf,
            "negative_conf": arguments.negative_conf,
        },
        "results": results,
    }
    (arguments.out / "harvest_summary.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_readme(arguments.out, arguments, holdout)
    return config


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line workflow and convert failures into exit code 2."""

    arguments = build_parser().parse_args(argv)
    try:
        run(arguments)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"\nSafe harvest complete: {arguments.out}")
    print("Label every positive image. Review negative candidates separately; none are training-ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
