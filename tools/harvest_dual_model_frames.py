#!/usr/bin/env python3
"""Harvest model-specific review frames from scored experiment recordings.

The input may be one legacy MP4 or a long session split across ``_v1.mp4``,
``_v2.mp4``, and later chunks. The harvester reads the recording timeline from
each Jetson ``*_summary.json`` file and runs every requested model over the same
sampled frames.

Three review categories are written for each model:

``true_mating_low_confidence``
    The lowest-confidence frames from the safe interior of each human-scored
    mating. Zero-confidence frames are included, so complete detector misses are
    available for labeling.

``false_positive_high_confidence``
    The highest-confidence detections safely outside every scored mating.

``false_positive_post_mating_2min``
    The highest-confidence detections after each scored mating ends. The default
    window starts 10 seconds after the end, lasts at most two minutes, and stops
    10 seconds before the next scored mating. Ten frames are selected per mating
    by default.

Delivered vibration intervals are excluded. Negative folders are produced only
when a video's ground truth is explicitly complete and its declared count
matches its start/end intervals. No YOLO labels are created. Every image still
needs human review before it becomes training data.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import harvest_safe_retraining_frames as safe


TRUE_LOW = "true_mating_low_confidence"
FALSE_HIGH = "false_positive_high_confidence"
FALSE_POST_END = "false_positive_post_mating_2min"
CATEGORIES = (TRUE_LOW, FALSE_HIGH, FALSE_POST_END)
SEGMENT_SUFFIX = re.compile(r"_v(?P<number>\d+)$", re.IGNORECASE)
COPY_SUFFIX = re.compile(r"\s+\(copy(?:\s+\d+)?\)$", re.IGNORECASE)


@dataclass(frozen=True)
class ModelSpec:
    """A short output name and an Ultralytics model path."""

    name: str
    path: Path


@dataclass(frozen=True)
class SegmentSpec:
    """One encoded video chunk and its session/video time mapping."""

    number: int
    path: Path
    start_session_s: float
    end_session_s: float
    reported_frames: int
    fps: float = 0.0
    frame_count: int = 0
    video_start_s: float = 0.0
    video_end_s: float = 0.0

    @property
    def session_duration_s(self) -> float:
        """Return the wall-clock span represented by this segment."""

        return max(0.0, self.end_session_s - self.start_session_s)

    @property
    def video_duration_s(self) -> float:
        """Return the encoded playback duration represented by this segment."""

        return max(0.0, self.video_end_s - self.video_start_s)

    def frame_video_time(self, local_frame_index: int) -> float:
        """Map a local frame number to continuous encoded-video time."""

        return self.video_start_s + local_frame_index / self.fps

    def frame_session_time(self, local_frame_index: int) -> float:
        """Map a local frame number to Jetson session time.

        The camera occasionally writes slightly fewer than ten frames per wall
        second. Linear interpolation keeps summary-recorded vibration times
        aligned with the encoded video despite that small drift.
        """

        if self.frame_count <= 0 or self.session_duration_s <= 0:
            return self.start_session_s + local_frame_index / self.fps
        fraction = min(1.0, max(0.0, local_frame_index / self.frame_count))
        return self.start_session_s + fraction * self.session_duration_s

    def session_to_video_time(self, session_time_s: float) -> float:
        """Convert a summary timestamp inside this segment to video time."""

        if self.session_duration_s <= 0:
            return self.video_start_s
        fraction = (session_time_s - self.start_session_s) / self.session_duration_s
        fraction = min(1.0, max(0.0, fraction))
        return self.video_start_s + fraction * self.video_duration_s


@dataclass(frozen=True)
class PostMatingWindow:
    """A safe negative window after one human-scored mating."""

    mating_index: int
    start_s: float
    end_s: float


@dataclass
class FrameCandidate:
    """A sampled frame with enough data to reopen and save it later."""

    segment_number: int
    segment_path: Path
    local_frame_index: int
    t_sec: float
    session_time_s: float
    conf: float
    feat: object
    best_box_xyxy: tuple[float, float, float, float] | None

    @property
    def identity(self) -> tuple[int, int]:
        """Return a stable identity within one recording session."""

        return self.segment_number, self.local_frame_index


@dataclass(frozen=True)
class FrameSelection:
    """One selected review frame and its ground-truth relationship."""

    category: str
    candidate: FrameCandidate
    mating_indices: tuple[int, ...]


@dataclass(frozen=True)
class SessionInputs:
    """Resolved files and timing data for one ground-truth session."""

    session_key: str
    record: safe.VideoGroundTruth
    summary_path: Path | None
    summary: dict
    segments: tuple[SegmentSpec, ...]
    stimulus_windows_video_s: tuple[safe.StimulusWindow, ...]
    missing_segment_names: tuple[str, ...] = ()
    ignored_after_gap_names: tuple[str, ...] = ()
    omitted_ground_truth_mating_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class SegmentResolution:
    """Available segment prefix plus any files absent from the media folder."""

    segments: tuple[SegmentSpec, ...]
    missing_segment_names: tuple[str, ...]
    ignored_after_gap_names: tuple[str, ...]


@dataclass(frozen=True)
class SegmentLocalTime:
    """A timestamp measured inside one numbered MP4 segment."""

    segment_number: int
    local_time_s: float


@dataclass(frozen=True)
class SegmentLocalMatingInterval:
    """One mating whose endpoints still use segment-local time."""

    mating_index: int
    start: SegmentLocalTime
    end: SegmentLocalTime


@dataclass(frozen=True)
class SegmentLocalGroundTruth:
    """Ground truth awaiting conversion with the real MP4 durations."""

    key: str
    filename: str
    intervals: tuple[SegmentLocalMatingInterval, ...]
    declared_count: int | None
    ground_truth_complete: bool


def clean_session_stem(stem: str) -> str:
    """Strip video-segment and Finder copy suffixes from a filename stem."""

    cleaned = COPY_SUFFIX.sub("", stem)
    return SEGMENT_SUFFIX.sub("", cleaned)


def parse_segment_local_time(value: str | None) -> SegmentLocalTime | None:
    """Parse ``vN@H:MM:SS`` from the simplified segmented CSV."""

    text = (value or "").strip()
    match = re.fullmatch(r"v(\d+)@(.+)", text, flags=re.IGNORECASE)
    if match is None:
        return None
    local_time_s = safe.parse_seconds(match.group(2))
    if local_time_s is None:
        return None
    return SegmentLocalTime(
        segment_number=int(match.group(1)),
        local_time_s=local_time_s,
    )


def load_ground_truth_source(
    path: Path,
) -> dict[str, safe.VideoGroundTruth | SegmentLocalGroundTruth]:
    """Load ordinary continuous-time CSV or segment-local wide CSV data."""

    header, rows = safe._read_ground_truth_rows(path)
    has_segment_local_time = any(
        parse_segment_local_time(value) is not None
        for row in rows
        for name, value in row.items()
        if re.fullmatch(r"m\d+[se]", name)
    )
    if not has_segment_local_time:
        return safe.load_ground_truth(path)
    if "record_type" in header:
        raise ValueError(
            "Segment-local vN@time values currently require the wide one-row-per-video CSV format"
        )

    records: dict[str, SegmentLocalGroundTruth] = {}
    for row in rows:
        filename = (row.get("video_filename") or row.get("video_key") or "").strip()
        key = (row.get("video_key") or "").strip() or Path(filename).stem
        if not key:
            continue
        mating_indices = sorted(
            {
                int(match.group(1))
                for name in row
                if (match := re.fullmatch(r"m(\d+)s", name))
            }
        )
        intervals: list[SegmentLocalMatingInterval] = []
        incomplete_endpoint = False
        for mating_index in mating_indices:
            raw_start = (row.get(f"m{mating_index}s") or "").strip()
            raw_end = (row.get(f"m{mating_index}e") or "").strip()
            start = parse_segment_local_time(raw_start)
            end = parse_segment_local_time(raw_end)
            if start is None and end is None:
                continue
            if start is None or end is None:
                incomplete_endpoint = True
                continue
            intervals.append(
                SegmentLocalMatingInterval(
                    mating_index=mating_index,
                    start=start,
                    end=end,
                )
            )

        declared_value = safe.parse_seconds(row.get("n_true"))
        declared_count = int(declared_value) if declared_value is not None else None
        count_matches = declared_count is not None and declared_count == len(intervals)
        complete_text = (row.get("ground_truth_complete") or "").strip().lower()
        requested_complete = count_matches
        if complete_text:
            requested_complete = complete_text in {"1", "true", "yes", "y"} and count_matches
        requested_complete = requested_complete and not incomplete_endpoint
        if key in records:
            raise ValueError(f"Duplicate ground-truth row for {key}")
        records[key] = SegmentLocalGroundTruth(
            key=key,
            filename=filename,
            intervals=tuple(intervals),
            declared_count=declared_count,
            ground_truth_complete=requested_complete,
        )
    return records


def materialize_ground_truth(
    source: safe.VideoGroundTruth | SegmentLocalGroundTruth,
    segments: Sequence[SegmentSpec],
) -> tuple[safe.VideoGroundTruth, tuple[int, ...]]:
    """Convert segment-local intervals into continuous encoded-video time."""

    if isinstance(source, safe.VideoGroundTruth):
        return source, ()

    by_number = {segment.number: segment for segment in segments}
    intervals: list[safe.MatingInterval] = []
    omitted: list[int] = []
    for interval in source.intervals:
        start_segment = by_number.get(interval.start.segment_number)
        end_segment = by_number.get(interval.end.segment_number)
        if start_segment is None or end_segment is None:
            omitted.append(interval.mating_index)
            continue
        for endpoint_name, endpoint, segment in (
            ("start", interval.start, start_segment),
            ("end", interval.end, end_segment),
        ):
            if endpoint.local_time_s > segment.video_duration_s + 2.0:
                raise ValueError(
                    f"Mating {interval.mating_index} {endpoint_name} "
                    f"v{endpoint.segment_number}@{endpoint.local_time_s:.3f}s exceeds "
                    f"{segment.path.name}'s {segment.video_duration_s:.3f}s duration"
                )
        start_s = start_segment.video_start_s + interval.start.local_time_s
        end_s = end_segment.video_start_s + interval.end.local_time_s
        if end_s <= start_s:
            raise ValueError(
                f"Mating {interval.mating_index} ends before it starts after segment conversion"
            )
        intervals.append(
            safe.MatingInterval(
                mating_index=interval.mating_index,
                start_s=start_s,
                end_s=end_s,
            )
        )

    ground_truth_complete = (
        source.ground_truth_complete
        and not omitted
        and source.declared_count is not None
        and source.declared_count == len(intervals)
    )
    return (
        safe.VideoGroundTruth(
            key=source.key,
            filename=source.filename,
            intervals=tuple(intervals),
            declared_count=source.declared_count,
            ground_truth_complete=ground_truth_complete,
        ),
        tuple(omitted),
    )


def parse_model_spec(value: str) -> ModelSpec:
    """Parse ``NAME=PATH`` and reject names unsafe for output folders."""

    if "=" not in value:
        raise argparse.ArgumentTypeError(
            r"Model must use NAME=PATH, for example WITHOUT=C:\models\WITHOUT.engine"
        )
    name, raw_path = value.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise argparse.ArgumentTypeError(
            "Model NAME may contain only letters, numbers, underscores, and hyphens"
        )
    if not raw_path:
        raise argparse.ArgumentTypeError("Model PATH cannot be empty")
    return ModelSpec(name=name, path=Path(raw_path))


def index_summary_paths(summary_dir: Path) -> dict[str, Path]:
    """Index non-AppleDouble session summaries by complete session stem."""

    indexed: dict[str, Path] = {}
    for path in sorted(summary_dir.rglob("*_summary.json")):
        if path.name.startswith("._"):
            continue
        session_key = path.name[: -len("_summary.json")]
        if session_key in indexed:
            raise ValueError(
                f"Duplicate summary stem {session_key}: {indexed[session_key]} and {path}"
            )
        indexed[session_key] = path
    return indexed


def resolve_summary_path(
    record: safe.VideoGroundTruth,
    summaries: dict[str, Path],
) -> tuple[str, Path]:
    """Match one ground-truth row to one full Jetson session summary."""

    filename_stem = clean_session_stem(Path(record.filename).stem)
    exact_candidates = [record.key, filename_stem]
    for candidate in exact_candidates:
        if candidate and candidate in summaries:
            return candidate, summaries[candidate]

    prefixes = [candidate for candidate in exact_candidates if candidate]
    matches = {
        session_key: path
        for session_key, path in summaries.items()
        if any(session_key.startswith(f"{prefix}_") for prefix in prefixes)
    }
    if not matches:
        raise FileNotFoundError(
            f"No *_summary.json matches ground-truth row {record.key!r} "
            f"(video_filename={record.filename!r})"
        )
    if len(matches) > 1:
        options = ", ".join(sorted(matches))
        raise ValueError(
            f"Ground-truth key {record.key!r} is ambiguous: {options}. "
            "Use the full session stem in video_key."
        )
    return next(iter(matches.items()))


def _resolve_segment_file(
    video_dir: Path,
    session_key: str,
    segment_number: int,
    summary_path_value: str,
) -> Path:
    """Find the local MP4 named by one summary segment record."""

    summary_name = Path(summary_path_value).name
    exact = video_dir / summary_name
    if exact.is_file() and "(copy" not in exact.stem.lower() and not exact.name.startswith("._"):
        return exact

    expected = f"{session_key}_v{segment_number}.mp4"
    exact = video_dir / expected
    if exact.is_file():
        return exact

    matches = [
        path
        for path in video_dir.rglob(expected)
        if "(copy" not in path.stem.lower() and not path.name.startswith("._")
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {expected} under {video_dir}; found {len(matches)}"
        )
    return matches[0]


def _summary_segment_rows(summary: dict) -> list[dict]:
    """Return valid summary segment dictionaries ordered by segment number."""

    raw_segments = summary.get("video_segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        artifacts = summary.get("artifacts")
        raw_segments = artifacts.get("videos") if isinstance(artifacts, dict) else None
    if not isinstance(raw_segments, list) or not raw_segments:
        return []
    return sorted(
        (
            raw
            for raw in raw_segments
            if isinstance(raw, dict) and raw.get("ok") is not False
        ),
        key=lambda raw: int(raw.get("segment") or 0),
    )


def _resolve_single_video_file(
    video_dir: Path,
    session_key: str,
    summary_path_value: str,
) -> Path:
    """Find the local MP4 named by a legacy single-video summary."""

    expected_names: list[str] = []
    summary_name = Path(summary_path_value).name
    if summary_name.lower().endswith(".mp4"):
        expected_names.append(summary_name)
    fallback_name = f"{session_key}.mp4"
    if fallback_name not in expected_names:
        expected_names.append(fallback_name)

    for expected_name in expected_names:
        exact = video_dir / expected_name
        if (
            exact.is_file()
            and not exact.name.startswith("._")
            and "(copy" not in exact.stem.lower()
        ):
            return exact

    matches = {
        path.resolve(): path
        for expected_name in expected_names
        for path in video_dir.rglob(expected_name)
        if not path.name.startswith("._") and "(copy" not in path.stem.lower()
    }
    if len(matches) != 1:
        names = ", ".join(expected_names)
        raise FileNotFoundError(
            f"Expected exactly one legacy MP4 ({names}) under {video_dir}; "
            f"found {len(matches)}"
        )
    return next(iter(matches.values()))


def _legacy_single_video_resolution(
    video_dir: Path,
    session_key: str,
    summary: dict,
) -> SegmentResolution | None:
    """Build one timeline segment from a pre-rotation Jetson summary.

    Older summaries store ``artifacts.video`` instead of ``video_segments``.
    Their mating and stimulus timestamps use session time, so the segment keeps
    the reported wall-clock duration for later conversion to encoded-video time.
    """

    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    summary_video = artifacts.get("video")
    if not isinstance(summary_video, str) or not summary_video.strip():
        return None

    path = _resolve_single_video_file(
        video_dir,
        session_key,
        summary_video,
    )
    reported_frames = int(summary.get("video_frames_written") or 0)
    if reported_frames <= 0:
        processor_stats = summary.get("processor_stats")
        if isinstance(processor_stats, dict):
            reported_frames = int(
                processor_stats.get("frames_processed")
                or processor_stats.get("frames_captured")
                or 0
            )

    session_duration_s = float(summary.get("session_elapsed_s") or 0.0)
    if session_duration_s <= 0 and reported_frames > 0:
        reported_fps = float(summary.get("fps") or 0.0)
        if reported_fps > 0:
            session_duration_s = reported_frames / reported_fps
    if session_duration_s <= 0:
        raise ValueError(
            f"{session_key} legacy summary has no usable session duration"
        )

    return SegmentResolution(
        segments=(
            SegmentSpec(
                number=1,
                path=path,
                start_session_s=0.0,
                end_session_s=session_duration_s,
                reported_frames=reported_frames,
            ),
        ),
        missing_segment_names=(),
        ignored_after_gap_names=(),
    )


def resolve_session_segments(
    video_dir: Path,
    session_key: str,
    summary: dict,
) -> SegmentResolution:
    """Resolve one legacy MP4 or the available contiguous segment prefix.

    Missing trailing chunks are recorded and ignored. If a chunk is missing in
    the middle, later chunks are also ignored because collapsing the gap would
    shift every ground-truth timestamp after it.
    """

    raw_segments = _summary_segment_rows(summary)
    if not raw_segments:
        legacy = _legacy_single_video_resolution(video_dir, session_key, summary)
        if legacy is not None:
            return legacy
        raise ValueError(
            f"{session_key} summary has neither video_segments nor artifacts.video"
        )

    segments: list[SegmentSpec] = []
    missing_names: list[str] = []
    ignored_after_gap: list[str] = []
    gap_seen = False
    for raw in raw_segments:
        try:
            number = int(raw["segment"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed video segment in {session_key}: {raw}") from exc
        expected_name = (
            Path(str(raw.get("path") or "")).name
            or f"{session_key}_v{number}.mp4"
        )
        try:
            path = _resolve_segment_file(
                video_dir,
                session_key,
                number,
                str(raw.get("path") or ""),
            )
        except FileNotFoundError:
            missing_names.append(expected_name)
            gap_seen = True
            continue
        if gap_seen:
            ignored_after_gap.append(path.name)
            continue
        try:
            start_session_s = float(raw["start_session_s"])
            end_session_s = float(raw["end_session_s"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed video segment in {session_key}: {raw}") from exc
        if end_session_s <= start_session_s:
            raise ValueError(f"Segment {number} in {session_key} has a non-positive duration")
        segments.append(
            SegmentSpec(
                number=number,
                path=path,
                start_session_s=start_session_s,
                end_session_s=end_session_s,
                reported_frames=int(raw.get("frames_written") or 0),
            )
        )

    segments.sort(key=lambda segment: segment.number)
    if not segments:
        raise FileNotFoundError(
            f"No recorded MP4 chunks listed by {session_key} are present under {video_dir}"
        )
    numbers = [segment.number for segment in segments]
    if numbers != list(range(1, len(segments) + 1)):
        raise ValueError(f"{session_key} segment numbers are not contiguous: {numbers}")
    for previous, current in zip(segments, segments[1:]):
        gap = current.start_session_s - previous.end_session_s
        if abs(gap) > 2.0:
            raise ValueError(
                f"{session_key} has a {gap:.3f}-second gap between "
                f"segments {previous.number} and {current.number}"
            )
    return SegmentResolution(
        segments=tuple(segments),
        missing_segment_names=tuple(missing_names),
        ignored_after_gap_names=tuple(ignored_after_gap),
    )


def segment_specs_from_summary(
    video_dir: Path,
    session_key: str,
    summary: dict,
) -> tuple[SegmentSpec, ...]:
    """Return the resolved single video or contiguous segment prefix."""

    return resolve_session_segments(video_dir, session_key, summary).segments


def probe_segments(segments: Sequence[SegmentSpec]) -> tuple[SegmentSpec, ...]:
    """Read encoded FPS/frame counts and assign continuous video-time ranges."""

    import cv2

    probed: list[SegmentSpec] = []
    video_cursor_s = 0.0
    for segment in segments:
        capture = cv2.VideoCapture(str(segment.path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video segment: {segment.path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        if fps <= 0 or frame_count <= 0:
            raise ValueError(
                f"Cannot read FPS/frame count from {segment.path}: "
                f"fps={fps}, frames={frame_count}"
            )
        if segment.reported_frames and abs(frame_count - segment.reported_frames) > 2:
            raise ValueError(
                f"{segment.path.name} contains {frame_count} frames but its summary "
                f"reports {segment.reported_frames}"
            )
        duration_s = frame_count / fps
        probed.append(
            replace(
                segment,
                fps=fps,
                frame_count=frame_count,
                video_start_s=video_cursor_s,
                video_end_s=video_cursor_s + duration_s,
            )
        )
        video_cursor_s += duration_s
    return tuple(probed)


def resolve_summaryless_single_video(
    video_dir: Path,
    record: safe.VideoGroundTruth,
) -> tuple[str, tuple[SegmentSpec, ...]]:
    """Resolve a single MP4 whose complete stimulus log comes from the CSV.

    With no Jetson summary, the ground-truth and stimulus timestamps already use
    encoded-video time. Segmented recordings still require a summary because it
    defines chunk order and the session-to-video time mapping.
    """

    video = safe.find_video(video_dir, record)
    if video is None:
        raise FileNotFoundError(
            f"No MP4 matches ground-truth row {record.key!r} "
            f"(video_filename={record.filename!r})"
        )
    segment = probe_segments(
        (
            SegmentSpec(
                number=1,
                path=video,
                start_session_s=0.0,
                end_session_s=1.0,
                reported_frames=0,
            ),
        )
    )[0]
    segment = replace(segment, end_session_s=segment.video_duration_s)
    return video.stem, (segment,)


def convert_session_windows_to_video(
    windows: Iterable[safe.StimulusWindow],
    segments: Sequence[SegmentSpec],
) -> list[safe.StimulusWindow]:
    """Convert summary-recorded wall/session intervals to encoded-video time."""

    converted: list[safe.StimulusWindow] = []
    for window in windows:
        start_segment = next(
            (
                segment
                for segment in segments
                if segment.start_session_s <= window.start_s <= segment.end_session_s
            ),
            None,
        )
        end_segment = next(
            (
                segment
                for segment in segments
                if segment.start_session_s <= window.end_s <= segment.end_session_s
            ),
            None,
        )
        if start_segment is None or end_segment is None:
            raise ValueError(
                f"Stimulus window {window.start_s:.3f}-{window.end_s:.3f}s "
                "falls outside the recorded segment timeline"
            )
        converted.append(
            safe.StimulusWindow(
                start_s=start_segment.session_to_video_time(window.start_s),
                end_s=end_segment.session_to_video_time(window.end_s),
                source=f"{window.source}:summary_session_to_video",
            )
        )
    return converted


def clip_session_windows_to_segments(
    windows: Iterable[safe.StimulusWindow],
    segments: Sequence[SegmentSpec],
) -> list[safe.StimulusWindow]:
    """Drop vibration windows outside available media and clip edge overlaps."""

    available_start = segments[0].start_session_s
    available_end = segments[-1].end_session_s
    clipped: list[safe.StimulusWindow] = []
    for window in windows:
        if window.end_s < available_start or window.start_s > available_end:
            continue
        clipped.append(
            safe.StimulusWindow(
                start_s=max(available_start, window.start_s),
                end_s=min(available_end, window.end_s),
                source=window.source,
            )
        )
    return clipped


def build_post_mating_windows(
    intervals: Sequence[safe.MatingInterval],
    boundary_buffer_s: float,
    post_end_window_s: float,
) -> tuple[PostMatingWindow, ...]:
    """Build bounded post-end windows that stop before the next true mating."""

    windows: list[PostMatingWindow] = []
    for interval in intervals:
        later_starts = [
            other.start_s
            for other in intervals
            if other.start_s > interval.end_s
        ]
        next_start = min(later_starts) if later_starts else None
        start_s = interval.end_s + boundary_buffer_s
        end_s = interval.end_s + post_end_window_s
        if next_start is not None:
            end_s = min(end_s, next_start - boundary_buffer_s)
        if end_s >= start_s:
            windows.append(PostMatingWindow(interval.mating_index, start_s, end_s))
    return tuple(windows)


def post_mating_membership(
    video_time_s: float,
    windows: Sequence[PostMatingWindow],
) -> tuple[int, ...]:
    """Return mating indices whose post-end windows contain a video time."""

    return tuple(
        window.mating_index
        for window in windows
        if window.start_s <= video_time_s <= window.end_s
    )


def ground_truth_scan_end_s(
    record: safe.VideoGroundTruth,
    post_end_window_s: float,
) -> tuple[float | None, str]:
    """Return the last video time worth scanning for this ground truth.

    Complete ground truth keeps the requested post-mating window after the final
    mating. Incomplete ground truth stops at the final scored end because later
    frames cannot safely prove a false positive.
    """

    if (
        not record.intervals
        and record.declared_count is not None
        and record.declared_count > 0
        and not record.ground_truth_complete
    ):
        return 0.0, "no_available_ground_truth_intervals"
    if not record.intervals:
        return None, "full_video_no_mating_intervals"
    last_end_s = max(interval.end_s for interval in record.intervals)
    if safe.negative_sampling_allowed(record):
        return last_end_s + post_end_window_s, "last_ground_truth_end_plus_post_window"
    return last_end_s, "last_ground_truth_end_positive_only"


def predict_best_box(model, frame, arguments) -> tuple[float, tuple[float, float, float, float] | None]:
    """Return the strongest pair confidence and its box for one frame."""

    kwargs = {
        "conf": arguments.detect_floor,
        "verbose": False,
        "imgsz": arguments.imgsz,
    }
    if arguments.device:
        kwargs["device"] = arguments.device
    results = model.predict(frame, **kwargs)
    first = results[0] if results else None
    boxes = getattr(first, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0.0, None

    confidences = [float(value) for value in boxes.conf.tolist()]
    best_index = max(range(len(confidences)), key=confidences.__getitem__)
    coordinates = boxes.xyxy[best_index].tolist()
    return confidences[best_index], tuple(float(value) for value in coordinates)


def _candidate_feature(frame):
    """Use the established 32x32 grayscale feature for diversity selection."""

    return safe._feature(frame)


def scan_session(
    inputs: SessionInputs,
    model,
    arguments,
) -> tuple[
    dict[int, list[FrameCandidate]],
    list[FrameCandidate],
    dict[int, list[FrameCandidate]],
    dict,
]:
    """Run one model across every segment and collect eligible candidates."""

    import cv2

    record = inputs.record
    true_candidates = {interval.mating_index: [] for interval in record.intervals}
    general_false_candidates: list[FrameCandidate] = []
    post_false_candidates = {interval.mating_index: [] for interval in record.intervals}
    post_windows = build_post_mating_windows(
        record.intervals,
        arguments.boundary_buffer,
        arguments.post_end_window,
    )
    sampled = 0
    inferred = 0
    excluded_stimulus = 0
    excluded_boundary = 0
    requested_scan_end_s, scan_end_basis = ground_truth_scan_end_s(
        record,
        arguments.post_end_window,
    )
    available_video_end_s = inputs.segments[-1].video_end_s
    effective_scan_end_s = (
        available_video_end_s
        if requested_scan_end_s is None
        else min(requested_scan_end_s, available_video_end_s)
    )
    scanned_segments = 0

    for segment in inputs.segments:
        if segment.video_start_s > effective_scan_end_s:
            break
        scanned_segments += 1
        capture = cv2.VideoCapture(str(segment.path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video segment: {segment.path}")
        stride = max(1, int(round(segment.fps * arguments.sample_every)))
        local_frame_index = 0
        while local_frame_index < segment.frame_count:
            capture.set(cv2.CAP_PROP_POS_FRAMES, local_frame_index)
            ok, frame = capture.read()
            if not ok:
                break

            video_time_s = segment.frame_video_time(local_frame_index)
            if video_time_s > effective_scan_end_s:
                break
            session_time_s = segment.frame_session_time(local_frame_index)
            sampled += 1
            if safe.time_in_windows(
                video_time_s,
                inputs.stimulus_windows_video_s,
            ):
                excluded_stimulus += 1
                local_frame_index += stride
                continue

            mating_indices = safe.core_mating_indices(
                video_time_s,
                record.intervals,
                arguments.boundary_buffer,
            )
            safe_outside_truth = (
                safe.negative_sampling_allowed(record)
                and safe.outside_buffered_matings(
                    video_time_s,
                    record.intervals,
                    arguments.boundary_buffer,
                )
            )
            post_indices = (
                post_mating_membership(video_time_s, post_windows)
                if safe_outside_truth
                else ()
            )
            if not mating_indices and not safe_outside_truth:
                excluded_boundary += 1
                local_frame_index += stride
                continue

            confidence, best_box = predict_best_box(model, frame, arguments)
            inferred += 1
            candidate = FrameCandidate(
                segment_number=segment.number,
                segment_path=segment.path,
                local_frame_index=local_frame_index,
                t_sec=video_time_s,
                session_time_s=session_time_s,
                conf=confidence,
                feat=_candidate_feature(frame),
                best_box_xyxy=best_box,
            )
            if mating_indices:
                for mating_index in mating_indices:
                    true_candidates[mating_index].append(candidate)
            elif confidence >= arguments.false_positive_min_conf:
                if post_indices:
                    for mating_index in post_indices:
                        post_false_candidates[mating_index].append(candidate)
                else:
                    general_false_candidates.append(candidate)

            local_frame_index += stride
        capture.release()

    stats = {
        "encoded_duration_s": available_video_end_s,
        "session_duration_s": inputs.segments[-1].end_session_s,
        "segments": len(inputs.segments),
        "segments_scanned": scanned_segments,
        "scan_end_basis": scan_end_basis,
        "requested_scan_end_video_s": requested_scan_end_s,
        "processed_through_video_s": effective_scan_end_s,
        "unscanned_tail_s": max(0.0, available_video_end_s - effective_scan_end_s),
        "sampled_frames": sampled,
        "inferred_frames": inferred,
        "stimulus_excluded_samples": excluded_stimulus,
        "boundary_excluded_samples": excluded_boundary,
        "true_candidates": sum(len(values) for values in true_candidates.values()),
        "general_false_candidates": len(general_false_candidates),
        "post_mating_false_candidates": sum(
            len(values) for values in post_false_candidates.values()
        ),
        "post_mating_windows": [asdict(window) for window in post_windows],
    }
    return true_candidates, general_false_candidates, post_false_candidates, stats


def select_extreme_diverse(
    candidates: Sequence[FrameCandidate],
    target: int,
    min_gap_s: float,
    lowest_first: bool,
) -> list[FrameCandidate]:
    """Keep the strongest confidence extreme, then add varied nearby ranks.

    The older diversity selector could omit the single lowest or highest
    confidence frame. That is undesirable for a hard-example harvest. This
    helper always keeps the absolute extreme, builds a confidence-ranked pool
    with the requested time spacing, then uses visual diversity for the
    remaining slots.
    """

    if not candidates or target <= 0:
        return []
    ordered = sorted(
        candidates,
        key=lambda candidate: candidate.conf,
        reverse=not lowest_first,
    )
    pool: list[FrameCandidate] = []
    for candidate in ordered:
        if all(abs(candidate.t_sec - existing.t_sec) >= min_gap_s for existing in pool):
            pool.append(candidate)
            if len(pool) >= target * 4:
                break
    if len(pool) <= target:
        return sorted(pool, key=lambda candidate: candidate.t_sec)

    extreme = pool[0]
    diverse = safe.select_diverse(pool[1:], target - 1, min_gap_s)
    return sorted([extreme, *diverse], key=lambda candidate: candidate.t_sec)


def select_spaced_confidence_extremes(
    candidates: Sequence[FrameCandidate],
    target: int,
    min_gap_s: float,
    lowest_first: bool,
) -> list[FrameCandidate]:
    """Select literal confidence extremes subject only to temporal spacing."""

    if not candidates or target <= 0:
        return []
    ordered = sorted(
        candidates,
        key=lambda candidate: candidate.conf,
        reverse=not lowest_first,
    )
    chosen: list[FrameCandidate] = []
    for candidate in ordered:
        if all(abs(candidate.t_sec - existing.t_sec) >= min_gap_s for existing in chosen):
            chosen.append(candidate)
            if len(chosen) >= target:
                break
    return sorted(chosen, key=lambda candidate: candidate.t_sec)


def select_candidates(
    true_candidates: dict[int, list[FrameCandidate]],
    general_false_candidates: list[FrameCandidate],
    post_false_candidates: dict[int, list[FrameCandidate]],
    arguments,
) -> list[FrameSelection]:
    """Select confidence extremes with a seven-second default spacing."""

    selections: list[FrameSelection] = []
    used: set[tuple[int, int]] = set()

    for mating_index in sorted(true_candidates):
        available = [
            candidate
            for candidate in true_candidates[mating_index]
            if candidate.identity not in used
        ]
        chosen = select_extreme_diverse(
            available,
            arguments.low_true_per_mating,
            arguments.min_gap,
            lowest_first=True,
        )
        for candidate in chosen:
            selections.append(FrameSelection(TRUE_LOW, candidate, (mating_index,)))
            used.add(candidate.identity)

    general_available = [
        candidate
        for candidate in general_false_candidates
        if candidate.identity not in used
    ]
    for candidate in select_extreme_diverse(
        general_available,
        arguments.high_false_per_session,
        arguments.min_gap,
        lowest_first=False,
    ):
        selections.append(FrameSelection(FALSE_HIGH, candidate, ()))
        used.add(candidate.identity)

    for mating_index in sorted(post_false_candidates):
        available = [
            candidate
            for candidate in post_false_candidates[mating_index]
            if candidate.identity not in used
        ]
        chosen = select_spaced_confidence_extremes(
            available,
            arguments.post_end_per_mating,
            arguments.min_gap,
            lowest_first=False,
        )
        for candidate in chosen:
            selections.append(FrameSelection(FALSE_POST_END, candidate, (mating_index,)))
            used.add(candidate.identity)

    return sorted(
        selections,
        key=lambda selection: (
            selection.candidate.t_sec,
            selection.category,
            selection.mating_indices,
        ),
    )


def _safe_time_for_filename(time_s: float) -> str:
    """Format a video timestamp for a portable JPEG filename."""

    milliseconds = int(round(time_s * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours}-{minutes:02d}-{seconds:02d}-{milliseconds:03d}"


def _box_text(box: tuple[float, float, float, float] | None) -> str:
    """Serialize a predicted review box without making it a training label."""

    if box is None:
        return ""
    return ";".join(f"{value:.2f}" for value in box)


MANIFEST_HEADER = [
    "model_name",
    "model_path",
    "ground_truth_key",
    "session_key",
    "category",
    "mating_indices",
    "segment_number",
    "segment_file",
    "local_frame_index",
    "video_time_s",
    "session_time_s",
    "model_confidence",
    "best_model_box_xyxy_review_only",
    "relative_path",
    "ground_truth_complete",
    "requires_human_review",
]


def write_session_frames(
    model_spec: ModelSpec,
    model_root: Path,
    inputs: SessionInputs,
    selections: Sequence[FrameSelection],
) -> tuple[Path, dict[str, int]]:
    """Save raw JPEGs and a session manifest, then return category counts."""

    import cv2

    manifest_dir = model_root / "_session_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{inputs.session_key}.csv"
    counts = {category: 0 for category in CATEGORIES}
    by_segment: dict[int, list[FrameSelection]] = {}
    for selection in selections:
        by_segment.setdefault(selection.candidate.segment_number, []).append(selection)

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_HEADER)
        for segment in inputs.segments:
            segment_selections = sorted(
                by_segment.get(segment.number, ()),
                key=lambda selection: selection.candidate.local_frame_index,
            )
            if not segment_selections:
                continue
            capture = cv2.VideoCapture(str(segment.path))
            if not capture.isOpened():
                raise FileNotFoundError(f"Cannot reopen video segment: {segment.path}")
            for selection in segment_selections:
                candidate = selection.candidate
                capture.set(cv2.CAP_PROP_POS_FRAMES, candidate.local_frame_index)
                ok, frame = capture.read()
                if not ok:
                    capture.release()
                    raise RuntimeError(
                        f"Cannot read frame {candidate.local_frame_index} "
                        f"from {segment.path}"
                    )
                mating_folder = (
                    f"after_mating_{selection.mating_indices[0]:03d}"
                    if selection.category == FALSE_POST_END
                    else (
                        f"mating_{selection.mating_indices[0]:03d}"
                        if selection.mating_indices
                        else "outside_all_ground_truth"
                    )
                )
                destination_dir = (
                    model_root
                    / selection.category
                    / inputs.session_key
                    / mating_folder
                )
                destination_dir.mkdir(parents=True, exist_ok=True)
                prefix = "UNLABELED_TRUE" if selection.category == TRUE_LOW else "REVIEW_FALSE"
                filename = (
                    f"{prefix}_{inputs.session_key}_v{segment.number}_"
                    f"f{candidate.local_frame_index:07d}_"
                    f"t{_safe_time_for_filename(candidate.t_sec)}_"
                    f"c{candidate.conf:.3f}.jpg"
                )
                destination = destination_dir / filename
                if not cv2.imwrite(str(destination), frame):
                    capture.release()
                    raise RuntimeError(f"Failed to write {destination}")
                relative_path = destination.relative_to(model_root)
                writer.writerow(
                    [
                        model_spec.name,
                        str(model_spec.path),
                        inputs.record.key,
                        inputs.session_key,
                        selection.category,
                        ";".join(str(index) for index in selection.mating_indices),
                        segment.number,
                        segment.path.name,
                        candidate.local_frame_index,
                        f"{candidate.t_sec:.3f}",
                        f"{candidate.session_time_s:.3f}",
                        f"{candidate.conf:.5f}",
                        _box_text(candidate.best_box_xyxy),
                        str(relative_path),
                        int(inputs.record.ground_truth_complete),
                        1,
                    ]
                )
                counts[selection.category] += 1
            capture.release()
    return manifest_path, counts


def _remove_session_outputs(model_root: Path, session_key: str) -> None:
    """Remove one interrupted session without touching completed sessions."""

    for category in CATEGORIES:
        shutil.rmtree(model_root / category / session_key, ignore_errors=True)
    for subdir, suffix in (("_session_manifests", ".csv"), ("_session_state", ".json")):
        path = model_root / subdir / f"{session_key}{suffix}"
        if path.exists():
            path.unlink()


def _read_manifest_rows(path: Path) -> list[dict[str, str]]:
    """Read one generated CSV manifest."""

    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_model_manifest(model_root: Path) -> Path:
    """Rebuild one model manifest from completed session manifests."""

    destination = model_root / "harvest_manifest.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        for path in sorted((model_root / "_session_manifests").glob("*.csv")):
            for row in _read_manifest_rows(path):
                writer.writerow(row)
    return destination


def _session_complete(model_root: Path, session_key: str) -> bool:
    """Return whether a session has both its manifest and final state marker."""

    return (
        (model_root / "_session_manifests" / f"{session_key}.csv").is_file()
        and (model_root / "_session_state" / f"{session_key}.json").is_file()
    )


def run_model(
    model_spec: ModelSpec,
    sessions: Sequence[SessionInputs],
    output_root: Path,
    arguments,
) -> dict:
    """Harvest every non-holdout session with one model, resuming by session."""

    from ultralytics import YOLO

    model_root = output_root / model_spec.name
    model_root.mkdir(parents=True, exist_ok=True)
    (model_root / "_session_state").mkdir(parents=True, exist_ok=True)
    (model_root / "_session_manifests").mkdir(parents=True, exist_ok=True)
    print(f"\n=== Model {model_spec.name}: {model_spec.path} ===")
    model = YOLO(str(model_spec.path))
    results: dict[str, dict] = {}
    model_started = time.monotonic()

    for index, inputs in enumerate(sessions, start=1):
        session_key = inputs.session_key
        state_path = model_root / "_session_state" / f"{session_key}.json"
        if arguments.resume and _session_complete(model_root, session_key):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            results[session_key] = state
            print(f"[{index}/{len(sessions)} skip] {model_spec.name}/{session_key}")
            continue

        _remove_session_outputs(model_root, session_key)
        session_started = time.monotonic()
        print(
            f"[{index}/{len(sessions)} scan] {model_spec.name}/{session_key}: "
            f"{len(inputs.record.intervals)} mating(s), "
            f"{len(inputs.segments)} segment(s)"
        )
        true_candidates, general_false, post_false, scan_stats = scan_session(
            inputs,
            model,
            arguments,
        )
        selections = select_candidates(
            true_candidates,
            general_false,
            post_false,
            arguments,
        )
        manifest_path, counts = write_session_frames(
            model_spec,
            model_root,
            inputs,
            selections,
        )
        state = {
            "status": "complete",
            "model_name": model_spec.name,
            "model_path": str(model_spec.path),
            "ground_truth_key": inputs.record.key,
            "session_key": session_key,
            "summary_path": str(inputs.summary_path or ""),
            "missing_segment_names": list(inputs.missing_segment_names),
            "ignored_after_gap_names": list(inputs.ignored_after_gap_names),
            "omitted_ground_truth_mating_indices": list(
                inputs.omitted_ground_truth_mating_indices
            ),
            "excluded_vibration_windows_video_s": [
                {
                    "start_s": window.start_s,
                    "end_s": window.end_s,
                    "source": window.source,
                }
                for window in inputs.stimulus_windows_video_s
            ],
            "segments": [
                {
                    "number": segment.number,
                    "path": str(segment.path),
                    "fps": segment.fps,
                    "frame_count": segment.frame_count,
                    "video_start_s": segment.video_start_s,
                    "video_end_s": segment.video_end_s,
                    "session_start_s": segment.start_session_s,
                    "session_end_s": segment.end_session_s,
                }
                for segment in inputs.segments
            ],
            "ground_truth_complete": inputs.record.ground_truth_complete,
            "selected": counts,
            "scan": scan_stats,
            "manifest": str(manifest_path),
            "elapsed_s": time.monotonic() - session_started,
        }
        state_path.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        results[session_key] = state
        print(
            f"[{index}/{len(sessions)} done] {model_spec.name}/{session_key}: "
            f"true-low={counts[TRUE_LOW]}, false-high={counts[FALSE_HIGH]}, "
            f"post-end={counts[FALSE_POST_END]}, "
            f"{state['elapsed_s'] / 60.0:.1f} min"
        )

    manifest = aggregate_model_manifest(model_root)
    summary = {
        "model_name": model_spec.name,
        "model_path": str(model_spec.path),
        "elapsed_s": time.monotonic() - model_started,
        "manifest": str(manifest),
        "sessions": results,
    }
    (model_root / "harvest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def write_combined_manifests(output_root: Path, model_specs: Sequence[ModelSpec]) -> dict:
    """Write exact-frame overlap and de-duplicated review manifests."""

    by_identity: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for model_spec in model_specs:
        manifest_path = output_root / model_spec.name / "harvest_manifest.csv"
        for row in _read_manifest_rows(manifest_path):
            identity = (
                row["session_key"],
                int(row["segment_number"]),
                int(row["local_frame_index"]),
            )
            by_identity.setdefault(identity, []).append(row)

    combined_path = output_root / "combined_deduplication_manifest.csv"
    overlap_path = output_root / "dual_model_overlap.csv"
    combined_header = [
        "session_key",
        "segment_number",
        "local_frame_index",
        "video_time_s",
        "selected_by_models",
        "categories",
        "model_confidences",
        "source_paths",
        "train_once_after_review",
    ]
    overlap_count = 0
    with (
        combined_path.open("w", encoding="utf-8", newline="") as combined_handle,
        overlap_path.open("w", encoding="utf-8", newline="") as overlap_handle,
    ):
        combined_writer = csv.writer(combined_handle)
        overlap_writer = csv.writer(overlap_handle)
        combined_writer.writerow(combined_header)
        overlap_writer.writerow(combined_header)
        for identity, rows in sorted(by_identity.items()):
            line = [
                identity[0],
                identity[1],
                identity[2],
                rows[0]["video_time_s"],
                ";".join(row["model_name"] for row in rows),
                ";".join(row["category"] for row in rows),
                ";".join(
                    f"{row['model_name']}={row['model_confidence']}"
                    for row in rows
                ),
                ";".join(
                    f"{row['model_name']}={row['relative_path']}"
                    for row in rows
                ),
                1,
            ]
            combined_writer.writerow(line)
            if len({row["model_name"] for row in rows}) > 1:
                overlap_writer.writerow(line)
                overlap_count += 1
    return {
        "unique_physical_frames": len(by_identity),
        "selected_by_multiple_models": overlap_count,
        "combined_manifest": str(combined_path),
        "overlap_manifest": str(overlap_path),
    }


def write_review_guide(output_root: Path, arguments, holdout: set[str]) -> None:
    """Write labeling and retraining rules beside the harvested images."""

    model_names = ", ".join(model.name for model in arguments.model)
    (output_root / "REVIEW_AND_TRAINING_GUIDE.md").write_text(
        f"""# Dual-model frame review

This harvest ran {model_names} over the same ground-truth recordings. The model
folders are separate so you can see which failure mode selected each frame.

## What to label

`true_mating_low_confidence/` contains genuine mating frames from the safe
interior of each scored mating. Draw a class-0 box around every genuine mating
pair visible anywhere in the image.

`false_positive_high_confidence/` contains confident detections outside every
scored mating. `false_positive_post_mating_2min/` is narrower: it contains up to
{arguments.post_end_per_mating} confident detections after each mating ended,
within a {arguments.post_end_window:g}-second window and before the next scored
mating.

Both false-positive folders are review queues, not ready-made background data.
Keep a frame as a negative only when the still image is clearly non-mating and no
other genuine mating pair is visible. If the answer depends on motion before or
after the frame, reject it. The harvester does not create empty `.txt` labels.

## De-duplicate before training

The same physical frame can be selected by both models.
`combined_deduplication_manifest.csv` lists one row per physical frame, and
`dual_model_overlap.csv` lists the exact overlaps. Include an overlapping frame
only once in a YOLO dataset.

## Guardrails used here

- Scored mating boundaries: {arguments.boundary_buffer:g}-second exclusion on each side
- Post-mating window: from mating end + {arguments.boundary_buffer:g} seconds to
  mating end + {arguments.post_end_window:g} seconds, or the next mating minus
  {arguments.boundary_buffer:g} seconds, whichever comes first
- Physical vibrations: excluded using each Jetson summary, with
  {arguments.stimulus_padding:g} seconds of padding on both sides
- Minimum spacing between selected frames: {arguments.min_gap:g} seconds
- Low-confidence true frames: {arguments.low_true_per_mating} per mating per model
- General false-positive frames: {arguments.high_false_per_session} per session per model
- Post-mating false-positive frames: {arguments.post_end_per_mating} per mating per model
- Entire-session holdouts: {sorted(holdout) or "none"}

Negative extraction is disabled for a session unless its declared mating count
matches all complete ground-truth intervals. Holdout sessions are never scanned.

## How to build the next dataset

Use one canonical dataset rather than treating model checkpoints as datasets:

1. Start with the original UPDATED training images and labels.
2. Add every reviewed image that was used to make WITHOUT and NEWEST.
3. Add the reviewed images from this harvest.
4. Remove duplicate source frames by session, segment, and frame number.
5. Keep complete sessions in train, validation, or final test. Never split frames
   from one session across those groups.

For these recordings, keep at least six complete sessions out of training. A
reasonable 34-session split is 22 train, 6 validation, and 6 final test. Balance
recording date, Jetson, lighting, and observed failure type across the groups.

Train separate runs from UPDATED, WITHOUT, and NEWEST on the exact same canonical
data and settings. Compare onset error, premature splitting/end error,
post-mating false-positive rate, total mating count, and scheduled-vibration
accuracy on held-out full videos. That comparison will show whether the useful
behavior is in the checkpoint initialization or in the data.
""",
        encoding="utf-8",
    )


def build_session_inputs(
    ground_truth: dict[
        str,
        safe.VideoGroundTruth | SegmentLocalGroundTruth,
    ],
    summaries: dict[str, Path],
    video_dir: Path,
    csv_stimulus_windows: dict[str, list[safe.StimulusWindow]],
    complete_csv_stimulus_logs: set[str],
    arguments,
    holdout: set[str],
) -> tuple[list[SessionInputs], dict[str, str]]:
    """Resolve media, timing, and authoritative vibration exclusions."""

    sessions: list[SessionInputs] = []
    held_out: dict[str, str] = {}
    resolved_session_keys: set[str] = set()
    errors: list[str] = []
    for key, record in sorted(ground_truth.items()):
        try:
            if key in holdout:
                held_out[key] = key
                print(f"[holdout] {key}")
                continue

            try:
                session_key, summary_path = resolve_summary_path(record, summaries)
            except FileNotFoundError:
                if key not in complete_csv_stimulus_logs:
                    raise
                if isinstance(record, SegmentLocalGroundTruth):
                    raise ValueError(
                        f"{key} uses segment-local ground truth and therefore requires "
                        "a Jetson summary"
                    )
                session_key, segments = resolve_summaryless_single_video(
                    video_dir,
                    record,
                )
                if session_key in resolved_session_keys:
                    raise ValueError(
                        f"Multiple ground-truth rows resolve to session {session_key}; "
                        "use one row per complete recording"
                    )
                resolved_session_keys.add(session_key)
                if session_key in holdout:
                    held_out[key] = session_key
                    print(f"[holdout] {key} -> {session_key}")
                    continue
                stimulus_windows = safe.merge_stimulus_windows(
                    csv_stimulus_windows.get(key, ()),
                    csv_stimulus_windows.get(session_key, ()),
                )
                sessions.append(
                    SessionInputs(
                        session_key=session_key,
                        record=record,
                        summary_path=None,
                        summary={},
                        segments=segments,
                        stimulus_windows_video_s=tuple(stimulus_windows),
                    )
                )
                print(
                    f"[csv timing] {key} -> {session_key}: no Jetson summary; "
                    "using encoded-video times and the complete CSV stimulus log"
                )
                continue

            if session_key in resolved_session_keys:
                raise ValueError(
                    f"Multiple ground-truth rows resolve to session {session_key}; "
                    "use one row per complete recording"
                )
            resolved_session_keys.add(session_key)
            if session_key in holdout:
                held_out[key] = session_key
                print(f"[holdout] {key} -> {session_key}")
                continue

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            resolution = resolve_session_segments(video_dir, session_key, summary)
            segments = probe_segments(resolution.segments)
            if resolution.missing_segment_names:
                print(
                    f"[partial] {session_key}: using segments 1-{segments[-1].number}; "
                    f"missing {', '.join(resolution.missing_segment_names)}"
                )
            if resolution.ignored_after_gap_names:
                print(
                    f"[partial] {session_key}: ignoring files after the first gap: "
                    f"{', '.join(resolution.ignored_after_gap_names)}"
                )
            materialized_record, omitted_ground_truth = materialize_ground_truth(
                record,
                segments,
            )
            if omitted_ground_truth:
                print(
                    f"[partial] {session_key}: no available video for ground-truth "
                    f"mating(s) {', '.join(map(str, omitted_ground_truth))}; "
                    "negative harvesting disabled"
                )
            summary_windows_session = safe.stimulus_windows_from_summary(
                summary,
                arguments.stimulus_default_duration,
                arguments.stimulus_padding,
            )
            summary_windows_video = convert_session_windows_to_video(
                clip_session_windows_to_segments(
                    summary_windows_session,
                    segments,
                ),
                segments,
            )
            stimulus_windows = safe.merge_stimulus_windows(
                csv_stimulus_windows.get(key, ()),
                csv_stimulus_windows.get(session_key, ()),
                summary_windows_video,
            )
            sessions.append(
                SessionInputs(
                    session_key=session_key,
                    record=materialized_record,
                    summary_path=summary_path,
                    summary=summary,
                    segments=segments,
                    stimulus_windows_video_s=tuple(stimulus_windows),
                    missing_segment_names=resolution.missing_segment_names,
                    ignored_after_gap_names=resolution.ignored_after_gap_names,
                    omitted_ground_truth_mating_indices=omitted_ground_truth,
                )
            )
        except Exception as exc:
            errors.append(f"{key}: {exc}")
    if errors:
        details = "\n".join(f"- {message}" for message in errors)
        raise ValueError(f"Input preflight failed:\n{details}")
    return sessions, held_out


def _model_fingerprint(model: ModelSpec) -> dict:
    """Record enough local file metadata to catch accidental model swaps."""

    stat = model.path.stat()
    return {
        "name": model.name,
        "path": str(model.path.resolve()),
        "bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
    }


def build_run_config(
    arguments,
    holdout: set[str],
    sessions: Sequence[SessionInputs],
) -> dict:
    """Return the settings that must match when a run is resumed."""

    return {
        "ground_truth": str(arguments.gt.resolve()),
        "ground_truth_bytes": arguments.gt.stat().st_size,
        "ground_truth_modified_ns": arguments.gt.stat().st_mtime_ns,
        "video_dir": str(arguments.video_dir.resolve()),
        "summary_dir": str(arguments.summary_dir.resolve()),
        "models": [_model_fingerprint(model) for model in arguments.model],
        "holdout": sorted(holdout),
        "media_inventory": {
            session.session_key: {
                "segments": [
                    {
                        "number": segment.number,
                        "path": str(segment.path.resolve()),
                        "bytes": segment.path.stat().st_size,
                        "modified_ns": segment.path.stat().st_mtime_ns,
                    }
                    for segment in session.segments
                ],
                "missing_segment_names": list(session.missing_segment_names),
                "ignored_after_gap_names": list(session.ignored_after_gap_names),
            }
            for session in sessions
        },
        "sample_every_s": arguments.sample_every,
        "boundary_buffer_s": arguments.boundary_buffer,
        "stimulus_default_duration_s": arguments.stimulus_default_duration,
        "stimulus_padding_s": arguments.stimulus_padding,
        "minimum_gap_s": arguments.min_gap,
        "low_true_per_mating": arguments.low_true_per_mating,
        "high_false_per_session": arguments.high_false_per_session,
        "post_end_per_mating": arguments.post_end_per_mating,
        "post_end_window_s": arguments.post_end_window,
        "detect_floor": arguments.detect_floor,
        "false_positive_min_confidence": arguments.false_positive_min_conf,
        "device": arguments.device,
        "imgsz": arguments.imgsz,
    }


def prepare_output(output_root: Path, config: dict, arguments) -> None:
    """Create a new output or verify that a resumed run uses identical settings."""

    config_path = output_root / "run_config.json"
    if output_root.exists() and arguments.force:
        shutil.rmtree(output_root)
    if output_root.exists():
        if not arguments.resume:
            raise FileExistsError(
                f"Output already exists: {output_root}. Use --resume to continue "
                "or --force to replace it."
            )
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume {output_root}: run_config.json is missing"
            )
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                "Cannot resume because model files, input paths, holdouts, or "
                "selection settings changed. Use a new output folder."
            )
        return

    output_root.mkdir(parents=True)
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_arguments(arguments) -> None:
    """Reject missing inputs, unsafe counts, and ambiguous model names."""

    if arguments.gt.suffix.lower() != ".csv":
        raise ValueError(
            "--gt must be a CSV. Export the scored Excel sheet as CSV without "
            "changing the source workbook."
        )
    for path, description in (
        (arguments.gt, "ground-truth CSV"),
        (arguments.video_dir, "video directory"),
        (arguments.summary_dir, "summary directory"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if len(arguments.model) < 1:
        raise ValueError("At least one --model NAME=PATH is required")
    if len({model.name for model in arguments.model}) != len(arguments.model):
        raise ValueError("Every model NAME must be unique")
    for model in arguments.model:
        if not model.path.is_file():
            raise FileNotFoundError(f"Missing model {model.name}: {model.path}")

    if arguments.sample_every <= 0:
        raise ValueError("--sample-every must be positive")
    for name in (
        "boundary_buffer",
        "stimulus_default_duration",
        "stimulus_padding",
        "min_gap",
        "post_end_window",
    ):
        if getattr(arguments, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    for name in (
        "low_true_per_mating",
        "high_false_per_session",
        "post_end_per_mating",
    ):
        if getattr(arguments, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if not 0 <= arguments.detect_floor <= 1:
        raise ValueError("--detect-floor must be between 0 and 1")
    if not 0 <= arguments.false_positive_min_conf <= 1:
        raise ValueError("--false-positive-min-conf must be between 0 and 1")
    if arguments.resume and arguments.force:
        raise ValueError("--resume and --force cannot be used together")


def build_parser() -> argparse.ArgumentParser:
    """Build the dual-model segmented-harvest command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Harvest low-confidence true frames and high-confidence false "
            "positives from segmented Jetson recordings."
        )
    )
    parser.add_argument("--gt", required=True, type=Path, help="Complete human ground-truth CSV")
    parser.add_argument("--video-dir", required=True, type=Path, help="Folder containing all _vN.mp4 chunks")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        help="Folder containing matching *_summary.json files (default: --video-dir)",
    )
    parser.add_argument(
        "--model",
        required=True,
        action="append",
        type=parse_model_spec,
        metavar="NAME=PATH",
        help="Model label and .engine/.pt path; repeat once per model",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output folder")
    parser.add_argument(
        "--holdout",
        default="",
        help="Comma-separated full sessions or ground-truth keys excluded from all models",
    )
    parser.add_argument("--sample-every", type=float, default=1.0)
    parser.add_argument("--boundary-buffer", type=float, default=10.0)
    parser.add_argument("--stimulus-default-duration", type=float, default=10.0)
    parser.add_argument("--stimulus-padding", type=float, default=5.0)
    parser.add_argument("--min-gap", type=float, default=7.0)
    parser.add_argument("--low-true-per-mating", type=int, default=12)
    parser.add_argument("--high-false-per-session", type=int, default=25)
    parser.add_argument("--post-end-per-mating", type=int, default=10)
    parser.add_argument("--post-end-window", type=float, default=120.0)
    parser.add_argument("--detect-floor", type=float, default=0.01)
    parser.add_argument("--false-positive-min-conf", type=float, default=0.12)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--resume", action="store_true", help="Skip sessions with complete manifests")
    parser.add_argument("--force", action="store_true", help="Replace an existing output folder")
    return parser


def run(arguments) -> dict:
    """Run every model and write model-specific plus combined manifests."""

    arguments.summary_dir = arguments.summary_dir or arguments.video_dir
    validate_arguments(arguments)
    arguments.gt = arguments.gt.resolve()
    arguments.video_dir = arguments.video_dir.resolve()
    arguments.summary_dir = arguments.summary_dir.resolve()
    arguments.model = [
        ModelSpec(model.name, model.path.resolve())
        for model in arguments.model
    ]
    arguments.out = arguments.out.resolve()
    holdout = {
        value.strip()
        for value in arguments.holdout.split(",")
        if value.strip()
    }

    ground_truth = load_ground_truth_source(arguments.gt)
    if not ground_truth:
        raise ValueError(f"No usable ground-truth rows found in {arguments.gt}")
    summaries = index_summary_paths(arguments.summary_dir)
    csv_stimulus_windows, complete_stimulus_logs = (
        safe.stimulus_windows_from_ground_truth_csv(
            arguments.gt,
            arguments.stimulus_default_duration,
            arguments.stimulus_padding,
        )
    )
    sessions, held_out = build_session_inputs(
        ground_truth,
        summaries,
        arguments.video_dir,
        csv_stimulus_windows,
        complete_stimulus_logs,
        arguments,
        holdout,
    )
    unknown_holdouts = (
        holdout
        - set(held_out)
        - set(held_out.values())
        - set(ground_truth)
    )
    if unknown_holdouts:
        raise ValueError(
            f"Holdout names do not match ground truth or resolved sessions: "
            f"{sorted(unknown_holdouts)}"
        )
    if not sessions:
        raise ValueError("Every ground-truth session is held out; there is nothing to harvest")

    config = build_run_config(arguments, holdout, sessions)
    prepare_output(arguments.out, config, arguments)
    write_review_guide(arguments.out, arguments, holdout)
    started = time.monotonic()
    model_results = [
        run_model(model_spec, sessions, arguments.out, arguments)
        for model_spec in arguments.model
    ]
    combined = write_combined_manifests(arguments.out, arguments.model)
    result = {
        "elapsed_s": time.monotonic() - started,
        "config": config,
        "held_out": held_out,
        "models": model_results,
        "combined": combined,
    }
    (arguments.out / "harvest_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and report failures without a Python traceback."""

    arguments = build_parser().parse_args(argv)
    try:
        result = run(arguments)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"\nDual-model harvest complete in {result['elapsed_s'] / 3600.0:.2f} hours: "
        f"{arguments.out}"
    )
    print(
        f"Unique physical frames: {result['combined']['unique_physical_frames']}; "
        f"selected by multiple models: "
        f"{result['combined']['selected_by_multiple_models']}"
    )
    print("Review every frame. No YOLO labels were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
