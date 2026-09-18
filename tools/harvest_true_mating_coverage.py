#!/usr/bin/env python3
"""Extract model-independent coverage frames from human-scored matings.

The dual-model harvester finds confidence failures. This companion tool samples
only the safe interior of human-scored mating intervals and does not load a
model. For each recording it selects up to 75 additional frames: roughly half
spread across time and half chosen for visual difference from the frames already
selected. Delivered vibration windows, mating boundaries, final-test sessions,
and frames already selected by a confidence harvest are excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Iterable, Sequence

import harvest_dual_model_frames as dual
import harvest_safe_retraining_frames as safe


MANIFEST_HEADER = [
    "ground_truth_key",
    "session_key",
    "mating_indices",
    "selection_method",
    "segment_number",
    "segment_file",
    "local_frame_index",
    "video_time_s",
    "session_time_s",
    "relative_path",
    "ground_truth_complete",
    "requires_human_label",
]


@dataclass(frozen=True)
class CoverageCandidate:
    """One sampled true-mating frame available for coverage selection."""

    segment_number: int
    segment_path: Path
    local_frame_index: int
    video_time_s: float
    session_time_s: float
    mating_indices: tuple[int, ...]
    feature: object

    @property
    def identity(self) -> tuple[int, int]:
        """Return the frame identity within its recording session."""

        return self.segment_number, self.local_frame_index


@dataclass(frozen=True)
class CoverageSelection:
    """A selected candidate and the reason it was selected."""

    candidate: CoverageCandidate
    method: str


def _manifest_relative_path(root: Path, value: str) -> Path:
    """Interpret a manifest-relative path written on Windows or POSIX."""

    if "\\" in value:
        return root.joinpath(*PureWindowsPath(value).parts)
    return root / Path(value)


def load_excluded_frame_identities(
    roots: Iterable[Path],
) -> tuple[set[tuple[str, int, int]], list[dict]]:
    """Load physical frames already selected by confidence harvests."""

    identities: set[tuple[str, int, int]] = set()
    manifests: list[dict] = []
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Confidence-harvest folder is missing: {root}")
        paths = sorted(root.rglob("harvest_manifest.csv"))
        if not paths:
            raise FileNotFoundError(f"No harvest_manifest.csv found under {root}")
        for path in paths:
            stat = path.stat()
            manifests.append(
                {
                    "path": str(path.resolve()),
                    "bytes": stat.st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    identities.add(
                        (
                            row["session_key"],
                            int(row["segment_number"]),
                            int(row["local_frame_index"]),
                        )
                    )
                    source = _manifest_relative_path(path.parent, row["relative_path"])
                    if not source.is_file():
                        raise FileNotFoundError(
                            f"Manifest references a missing confidence frame: {source}"
                        )
    return identities, manifests


def scan_true_mating_candidates(
    inputs: dual.SessionInputs,
    excluded: set[tuple[str, int, int]],
    arguments,
) -> tuple[list[CoverageCandidate], dict]:
    """Sample the safe true-mating interior without running model inference."""

    import cv2

    candidates: list[CoverageCandidate] = []
    sampled = 0
    excluded_stimulus = 0
    excluded_boundary = 0
    excluded_confidence = 0
    requested_end_s = max(interval.end_s for interval in inputs.record.intervals)
    effective_end_s = min(requested_end_s, inputs.segments[-1].video_end_s)

    for segment in inputs.segments:
        if segment.video_start_s > effective_end_s:
            break
        capture = cv2.VideoCapture(str(segment.path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video segment: {segment.path}")
        stride = max(1, int(round(segment.fps * arguments.sample_every)))
        local_frame_index = 0
        while local_frame_index < segment.frame_count:
            video_time_s = segment.frame_video_time(local_frame_index)
            if video_time_s > effective_end_s:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, local_frame_index)
            ok, frame = capture.read()
            if not ok:
                break
            sampled += 1
            if safe.time_in_windows(video_time_s, inputs.stimulus_windows_video_s):
                excluded_stimulus += 1
                local_frame_index += stride
                continue
            mating_indices = safe.core_mating_indices(
                video_time_s,
                inputs.record.intervals,
                arguments.boundary_buffer,
            )
            if not mating_indices:
                excluded_boundary += 1
                local_frame_index += stride
                continue
            identity = (inputs.session_key, segment.number, local_frame_index)
            if identity in excluded:
                excluded_confidence += 1
                local_frame_index += stride
                continue
            candidates.append(
                CoverageCandidate(
                    segment_number=segment.number,
                    segment_path=segment.path,
                    local_frame_index=local_frame_index,
                    video_time_s=video_time_s,
                    session_time_s=segment.frame_session_time(local_frame_index),
                    mating_indices=mating_indices,
                    feature=safe._feature(frame),
                )
            )
            local_frame_index += stride
        capture.release()

    return candidates, {
        "requested_end_video_s": requested_end_s,
        "processed_through_video_s": effective_end_s,
        "sampled_frames": sampled,
        "candidate_frames": len(candidates),
        "stimulus_excluded_samples": excluded_stimulus,
        "boundary_or_nonmating_samples": excluded_boundary,
        "confidence_harvest_frames_excluded": excluded_confidence,
    }


def _time_gap_ok(
    candidate: CoverageCandidate,
    selected: Sequence[CoverageSelection],
    minimum_gap_s: float,
) -> bool:
    """Return whether the candidate is far enough from every selected frame."""

    return all(
        abs(candidate.video_time_s - item.candidate.video_time_s) >= minimum_gap_s
        for item in selected
    )


def _feature_distance_squared(first: CoverageCandidate, second: CoverageCandidate) -> float:
    """Measure visual distance between two normalized grayscale features."""

    return float(((first.feature - second.feature) ** 2).sum())


def select_timed_and_diverse(
    candidates: Sequence[CoverageCandidate],
    target: int,
    minimum_gap_s: float,
) -> list[CoverageSelection]:
    """Select broad time coverage first, then maximize visual difference.

    One midpoint-like frame is chosen from every scored mating before the
    remaining timed slots are filled. The second half of the budget uses greedy
    farthest-feature selection. The requested time gap is never relaxed.
    """

    if target <= 0 or not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item.video_time_s)
    selected: list[CoverageSelection] = []
    selected_ids: set[tuple[int, int]] = set()

    mating_indices = sorted(
        {index for candidate in ordered for index in candidate.mating_indices}
    )
    for mating_index in mating_indices:
        group = [
            candidate
            for candidate in ordered
            if mating_index in candidate.mating_indices
        ]
        if not group or len(selected) >= target:
            continue
        midpoint = (group[0].video_time_s + group[-1].video_time_s) / 2.0
        for candidate in sorted(
            group,
            key=lambda item: (abs(item.video_time_s - midpoint), item.video_time_s),
        ):
            if (
                candidate.identity not in selected_ids
                and _time_gap_ok(candidate, selected, minimum_gap_s)
            ):
                selected.append(CoverageSelection(candidate, "timed_midpoint"))
                selected_ids.add(candidate.identity)
                break

    timed_target = min(target, max(len(selected), math.ceil(target / 2.0)))
    while len(selected) < timed_target:
        available = [
            candidate
            for candidate in ordered
            if candidate.identity not in selected_ids
            and _time_gap_ok(candidate, selected, minimum_gap_s)
        ]
        if not available:
            break
        if selected:
            candidate = max(
                available,
                key=lambda item: min(
                    abs(item.video_time_s - chosen.candidate.video_time_s)
                    for chosen in selected
                ),
            )
        else:
            candidate = available[len(available) // 2]
        selected.append(CoverageSelection(candidate, "timed_spread"))
        selected_ids.add(candidate.identity)

    nearest_feature_distance = {
        candidate.identity: (
            min(
                _feature_distance_squared(candidate, chosen.candidate)
                for chosen in selected
            )
            if selected
            else float("inf")
        )
        for candidate in ordered
        if candidate.identity not in selected_ids
    }
    while len(selected) < target:
        available = [
            candidate
            for candidate in ordered
            if candidate.identity not in selected_ids
            and _time_gap_ok(candidate, selected, minimum_gap_s)
        ]
        if not available:
            break
        candidate = max(
            available,
            key=lambda item: nearest_feature_distance[item.identity],
        )
        selected.append(CoverageSelection(candidate, "visual_diversity"))
        selected_ids.add(candidate.identity)
        for remaining in ordered:
            if remaining.identity in selected_ids:
                continue
            distance = _feature_distance_squared(remaining, candidate)
            nearest_feature_distance[remaining.identity] = min(
                nearest_feature_distance[remaining.identity],
                distance,
            )

    return sorted(
        selected,
        key=lambda item: (
            item.candidate.video_time_s,
            item.candidate.segment_number,
            item.candidate.local_frame_index,
        ),
    )


def _remove_session_outputs(output_root: Path, session_key: str) -> None:
    """Remove one interrupted session while retaining completed sessions."""

    shutil.rmtree(output_root / "frames" / session_key, ignore_errors=True)
    for subdir, suffix in (("_session_manifests", ".csv"), ("_session_state", ".json")):
        path = output_root / subdir / f"{session_key}{suffix}"
        if path.exists():
            path.unlink()


def write_session_frames(
    output_root: Path,
    inputs: dual.SessionInputs,
    selections: Sequence[CoverageSelection],
) -> tuple[Path, dict[str, int]]:
    """Write selected JPEGs and one session-level manifest."""

    import cv2

    manifest_path = output_root / "_session_manifests" / f"{inputs.session_key}.csv"
    counts = {"timed_midpoint": 0, "timed_spread": 0, "visual_diversity": 0}
    by_segment: dict[int, list[CoverageSelection]] = {}
    for selection in selections:
        by_segment.setdefault(selection.candidate.segment_number, []).append(selection)

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_HEADER)
        for segment in inputs.segments:
            segment_selections = sorted(
                by_segment.get(segment.number, ()),
                key=lambda item: item.candidate.local_frame_index,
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
                        f"Cannot read frame {candidate.local_frame_index} from {segment.path}"
                    )
                filename = (
                    f"UNLABELED_TRUE_{inputs.session_key}_v{segment.number}_"
                    f"f{candidate.local_frame_index:07d}_"
                    f"t{dual._safe_time_for_filename(candidate.video_time_s)}_"
                    f"{selection.method}.jpg"
                )
                destination = output_root / "frames" / inputs.session_key / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), frame):
                    capture.release()
                    raise RuntimeError(f"Failed to write {destination}")
                writer.writerow(
                    [
                        inputs.record.key,
                        inputs.session_key,
                        ";".join(map(str, candidate.mating_indices)),
                        selection.method,
                        segment.number,
                        segment.path.name,
                        candidate.local_frame_index,
                        f"{candidate.video_time_s:.3f}",
                        f"{candidate.session_time_s:.3f}",
                        str(destination.relative_to(output_root)),
                        int(inputs.record.ground_truth_complete),
                        1,
                    ]
                )
                counts[selection.method] += 1
            capture.release()
    return manifest_path, counts


def aggregate_manifest(output_root: Path) -> Path:
    """Rebuild the batch manifest from completed session manifests."""

    destination = output_root / "coverage_manifest.csv"
    with destination.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        for path in sorted((output_root / "_session_manifests").glob("*.csv")):
            with path.open(encoding="utf-8-sig", newline="") as input_handle:
                for row in csv.DictReader(input_handle):
                    writer.writerow(row)
    return destination


def build_run_config(
    arguments,
    sessions: Sequence[dual.SessionInputs],
    holdout: set[str],
    exclusion_manifests: list[dict],
) -> dict:
    """Record every input that must stay fixed for safe resume behavior."""

    return {
        "ground_truth": str(arguments.gt.resolve()),
        "ground_truth_bytes": arguments.gt.stat().st_size,
        "ground_truth_modified_ns": arguments.gt.stat().st_mtime_ns,
        "video_dir": str(arguments.video_dir.resolve()),
        "summary_dir": str(arguments.summary_dir.resolve()),
        "holdout": sorted(holdout),
        "exclude_confidence_manifests": exclusion_manifests,
        "media_inventory": {
            session.session_key: [
                {
                    "number": segment.number,
                    "path": str(segment.path.resolve()),
                    "bytes": segment.path.stat().st_size,
                    "modified_ns": segment.path.stat().st_mtime_ns,
                }
                for segment in session.segments
            ]
            for session in sessions
        },
        "frames_per_session": arguments.frames_per_session,
        "sample_every_s": arguments.sample_every,
        "boundary_buffer_s": arguments.boundary_buffer,
        "stimulus_default_duration_s": arguments.stimulus_default_duration,
        "stimulus_padding_s": arguments.stimulus_padding,
        "minimum_gap_s": arguments.min_gap,
    }


def prepare_output(output_root: Path, config: dict, arguments) -> None:
    """Create an output folder or verify an exact resume configuration."""

    config_path = output_root / "run_config.json"
    if output_root.exists() and arguments.force:
        shutil.rmtree(output_root)
    if output_root.exists():
        if not arguments.resume:
            raise FileExistsError(
                f"Output already exists: {output_root}; use --resume or --force"
            )
        if not config_path.is_file():
            raise FileNotFoundError(f"Cannot resume; missing {config_path}")
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                "Cannot resume because media, ground truth, exclusions, holdouts, "
                "or selection settings changed. Use a new output folder."
            )
        return
    output_root.mkdir(parents=True)
    (output_root / "_session_manifests").mkdir()
    (output_root / "_session_state").mkdir()
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_readme(output_root: Path, arguments, holdout: set[str]) -> None:
    """Write the rules used to create this model-independent frame set."""

    (output_root / "README.md").write_text(
        f"""# True-mating coverage frames

Each recording contributes up to {arguments.frames_per_session} additional
human-scored mating frames. The first half spreads frames across recording time;
the second half favors frames that look different from the selected time anchors.

The extractor does not load a model and does not create YOLO labels. Every image
still needs a human-drawn mating-pair box.

Exclusions:

- {arguments.boundary_buffer:g} seconds at each scored mating boundary
- every delivered vibration plus {arguments.stimulus_padding:g} seconds on both sides
- frames already selected by the confidence harvest
- final-test sessions: {sorted(holdout) or "none"}
- less than {arguments.min_gap:g} seconds from another selected coverage frame

`coverage_manifest.csv` records the full session ID, segment, exact frame,
timestamp, mating number, and whether time spread or visual diversity selected it.
""",
        encoding="utf-8",
    )


def validate_arguments(arguments) -> None:
    """Reject missing inputs and invalid selection settings."""

    for path, description in (
        (arguments.gt, "ground-truth CSV"),
        (arguments.video_dir, "video directory"),
        (arguments.summary_dir, "summary directory"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if arguments.frames_per_session < 0:
        raise ValueError("--frames-per-session cannot be negative")
    if arguments.sample_every <= 0:
        raise ValueError("--sample-every must be positive")
    for name in ("boundary_buffer", "stimulus_default_duration", "stimulus_padding", "min_gap"):
        if getattr(arguments, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if arguments.resume and arguments.force:
        raise ValueError("--resume and --force cannot be used together")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""

    parser = argparse.ArgumentParser(
        description="Extract 75 timed and visually varied true-mating frames per session."
    )
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--video-dir", required=True, type=Path)
    parser.add_argument("--summary-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--holdout", default="")
    parser.add_argument(
        "--exclude-confidence-root",
        action="append",
        default=[],
        type=Path,
        help="Confidence-harvest root whose selected physical frames must not be repeated",
    )
    parser.add_argument("--frames-per-session", type=int, default=75)
    parser.add_argument("--sample-every", type=float, default=2.0)
    parser.add_argument("--boundary-buffer", type=float, default=10.0)
    parser.add_argument("--stimulus-default-duration", type=float, default=10.0)
    parser.add_argument("--stimulus-padding", type=float, default=5.0)
    parser.add_argument("--min-gap", type=float, default=7.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def run(arguments) -> dict:
    """Run model-free coverage extraction and return its summary."""

    arguments.summary_dir = arguments.summary_dir or arguments.video_dir
    validate_arguments(arguments)
    arguments.gt = arguments.gt.resolve()
    arguments.video_dir = arguments.video_dir.resolve()
    arguments.summary_dir = arguments.summary_dir.resolve()
    arguments.out = arguments.out.resolve()
    arguments.exclude_confidence_root = [
        path.resolve() for path in arguments.exclude_confidence_root
    ]
    holdout = {value.strip() for value in arguments.holdout.split(",") if value.strip()}

    ground_truth = dual.load_ground_truth_source(arguments.gt)
    if not ground_truth:
        raise ValueError(f"No usable ground-truth rows found in {arguments.gt}")
    summaries = dual.index_summary_paths(arguments.summary_dir)
    csv_stimulus_windows, complete_stimulus_logs = (
        safe.stimulus_windows_from_ground_truth_csv(
            arguments.gt,
            arguments.stimulus_default_duration,
            arguments.stimulus_padding,
        )
    )
    sessions, held_out = dual.build_session_inputs(
        ground_truth,
        summaries,
        arguments.video_dir,
        csv_stimulus_windows,
        complete_stimulus_logs,
        arguments,
        holdout,
    )
    unknown_holdouts = holdout - set(held_out) - set(held_out.values()) - set(ground_truth)
    if unknown_holdouts:
        raise ValueError(f"Unknown holdout names: {sorted(unknown_holdouts)}")
    if not sessions:
        raise ValueError("Every ground-truth session is held out")

    excluded, exclusion_manifests = load_excluded_frame_identities(
        arguments.exclude_confidence_root
    )
    config = build_run_config(arguments, sessions, holdout, exclusion_manifests)
    prepare_output(arguments.out, config, arguments)
    write_readme(arguments.out, arguments, holdout)

    started = time.monotonic()
    results: dict[str, dict] = {}
    for index, inputs in enumerate(sessions, start=1):
        state_path = arguments.out / "_session_state" / f"{inputs.session_key}.json"
        manifest_path = arguments.out / "_session_manifests" / f"{inputs.session_key}.csv"
        if arguments.resume and state_path.is_file() and manifest_path.is_file():
            results[inputs.session_key] = json.loads(state_path.read_text(encoding="utf-8"))
            print(f"[{index}/{len(sessions)} skip] coverage/{inputs.session_key}")
            continue

        _remove_session_outputs(arguments.out, inputs.session_key)
        session_started = time.monotonic()
        print(
            f"[{index}/{len(sessions)} scan] coverage/{inputs.session_key}: "
            f"{len(inputs.record.intervals)} scored mating(s)"
        )
        candidates, scan_stats = scan_true_mating_candidates(inputs, excluded, arguments)
        selections = select_timed_and_diverse(
            candidates,
            arguments.frames_per_session,
            arguments.min_gap,
        )
        manifest_path, counts = write_session_frames(
            arguments.out,
            inputs,
            selections,
        )
        state = {
            "status": "complete",
            "ground_truth_key": inputs.record.key,
            "session_key": inputs.session_key,
            "summary_path": str(inputs.summary_path or ""),
            "segments": [asdict(segment) | {"path": str(segment.path)} for segment in inputs.segments],
            "selected": counts,
            "selected_total": len(selections),
            "scan": scan_stats,
            "manifest": str(manifest_path),
            "elapsed_s": time.monotonic() - session_started,
        }
        state_path.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        results[inputs.session_key] = state
        print(
            f"[{index}/{len(sessions)} done] coverage/{inputs.session_key}: "
            f"{len(selections)}/{arguments.frames_per_session} frames, "
            f"{state['elapsed_s'] / 60.0:.1f} min"
        )

    manifest_path = aggregate_manifest(arguments.out)
    result = {
        "elapsed_s": time.monotonic() - started,
        "config": config,
        "held_out": held_out,
        "manifest": str(manifest_path),
        "sessions": results,
    }
    (arguments.out / "coverage_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and report failures without a traceback."""

    arguments = build_parser().parse_args(argv)
    try:
        result = run(arguments)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    selected = sum(
        session.get("selected_total", 0)
        for session in result["sessions"].values()
    )
    print(
        f"\nCoverage harvest complete in {result['elapsed_s'] / 3600.0:.2f} hours: "
        f"{selected} frames -> {arguments.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
