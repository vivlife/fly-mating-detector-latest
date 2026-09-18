#!/usr/bin/env python3
"""Flatten confidence and coverage harvests into one labeling folder.

Raw harvest outputs remain untouched. Exact physical frames selected by both
models are copied once, model confidences are retained in the filename and
manifest, and the timestamped Jetson run ID is removed from the display name.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Sequence


LOW_TRUE_DIR = "01_low_confidence_true_matings"
FALSE_ROOT = "02_false_positives"
FALSE_POST_DIR = f"{FALSE_ROOT}/01_fp_2min_after_mating"
FALSE_OTHER_DIR = f"{FALSE_ROOT}/02_other_false_positives"
COVERAGE_DIR = "03_true_mating_timed_diverse"
OWNERSHIP_MARKER = ".frames_for_label_builder.json"


@dataclass
class ConfidenceFrame:
    """One physical confidence-selected frame, possibly chosen by both models."""

    session_key: str
    ground_truth_key: str
    segment_number: int
    local_frame_index: int
    video_time_s: float
    mating_indices: set[str] = field(default_factory=set)
    categories: set[str] = field(default_factory=set)
    model_confidences: dict[str, float] = field(default_factory=dict)
    source_paths: list[Path] = field(default_factory=list)

    @property
    def identity(self) -> tuple[str, int, int]:
        """Return the recording/segment/frame identity."""

        return self.session_key, self.segment_number, self.local_frame_index


@dataclass(frozen=True)
class CoverageFrame:
    """One model-independent true-mating coverage frame."""

    session_key: str
    ground_truth_key: str
    segment_number: int
    local_frame_index: int
    video_time_s: float
    mating_indices: str
    selection_method: str
    source_path: Path

    @property
    def identity(self) -> tuple[str, int, int]:
        """Return the recording/segment/frame identity."""

        return self.session_key, self.segment_number, self.local_frame_index


FINAL_MANIFEST_HEADER = [
    "relative_path",
    "display_video_name",
    "ground_truth_key",
    "full_session_key",
    "segment_number",
    "local_frame_index",
    "video_time_s",
    "video_time_hms",
    "reason",
    "mating_indices",
    "selected_by_models",
    "model_confidences",
    "source_paths",
    "requires_human_review",
]


def display_video_name(value: str) -> str:
    """Remove segment and timestamp IDs while retaining the experiment name."""

    name = Path(value).stem
    name = re.sub(r"_v\d+$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"_20\d{6}(?:_\d{6,}){1,2}$", "", name)
    name = re.sub(r"_\d{6,}$", "", name)
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return name or "recording"


def format_time_for_filename(time_s: float) -> str:
    """Format an exact timestamp without Windows-forbidden colon characters."""

    milliseconds = int(round(time_s * 1000.0))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours}h{minutes:02d}m{seconds:02d}s{milliseconds:03d}ms"


def format_time_hms(time_s: float) -> str:
    """Format a manifest timestamp as H:MM:SS.mmm."""

    milliseconds = int(round(time_s * 1000.0))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def resolve_relative_path(root: Path, value: str) -> Path:
    """Resolve a relative path written by Windows or POSIX Python."""

    if "\\" in value:
        return root.joinpath(*PureWindowsPath(value).parts)
    return root / Path(value)


def read_confidence_frames(roots: Sequence[Path]) -> dict[tuple[str, int, int], ConfidenceFrame]:
    """Read and de-duplicate every confidence-harvest manifest."""

    frames: dict[tuple[str, int, int], ConfidenceFrame] = {}
    manifests_seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Confidence-harvest folder is missing: {root}")
        manifests = sorted(root.rglob("harvest_manifest.csv"))
        if not manifests:
            raise FileNotFoundError(f"No harvest_manifest.csv found under {root}")
        for manifest in manifests:
            resolved_manifest = manifest.resolve()
            if resolved_manifest in manifests_seen:
                continue
            manifests_seen.add(resolved_manifest)
            with manifest.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    identity = (
                        row["session_key"],
                        int(row["segment_number"]),
                        int(row["local_frame_index"]),
                    )
                    source = resolve_relative_path(manifest.parent, row["relative_path"])
                    if not source.is_file():
                        raise FileNotFoundError(
                            f"Confidence manifest references a missing image: {source}"
                        )
                    item = frames.setdefault(
                        identity,
                        ConfidenceFrame(
                            session_key=row["session_key"],
                            ground_truth_key=row["ground_truth_key"],
                            segment_number=identity[1],
                            local_frame_index=identity[2],
                            video_time_s=float(row["video_time_s"]),
                        ),
                    )
                    if abs(item.video_time_s - float(row["video_time_s"])) > 0.002:
                        raise ValueError(f"Conflicting timestamps for physical frame {identity}")
                    item.categories.add(row["category"])
                    item.mating_indices.update(
                        value for value in row["mating_indices"].split(";") if value
                    )
                    item.model_confidences[row["model_name"]] = float(row["model_confidence"])
                    item.source_paths.append(source)

    for identity, item in frames.items():
        has_true = "true_mating_low_confidence" in item.categories
        has_false = bool(
            item.categories
            & {"false_positive_high_confidence", "false_positive_post_mating_2min"}
        )
        if has_true and has_false:
            raise ValueError(
                f"Physical frame {identity} is classified as both true and false across manifests"
            )
    return frames


def read_coverage_frames(roots: Sequence[Path]) -> dict[tuple[str, int, int], CoverageFrame]:
    """Read and de-duplicate all model-independent coverage manifests."""

    frames: dict[tuple[str, int, int], CoverageFrame] = {}
    manifests_seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Coverage-harvest folder is missing: {root}")
        manifests = sorted(root.rglob("coverage_manifest.csv"))
        if not manifests:
            raise FileNotFoundError(f"No coverage_manifest.csv found under {root}")
        for manifest in manifests:
            resolved_manifest = manifest.resolve()
            if resolved_manifest in manifests_seen:
                continue
            manifests_seen.add(resolved_manifest)
            with manifest.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    identity = (
                        row["session_key"],
                        int(row["segment_number"]),
                        int(row["local_frame_index"]),
                    )
                    source = resolve_relative_path(manifest.parent, row["relative_path"])
                    if not source.is_file():
                        raise FileNotFoundError(
                            f"Coverage manifest references a missing image: {source}"
                        )
                    item = CoverageFrame(
                        session_key=row["session_key"],
                        ground_truth_key=row["ground_truth_key"],
                        segment_number=identity[1],
                        local_frame_index=identity[2],
                        video_time_s=float(row["video_time_s"]),
                        mating_indices=row["mating_indices"],
                        selection_method=row["selection_method"],
                        source_path=source,
                    )
                    previous = frames.get(identity)
                    if previous is not None and previous != item:
                        raise ValueError(f"Conflicting coverage rows for physical frame {identity}")
                    frames[identity] = item
    return frames


def confidence_destination(item: ConfidenceFrame) -> tuple[str, str]:
    """Return the ordered output folder and short extraction reason."""

    if "true_mating_low_confidence" in item.categories:
        return LOW_TRUE_DIR, "low_conf_true"
    if "false_positive_post_mating_2min" in item.categories:
        return FALSE_POST_DIR, "fp_2min_after_end"
    return FALSE_OTHER_DIR, "false_positive"


def confidence_filename(item: ConfidenceFrame, reason: str) -> str:
    """Build a readable, collision-resistant confidence-frame filename."""

    display = display_video_name(item.ground_truth_key or item.session_key)
    timestamp = format_time_for_filename(item.video_time_s)
    frame_token = f"v{item.segment_number}f{item.local_frame_index:07d}"
    confidence_tokens = "__".join(
        f"{model}-c{confidence:.3f}"
        for model, confidence in sorted(item.model_confidences.items())
    )
    return f"{display}__t{timestamp}__{reason}__{frame_token}__{confidence_tokens}.jpg"


def coverage_filename(item: CoverageFrame) -> tuple[str, str]:
    """Build a readable coverage filename and short reason."""

    display = display_video_name(item.ground_truth_key or item.session_key)
    timestamp = format_time_for_filename(item.video_time_s)
    frame_token = f"v{item.segment_number}f{item.local_frame_index:07d}"
    reason = "diverse_true" if item.selection_method == "visual_diversity" else "timed_true"
    return f"{display}__t{timestamp}__{reason}__{frame_token}.jpg", reason


def write_readme(output: Path, counts: dict, overlap_skipped: int) -> None:
    """Explain the final folder layout and labeling requirements."""

    (output / "README.md").write_text(
        f"""# Frames for labeling

This folder combines the completed 30-second experiment harvest with the 12 new
training-session harvests. The original raw harvest folders were not changed.

## Folder order

1. `01_low_confidence_true_matings/` contains real mating frames where WITHOUT
   or NEWEST was uncertain or missed the pair. Draw the class-0 mating-pair box.
2. `02_false_positives/01_fp_2min_after_mating/` contains detections from the
   two minutes after a scored mating ended. Review these first.
3. `02_false_positives/02_other_false_positives/` contains the remaining
   detections outside all scored matings.
4. `03_true_mating_timed_diverse/` contains model-independent true-mating frames
   selected for time coverage and visual difference. Draw the class-0 box.

False-positive images are review candidates. Keep one as a background image only
when the still frame clearly contains no mating pair anywhere in view. Reject
ambiguous stills instead of guessing.

The final-test recordings (`mating61`, `mating67`, `ov8`, `37_8min`, `40_8min`,
and `41_8min`) were not scanned and do not appear here.

## Filename format

Each filename contains the short recording name, exact video time, extraction
reason, segment/frame identity, and model confidence when applicable. Colons are
written as `h`, `m`, and `s` because Windows does not permit colons in filenames.
The complete `H:MM:SS.mmm` value is also in `frames_for_label_manifest.csv`.

## Counts

- Low-confidence true mating: {counts['low_true']}
- Two-minute post-mating false positives: {counts['false_post']}
- Other false positives: {counts['false_other']}
- Timed/diverse true mating: {counts['coverage']}
- Coverage duplicates omitted because the same physical frame was already in a confidence folder: {overlap_skipped}

No YOLO `.txt` files were created. Every image requires human review.
""",
        encoding="utf-8",
    )


def run(arguments) -> dict:
    """Build the flattened labeling folder without changing raw harvests."""

    for root in [*arguments.confidence_root, *arguments.coverage_root]:
        if not root.exists():
            raise FileNotFoundError(root)
    if arguments.out.exists():
        if not arguments.force:
            raise FileExistsError(f"Output already exists: {arguments.out}; use --force")
        if not (arguments.out / OWNERSHIP_MARKER).is_file():
            raise FileExistsError(
                f"Refusing to replace {arguments.out}: it was not created by this organizer"
            )
        shutil.rmtree(arguments.out)
    arguments.out.mkdir(parents=True)
    (arguments.out / OWNERSHIP_MARKER).write_text(
        json.dumps(
            {
                "purpose": "marks a folder that organize_frames_for_label.py may rebuild",
                "status": "building",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    confidence = read_confidence_frames(arguments.confidence_root)
    coverage = read_coverage_frames(arguments.coverage_root)
    for relative_dir in (LOW_TRUE_DIR, FALSE_POST_DIR, FALSE_OTHER_DIR, COVERAGE_DIR):
        (arguments.out / relative_dir).mkdir(parents=True, exist_ok=True)

    rows: list[list[object]] = []
    counts = {"low_true": 0, "false_post": 0, "false_other": 0, "coverage": 0}
    for identity, item in sorted(confidence.items()):
        relative_dir, reason = confidence_destination(item)
        filename = confidence_filename(item, reason)
        destination = arguments.out / relative_dir / filename
        shutil.copy2(item.source_paths[0], destination)
        if relative_dir == LOW_TRUE_DIR:
            counts["low_true"] += 1
        elif relative_dir == FALSE_POST_DIR:
            counts["false_post"] += 1
        else:
            counts["false_other"] += 1
        rows.append(
            [
                str(destination.relative_to(arguments.out)),
                display_video_name(item.ground_truth_key or item.session_key),
                item.ground_truth_key,
                item.session_key,
                item.segment_number,
                item.local_frame_index,
                f"{item.video_time_s:.3f}",
                format_time_hms(item.video_time_s),
                reason,
                ";".join(sorted(item.mating_indices, key=lambda value: int(value))),
                ";".join(sorted(item.model_confidences)),
                ";".join(
                    f"{model}={confidence_value:.5f}"
                    for model, confidence_value in sorted(item.model_confidences.items())
                ),
                ";".join(str(path) for path in item.source_paths),
                1,
            ]
        )

    overlap_skipped = 0
    for identity, item in sorted(coverage.items()):
        if identity in confidence:
            overlap_skipped += 1
            continue
        filename, reason = coverage_filename(item)
        destination = arguments.out / COVERAGE_DIR / filename
        shutil.copy2(item.source_path, destination)
        counts["coverage"] += 1
        rows.append(
            [
                str(destination.relative_to(arguments.out)),
                display_video_name(item.ground_truth_key or item.session_key),
                item.ground_truth_key,
                item.session_key,
                item.segment_number,
                item.local_frame_index,
                f"{item.video_time_s:.3f}",
                format_time_hms(item.video_time_s),
                reason,
                item.mating_indices,
                "",
                "",
                str(item.source_path),
                1,
            ]
        )

    manifest_path = arguments.out / "frames_for_label_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FINAL_MANIFEST_HEADER)
        writer.writerows(sorted(rows, key=lambda row: (str(row[8]), str(row[1]), float(row[6]))))

    write_readme(arguments.out, counts, overlap_skipped)
    result = {
        "status": "complete",
        "confidence_roots": [str(path.resolve()) for path in arguments.confidence_root],
        "coverage_roots": [str(path.resolve()) for path in arguments.coverage_root],
        "counts": counts,
        "coverage_duplicates_skipped": overlap_skipped,
        "total_unique_frames": sum(counts.values()),
        "manifest": str(manifest_path),
    }
    (arguments.out / "BUILD_COMPLETE.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (arguments.out / OWNERSHIP_MARKER).write_text(
        json.dumps(
            {
                "purpose": "marks a folder that organize_frames_for_label.py may rebuild",
                "status": "complete",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""

    parser = argparse.ArgumentParser(description="Build one flat frames_for_label folder.")
    parser.add_argument("--confidence-root", action="append", required=True, type=Path)
    parser.add_argument("--coverage-root", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the organizer and report failures without a traceback."""

    arguments = build_parser().parse_args(argv)
    try:
        result = run(arguments)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"frames_for_label complete: {result['total_unique_frames']} unique frames -> "
        f"{arguments.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
