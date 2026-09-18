#!/usr/bin/env python3
"""Remove notes from a segmented wide ground-truth CSV.

The source sheet may contain entries such as ``0:05:32 v1`` or
``1:05:05 (vib 10 min in)``. This script keeps the first timestamp, tracks the
most recent ``vN`` marker, and writes endpoints as ``vN@H:MM:SS``. The dual-model
harvester converts those local times using the real MP4 durations on the 5070.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Sequence


TIME_PATTERN = re.compile(r"(?<!\d)(\d+):([0-5]?\d):([0-5]?\d)(?!\d)")
SEGMENT_PATTERN = re.compile(r"\bv\s*(\d+)\b", re.IGNORECASE)
MATING_START_PATTERN = re.compile(r"m(\d+)s", re.IGNORECASE)


def normalize_time(match: re.Match[str]) -> str:
    """Format one matched H:MM:SS timestamp consistently."""

    hours, minutes, seconds = (int(value) for value in match.groups())
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def clean_endpoint(
    value: str,
    current_segment: int,
) -> tuple[str, int]:
    """Return a clean ``vN@time`` endpoint and the active segment number."""

    segment_match = SEGMENT_PATTERN.search(value)
    if segment_match is not None:
        current_segment = int(segment_match.group(1))
    time_match = TIME_PATTERN.search(value)
    if time_match is None:
        return "", current_segment
    return f"v{current_segment}@{normalize_time(time_match)}", current_segment


def normalize_rows(rows: Sequence[dict[str, str]]) -> tuple[list[dict[str, str]], dict]:
    """Strip note rows and retain complete mating endpoint pairs."""

    mating_indices = sorted(
        {
            int(match.group(1))
            for row in rows
            for name in row
            if (match := MATING_START_PATTERN.fullmatch(name))
        }
    )
    cleaned: list[dict[str, str]] = []
    skipped: list[str] = []
    incomplete: list[str] = []
    for row in rows:
        video_key = (row.get("video_filename") or row.get("video_key") or "").strip()
        usability = (row.get("usable until?") or "").strip().lower()
        if not re.fullmatch(r"\d+(?:_\d+)+", video_key) or usability == "x":
            if video_key:
                skipped.append(video_key)
            continue

        current_segment = 1
        endpoints: dict[int, tuple[str, str]] = {}
        saw_incomplete_pair = False
        for mating_index in mating_indices:
            start, current_segment = clean_endpoint(
                row.get(f"m{mating_index}s") or "",
                current_segment,
            )
            end, current_segment = clean_endpoint(
                row.get(f"m{mating_index}e") or "",
                current_segment,
            )
            if not start and not end:
                continue
            if not start or not end:
                saw_incomplete_pair = True
                continue
            endpoints[mating_index] = (start, end)

        if not endpoints:
            skipped.append(video_key)
            continue
        ground_truth_complete = usability == "all" and not saw_incomplete_pair
        if not ground_truth_complete:
            incomplete.append(video_key)
        output_row = {
            "video_key": video_key,
            "video_filename": video_key,
            "n_true": str(len(endpoints)),
            "ground_truth_complete": "1" if ground_truth_complete else "0",
            "timebase": "segment_local",
        }
        for mating_index in mating_indices:
            start, end = endpoints.get(mating_index, ("", ""))
            output_row[f"m{mating_index}s"] = start
            output_row[f"m{mating_index}e"] = end
        cleaned.append(output_row)
    return cleaned, {
        "rows_written": len(cleaned),
        "skipped_rows": skipped,
        "positive_only_rows": incomplete,
    }


def run(source: Path, destination: Path) -> dict:
    """Read the annotated CSV and write the simplified segment-aware CSV."""

    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if "video_filename" not in fieldnames:
        raise ValueError("Source CSV has no video_filename column")

    cleaned, summary = normalize_rows(rows)
    if not cleaned:
        raise ValueError("No usable ground-truth rows were found")
    mating_indices = sorted(
        {
            int(match.group(1))
            for row in rows
            for name in row
            if (match := MATING_START_PATTERN.fullmatch(name))
        }
    )
    output_fields = [
        "video_key",
        "video_filename",
        "n_true",
        "ground_truth_complete",
        "timebase",
    ]
    for mating_index in mating_indices:
        output_fields.extend((f"m{mating_index}s", f"m{mating_index}e"))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(cleaned)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the normalizer command line."""

    parser = argparse.ArgumentParser(
        description="Strip notes from segmented mating ground truth."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the normalizer and print an auditable summary."""

    arguments = build_parser().parse_args(argv)
    try:
        summary = run(arguments.source, arguments.destination)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {summary['rows_written']} rows to {arguments.destination}")
    print(f"Skipped rows: {summary['skipped_rows']}")
    print(f"Positive-only rows: {summary['positive_only_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
