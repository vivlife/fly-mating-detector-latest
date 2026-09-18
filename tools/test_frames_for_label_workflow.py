"""Tests for model-free coverage selection and final labeling-folder assembly."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import harvest_true_mating_coverage as coverage
import organize_frames_for_label as organize


TOOLS_DIR = Path(__file__).resolve().parent


def coverage_candidate(index: int) -> coverage.CoverageCandidate:
    """Build a spaced synthetic candidate across six mating intervals."""

    mating_index = index % 6 + 1
    feature = np.zeros(16, dtype=np.float32)
    feature[index % len(feature)] = 1.0
    return coverage.CoverageCandidate(
        segment_number=1,
        segment_path=Path("session_v1.mp4"),
        local_frame_index=index * 100,
        video_time_s=index * 10.0,
        session_time_s=index * 10.0,
        mating_indices=(mating_index,),
        feature=feature,
    )


def test_timed_diverse_selection_returns_75_spaced_frames_and_covers_every_mating():
    selections = coverage.select_timed_and_diverse(
        [coverage_candidate(index) for index in range(180)],
        target=75,
        minimum_gap_s=7.0,
    )

    assert len(selections) == 75
    assert {item.method for item in selections} == {
        "timed_midpoint",
        "timed_spread",
        "visual_diversity",
    }
    assert {
        mating_index
        for item in selections
        for mating_index in item.candidate.mating_indices
    } == {1, 2, 3, 4, 5, 6}
    times = [item.candidate.video_time_s for item in selections]
    assert all(second - first >= 7.0 for first, second in zip(times, times[1:]))


def _write_confidence_manifest(
    model_root: Path,
    model_name: str,
    rows: list[tuple[str, str, int, int, float, float]],
) -> None:
    """Write a minimal confidence manifest and its referenced JPEGs."""

    model_root.mkdir(parents=True)
    manifest = model_root / "harvest_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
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
        )
        for category, session, segment, frame, time_s, confidence_value in rows:
            relative = Path(category) / f"{model_name}_{frame}.jpg"
            image = model_root / relative
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"{model_name}-{frame}".encode())
            writer.writerow(
                [
                    model_name,
                    f"{model_name}.engine",
                    session,
                    session,
                    category,
                    "1" if category == "true_mating_low_confidence" else "",
                    segment,
                    f"{session}_v{segment}.mp4",
                    frame,
                    time_s,
                    time_s,
                    confidence_value,
                    "",
                    str(relative),
                    1,
                    1,
                ]
            )


def _write_coverage_manifest(root: Path, session: str) -> None:
    """Write one overlapping and one unique model-free coverage frame."""

    root.mkdir(parents=True)
    with (root / "coverage_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(coverage.MANIFEST_HEADER)
        for frame, time_s, method in (
            (100, 10.0, "timed_spread"),
            (400, 40.0, "visual_diversity"),
        ):
            relative = Path("frames") / f"coverage_{frame}.jpg"
            image = root / relative
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"coverage-{frame}".encode())
            writer.writerow(
                [
                    session,
                    session,
                    "1",
                    method,
                    1,
                    f"{session}_v1.mp4",
                    frame,
                    time_s,
                    time_s,
                    str(relative),
                    1,
                    1,
                ]
            )


def test_organizer_flattens_categories_names_frames_and_deduplicates(tmp_path):
    confidence_root = tmp_path / "confidence"
    session = "mating32v4_20260730_123456_32323242"
    rows_without = [
        ("true_mating_low_confidence", session, 1, 100, 10.0, 0.111),
        ("false_positive_post_mating_2min", session, 1, 200, 20.0, 0.811),
        ("false_positive_high_confidence", session, 1, 300, 30.0, 0.711),
    ]
    rows_newest = [
        ("true_mating_low_confidence", session, 1, 100, 10.0, 0.222),
    ]
    _write_confidence_manifest(confidence_root / "WITHOUT", "WITHOUT", rows_without)
    _write_confidence_manifest(confidence_root / "NEWEST", "NEWEST", rows_newest)
    coverage_root = tmp_path / "coverage"
    _write_coverage_manifest(coverage_root, session)
    output = tmp_path / "frames_for_label"

    result = organize.run(
        SimpleNamespace(
            confidence_root=[confidence_root],
            coverage_root=[coverage_root],
            out=output,
            force=False,
        )
    )

    assert result["counts"] == {
        "low_true": 1,
        "false_post": 1,
        "false_other": 1,
        "coverage": 1,
    }
    assert result["coverage_duplicates_skipped"] == 1
    low_name = next((output / organize.LOW_TRUE_DIR).iterdir()).name
    assert low_name.startswith("mating32v4__t0h00m10s000ms__low_conf_true")
    assert low_name.endswith("NEWEST-c0.222__WITHOUT-c0.111.jpg")
    post_name = next((output / organize.FALSE_POST_DIR).iterdir()).name
    assert "__fp_2min_after_end__" in post_name
    coverage_name = next((output / organize.COVERAGE_DIR).iterdir()).name
    assert "__diverse_true__" in coverage_name
    assert (output / "BUILD_COMPLETE.json").is_file()


def test_frames_for_label_launcher_hard_locks_twelve_train_and_six_holdouts():
    launcher = (TOOLS_DIR / "run_frames_for_label.cmd").read_text(encoding="utf-8")

    assert "mating61,mating67" in launcher
    assert "ov8_20260726_171141_289277" in launcher
    assert "37_8min,40_8min,41_8min" in launcher
    assert "mating89_training_scored.csv" in launcher
    assert "--frames-per-session 75" in launcher
    assert "30_sec_dual_model_harvest" in launcher
    assert "frames_for_label" in launcher


def test_mating89_package_path_cannot_end_with_a_windows_backslash():
    launcher = (TOOLS_DIR / "run_frames_for_label.cmd").read_text(encoding="utf-8")

    assert 'set "PACKAGE_DIR=%~dp0."' in launcher
    assert '"" "%PACKAGE_DIR%"' in launcher
    assert '"" "%~dp0"' not in launcher


def test_wsl_wrapper_invokes_unspaced_windows_batch_path_without_nested_quotes():
    wrapper = (TOOLS_DIR / "run_frames_for_label_in_tmux.sh").read_text(
        encoding="utf-8"
    )

    assert 'windows_script="$(wslpath -w "$script_dir/run_frames_for_label.cmd")"' in wrapper
    assert 'cmd.exe /d /c "$windows_script"' in wrapper
    assert "cmd.exe /d /s /c" not in wrapper


def test_windows_background_launcher_is_ssh_independent_and_duplicate_safe():
    launcher = (TOOLS_DIR / "start_frames_for_label_background.ps1").read_text(
        encoding="utf-8"
    )

    assert "Invoke-CimMethod -ClassName Win32_Process -MethodName Create" in launcher
    assert "run_frames_for_label[.]cmd" in launcher
    assert "harvest_dual_model_frames[.]py" in launcher
    assert "harvest_true_mating_coverage[.]py" in launcher
    assert "organize_frames_for_label[.]py" in launcher
    assert "frames_for_label_windows.log" in launcher
    assert "frames_for_label_windows_error.log" in launcher


def test_organizer_refuses_to_replace_an_unowned_folder(tmp_path):
    output = tmp_path / "frames_for_label"
    output.mkdir()
    (output / "human_file.txt").write_text("keep me", encoding="utf-8")

    try:
        organize.run(
            SimpleNamespace(
                confidence_root=[],
                coverage_root=[],
                out=output,
                force=True,
            )
        )
    except FileExistsError as exc:
        assert "not created by this organizer" in str(exc)
    else:
        raise AssertionError("The organizer replaced an unowned folder")

    assert (output / "human_file.txt").read_text(encoding="utf-8") == "keep me"
    assert not (output / organize.OWNERSHIP_MARKER).exists()
