"""Regression tests for segmented dual-model frame harvesting."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import harvest_dual_model_frames as harvest
import harvest_safe_retraining_frames as safe
import normalize_segmented_ground_truth as normalize


TOOLS_DIR = Path(__file__).resolve().parent


def candidate(segment, frame, time_s, confidence, feature_value):
    """Build a small candidate without opening a real video."""

    return harvest.FrameCandidate(
        segment_number=segment,
        segment_path=Path(f"session_v{segment}.mp4"),
        local_frame_index=frame,
        t_sec=time_s,
        session_time_s=time_s,
        conf=confidence,
        feat=np.array([feature_value, 1.0 - feature_value], dtype=np.float32),
        best_box_xyxy=None,
    )


def selection_arguments(**overrides):
    """Return the selection defaults used by the Windows launcher."""

    values = {
        "low_true_per_mating": 2,
        "high_false_per_session": 2,
        "post_end_per_mating": 2,
        "min_gap": 7.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_clean_session_stem_removes_segment_and_copy_suffixes():
    assert harvest.clean_session_stem("30_38_20260729_200153_212603_v1") == (
        "30_38_20260729_200153_212603"
    )
    assert harvest.clean_session_stem(
        "30_38_20260729_200153_212603_v1 (copy)"
    ) == "30_38_20260729_200153_212603"


def test_later_satiety_batch_uses_exact_sessions_and_safe_completeness():
    ground_truth_path = TOOLS_DIR / "satiety8_later_scored.csv"
    records = harvest.load_ground_truth_source(ground_truth_path)
    csv_stimulus_windows, complete_stimulus_logs = (
        safe.stimulus_windows_from_ground_truth_csv(
            ground_truth_path,
            default_duration_s=10.0,
            padding_s=5.0,
        )
    )

    assert set(records) == {
        "28_8min",
        "29_8min",
        "30_8min",
        "32_8min",
        "33_8min",
        "34_8min",
        "35_8min",
        "37_8min",
        "40_8min",
        "41_8min",
    }
    assert records["28_8min"].filename == (
        "28_8min_20260721_184502_243803.mp4"
    )
    assert len(records["28_8min"].intervals) == 4
    assert not records["28_8min"].ground_truth_complete
    assert records["29_8min"].filename == (
        "29_8min_20260721_184111_656249.mp4"
    )
    assert records["30_8min"].filename == (
        "30_8min_20260721_183743_769784.mp4"
    )
    assert records["40_8min"].declared_count == 5
    assert len(records["40_8min"].intervals) == 5
    assert records["40_8min"].ground_truth_complete
    assert all(
        record.ground_truth_complete
        for key, record in records.items()
        if key != "28_8min"
    )
    assert csv_stimulus_windows == {}
    assert complete_stimulus_logs == set(records)


def test_mating89_csv_is_positive_only_with_complete_physical_stimulus_log():
    ground_truth_path = TOOLS_DIR / "mating89_training_scored.csv"
    records = harvest.load_ground_truth_source(ground_truth_path)
    stimulus_windows, complete_logs = safe.stimulus_windows_from_ground_truth_csv(
        ground_truth_path,
        default_duration_s=10.0,
        padding_s=5.0,
    )

    record = records["mating89"]
    assert record.filename == "mating89_20260720_150730_151663.mp4"
    assert record.declared_count == 6
    assert len(record.intervals) == 5
    assert not record.ground_truth_complete
    assert len(stimulus_windows["mating89"]) == 6
    assert complete_logs == {"mating89"}


def test_summaryless_single_video_requires_complete_csv_stimulus_log(
    tmp_path,
):
    record = safe.VideoGroundTruth(
        key="mating89",
        filename="mating89.mp4",
        intervals=(safe.MatingInterval(1, 10.0, 20.0),),
        declared_count=1,
        ground_truth_complete=True,
    )
    arguments = SimpleNamespace(
        stimulus_default_duration=10.0,
        stimulus_padding=5.0,
    )

    with pytest.raises(ValueError, match="No .*summary.json matches"):
        harvest.build_session_inputs(
            {"mating89": record},
            {},
            tmp_path,
            {},
            set(),
            arguments,
            set(),
        )


def test_summaryless_single_video_uses_encoded_time_and_csv_stimuli(
    tmp_path,
    monkeypatch,
):
    record = safe.VideoGroundTruth(
        key="mating89",
        filename="mating89.mp4",
        intervals=(safe.MatingInterval(1, 10.0, 20.0),),
        declared_count=1,
        ground_truth_complete=True,
    )
    video = tmp_path / "mating89_20260720_150730_151663.mp4"
    video.touch()
    segment = harvest.SegmentSpec(
        number=1,
        path=video,
        start_session_s=0.0,
        end_session_s=100.0,
        reported_frames=0,
        fps=10.0,
        frame_count=1000,
        video_start_s=0.0,
        video_end_s=100.0,
    )
    monkeypatch.setattr(
        harvest,
        "resolve_summaryless_single_video",
        lambda video_dir, source_record: (video.stem, (segment,)),
    )
    arguments = SimpleNamespace(
        stimulus_default_duration=10.0,
        stimulus_padding=5.0,
    )
    stimulus = safe.StimulusWindow(12.0, 27.0, "ground_truth_csv")

    sessions, held_out = harvest.build_session_inputs(
        {"mating89": record},
        {},
        tmp_path,
        {"mating89": [stimulus]},
        {"mating89"},
        arguments,
        set(),
    )

    assert held_out == {}
    assert len(sessions) == 1
    assert sessions[0].session_key == video.stem
    assert sessions[0].summary_path is None
    assert sessions[0].segments == (segment,)
    assert sessions[0].stimulus_windows_video_s == (stimulus,)


def test_segment_local_csv_materializes_across_video_chunks(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,n_true,ground_truth_complete,timebase,"
        "m1s,m1e,m2s,m2e\n"
        "30_2,30_2,2,1,segment_local,"
        "v1@00:00:10,v1@00:00:20,v1@00:01:30,v2@00:00:10\n",
        encoding="utf-8",
    )
    source = harvest.load_ground_truth_source(ground_truth)["30_2"]
    segments = (
        harvest.SegmentSpec(
            number=1,
            path=Path("v1.mp4"),
            start_session_s=0,
            end_session_s=100,
            reported_frames=1000,
            fps=10,
            frame_count=1000,
            video_start_s=0,
            video_end_s=100,
        ),
        harvest.SegmentSpec(
            number=2,
            path=Path("v2.mp4"),
            start_session_s=100,
            end_session_s=200,
            reported_frames=1000,
            fps=10,
            frame_count=1000,
            video_start_s=100,
            video_end_s=200,
        ),
    )

    materialized, omitted = harvest.materialize_ground_truth(source, segments)

    assert materialized.intervals == (
        safe.MatingInterval(1, 10.0, 20.0),
        safe.MatingInterval(2, 90.0, 110.0),
    )
    assert materialized.ground_truth_complete
    assert omitted == ()


def test_segment_local_interval_in_missing_video_is_omitted_safely(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,n_true,ground_truth_complete,timebase,m1s,m1e\n"
        "30_4,30_4,1,1,segment_local,v1@00:01:30,v3@00:00:10\n",
        encoding="utf-8",
    )
    source = harvest.load_ground_truth_source(ground_truth)["30_4"]
    available_segment = harvest.SegmentSpec(
        number=1,
        path=Path("v1.mp4"),
        start_session_s=0,
        end_session_s=100,
        reported_frames=1000,
        fps=10,
        frame_count=1000,
        video_start_s=0,
        video_end_s=100,
    )

    materialized, omitted = harvest.materialize_ground_truth(
        source,
        [available_segment],
    )

    assert materialized.intervals == ()
    assert not materialized.ground_truth_complete
    assert omitted == (1,)


def test_missing_unfinished_trailing_segment_is_recorded_not_rejected(
    tmp_path,
    monkeypatch,
):
    summary = {
        "video_segments": [
            {
                "segment": 1,
                "path": "session_v1.mp4",
                "start_session_s": 0.0,
                "end_session_s": 10800.0,
                "frames_written": 108000,
            },
            {
                "segment": 2,
                "path": "session_v2.mp4",
                "start_session_s": 10800.0,
                "end_session_s": None,
                "frames_written": 1234,
                "status": "recording",
            },
        ]
    }
    first_segment = tmp_path / "session_v1.mp4"
    first_segment.touch()

    def resolve(video_dir, session_key, segment_number, summary_path_value):
        if segment_number == 1:
            return first_segment
        raise FileNotFoundError(summary_path_value)

    monkeypatch.setattr(harvest, "_resolve_segment_file", resolve)

    resolution = harvest.resolve_session_segments(tmp_path, "session", summary)

    assert [segment.number for segment in resolution.segments] == [1]
    assert resolution.missing_segment_names == ("session_v2.mp4",)


def test_normalizer_strips_notes_and_carries_segment_markers():
    rows = [
        {
            "video_filename": "30_2",
            "usable until?": "all",
            "m1s": "0:05:32 v1",
            "m1e": "0:19:02",
            "m2s": "1:56:34 v2",
            "m2e": "2:08:56 (vib 10 min in)",
        },
        {
            "video_filename": "30_19",
            "usable until?": "x",
            "m1s": "",
            "m1e": "",
            "m2s": "",
            "m2e": "",
        },
    ]

    cleaned, summary = normalize.normalize_rows(rows)

    assert cleaned == [
        {
            "video_key": "30_2",
            "video_filename": "30_2",
            "n_true": "2",
            "ground_truth_complete": "1",
            "timebase": "segment_local",
            "m1s": "v1@00:05:32",
            "m1e": "v1@00:19:02",
            "m2s": "v2@01:56:34",
            "m2e": "v2@02:08:56",
        }
    ]
    assert summary["skipped_rows"] == ["30_19"]
    assert summary["positive_only_rows"] == []


def test_summary_resolution_rejects_ambiguous_short_keys(tmp_path):
    summaries = {}
    for stem in ("30_35_20260729_193825_138017", "30_35_20260729_193936_226499"):
        path = tmp_path / f"{stem}_summary.json"
        path.write_text("{}", encoding="utf-8")
        summaries[stem] = path
    record = safe.VideoGroundTruth("30_35", "30_35", (), 0, True)

    try:
        harvest.resolve_summary_path(record, summaries)
    except ValueError as exc:
        assert "ambiguous" in str(exc)
        assert "full session stem" in str(exc)
    else:
        raise AssertionError("Ambiguous ground truth must not pick one recording silently")


def test_segment_summary_ignores_finder_copy_and_uses_exact_video(tmp_path):
    session_key = "30_38_20260729_200153_212603"
    original = tmp_path / f"{session_key}_v1.mp4"
    copied = tmp_path / f"{session_key}_v1 (copy).mp4"
    original.write_bytes(b"original")
    copied.write_bytes(b"copy")
    summary = {
        "video_segments": [
            {
                "segment": 1,
                "path": f"/jetson/{original.name}",
                "start_session_s": 0,
                "end_session_s": 100,
                "frames_written": 1000,
                "ok": True,
            }
        ]
    }

    segments = harvest.segment_specs_from_summary(tmp_path, session_key, summary)

    assert len(segments) == 1
    assert segments[0].path == original


def test_legacy_single_video_summary_uses_artifact_timeline(tmp_path):
    session_key = "28_8min_20260721_184502_243803"
    video = tmp_path / f"{session_key}.mp4"
    video.write_bytes(b"legacy recording")
    summary = {
        "artifacts": {"video": f"/jetson/recordings/{video.name}"},
        "session_elapsed_s": 26636.9,
        "video_frames_written": 265063,
        "fps": 10.0,
    }

    resolution = harvest.resolve_session_segments(tmp_path, session_key, summary)

    assert resolution.missing_segment_names == ()
    assert resolution.ignored_after_gap_names == ()
    assert len(resolution.segments) == 1
    segment = resolution.segments[0]
    assert segment.number == 1
    assert segment.path == video
    assert segment.start_session_s == 0.0
    assert segment.end_session_s == 26636.9
    assert segment.reported_frames == 265063


def test_missing_trailing_segments_use_only_available_prefix(tmp_path):
    session_key = "session_partial"
    first = tmp_path / f"{session_key}_v1.mp4"
    first.write_bytes(b"first")
    summary = {
        "video_segments": [
            {
                "segment": 1,
                "path": f"/jetson/{first.name}",
                "start_session_s": 0,
                "end_session_s": 100,
                "frames_written": 1000,
                "ok": True,
            },
            {
                "segment": 2,
                "path": f"/jetson/{session_key}_v2.mp4",
                "start_session_s": 100,
                "end_session_s": 200,
                "frames_written": 1000,
                "ok": True,
            },
        ]
    }

    resolution = harvest.resolve_session_segments(tmp_path, session_key, summary)

    assert [segment.path for segment in resolution.segments] == [first]
    assert resolution.missing_segment_names == (f"{session_key}_v2.mp4",)
    assert resolution.ignored_after_gap_names == ()


def test_segment_after_missing_middle_chunk_is_ignored(tmp_path):
    session_key = "session_gap"
    first = tmp_path / f"{session_key}_v1.mp4"
    third = tmp_path / f"{session_key}_v3.mp4"
    first.write_bytes(b"first")
    third.write_bytes(b"third")
    summary = {
        "video_segments": [
            {
                "segment": number,
                "path": f"/jetson/{session_key}_v{number}.mp4",
                "start_session_s": (number - 1) * 100,
                "end_session_s": number * 100,
                "frames_written": 1000,
                "ok": True,
            }
            for number in (1, 2, 3)
        ]
    }

    resolution = harvest.resolve_session_segments(tmp_path, session_key, summary)

    assert [segment.number for segment in resolution.segments] == [1]
    assert resolution.missing_segment_names == (f"{session_key}_v2.mp4",)
    assert resolution.ignored_after_gap_names == (f"{session_key}_v3.mp4",)


def test_segment_time_mapping_accounts_for_wall_clock_drift():
    segment = harvest.SegmentSpec(
        number=1,
        path=Path("video.mp4"),
        start_session_s=100.0,
        end_session_s=200.0,
        reported_frames=990,
        fps=10.0,
        frame_count=990,
        video_start_s=0.0,
        video_end_s=99.0,
    )

    assert segment.frame_video_time(495) == 49.5
    assert segment.frame_session_time(495) == 150.0
    assert segment.session_to_video_time(150.0) == 49.5


def test_summary_stimulus_is_converted_to_encoded_video_time():
    segment = harvest.SegmentSpec(
        number=1,
        path=Path("video.mp4"),
        start_session_s=0.0,
        end_session_s=100.0,
        reported_frames=990,
        fps=10.0,
        frame_count=990,
        video_start_s=0.0,
        video_end_s=99.0,
    )

    converted = harvest.convert_session_windows_to_video(
        [safe.StimulusWindow(50.0, 60.0, "matings")],
        [segment],
    )

    assert converted == [
        safe.StimulusWindow(
            49.5,
            59.4,
            "matings:summary_session_to_video",
        )
    ]


def test_stimuli_after_missing_trailing_media_are_dropped():
    segment = harvest.SegmentSpec(
        number=1,
        path=Path("video.mp4"),
        start_session_s=0.0,
        end_session_s=100.0,
        reported_frames=1000,
        fps=10.0,
        frame_count=1000,
        video_start_s=0.0,
        video_end_s=100.0,
    )

    clipped = harvest.clip_session_windows_to_segments(
        [
            safe.StimulusWindow(50.0, 60.0, "available"),
            safe.StimulusWindow(150.0, 160.0, "missing_video"),
        ],
        [segment],
    )

    assert clipped == [safe.StimulusWindow(50.0, 60.0, "available")]


def test_post_mating_window_stops_before_next_ground_truth_mating():
    intervals = (
        safe.MatingInterval(1, 100.0, 300.0),
        safe.MatingInterval(2, 390.0, 700.0),
    )

    windows = harvest.build_post_mating_windows(
        intervals,
        boundary_buffer_s=10.0,
        post_end_window_s=120.0,
    )

    assert windows == (
        harvest.PostMatingWindow(1, 310.0, 380.0),
        harvest.PostMatingWindow(2, 710.0, 820.0),
    )
    assert harvest.post_mating_membership(379.0, windows) == (1,)
    assert harvest.post_mating_membership(381.0, windows) == ()


def test_scan_end_keeps_post_window_only_for_complete_ground_truth():
    complete = safe.VideoGroundTruth(
        "complete",
        "complete",
        (safe.MatingInterval(1, 100.0, 300.0),),
        1,
        True,
    )
    positive_only = safe.VideoGroundTruth(
        "partial",
        "partial",
        (safe.MatingInterval(1, 100.0, 300.0),),
        1,
        False,
    )

    assert harvest.ground_truth_scan_end_s(complete, 120.0) == (
        420.0,
        "last_ground_truth_end_plus_post_window",
    )
    assert harvest.ground_truth_scan_end_s(positive_only, 120.0) == (
        300.0,
        "last_ground_truth_end_positive_only",
    )
    unavailable = safe.VideoGroundTruth(
        "unavailable",
        "unavailable",
        (),
        1,
        False,
    )
    assert harvest.ground_truth_scan_end_s(unavailable, 120.0) == (
        0.0,
        "no_available_ground_truth_intervals",
    )


def test_selection_uses_ten_style_per_mating_caps_and_keeps_categories_disjoint():
    true_candidates = {
        1: [
            candidate(1, 10, 10.0, 0.05, 0.1),
            candidate(1, 20, 20.0, 0.10, 0.2),
            candidate(1, 30, 30.0, 0.90, 0.3),
        ]
    }
    general_false = [
        candidate(1, 100, 100.0, 0.99, 0.1),
        candidate(1, 110, 110.0, 0.98, 0.2),
        candidate(1, 120, 120.0, 0.97, 0.3),
    ]
    post_false = {
        1: [
            candidate(1, 200, 200.0, 0.95, 0.1),
            candidate(1, 210, 210.0, 0.94, 0.2),
            candidate(1, 220, 220.0, 0.93, 0.3),
        ]
    }

    selected = harvest.select_candidates(
        true_candidates,
        general_false,
        post_false,
        selection_arguments(),
    )

    counts = {
        category: sum(item.category == category for item in selected)
        for category in harvest.CATEGORIES
    }
    identities = [item.candidate.identity for item in selected]
    assert counts == {
        harvest.TRUE_LOW: 2,
        harvest.FALSE_HIGH: 2,
        harvest.FALSE_POST_END: 2,
    }
    assert len(identities) == len(set(identities))
    assert min(
        item.candidate.conf
        for item in selected
        if item.category == harvest.TRUE_LOW
    ) == 0.05
    assert max(
        item.candidate.conf
        for item in selected
        if item.category == harvest.FALSE_HIGH
    ) == 0.99


def test_scan_session_uses_ground_truth_post_end_and_stimulus_windows(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "session_v1.mp4"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 32),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV cannot create an MP4 in this environment")
    for frame_number in range(300):
        writer.write(np.full((32, 32, 3), frame_number % 255, dtype=np.uint8))
    writer.release()

    segment = harvest.SegmentSpec(
        number=1,
        path=video,
        start_session_s=0.0,
        end_session_s=30.0,
        reported_frames=300,
        fps=10.0,
        frame_count=300,
        video_start_s=0.0,
        video_end_s=30.0,
    )
    record = safe.VideoGroundTruth(
        key="session",
        filename="session",
        intervals=(safe.MatingInterval(1, 5.0, 10.0),),
        declared_count=1,
        ground_truth_complete=True,
    )
    inputs = harvest.SessionInputs(
        session_key="session",
        record=record,
        summary_path=tmp_path / "session_summary.json",
        summary={},
        segments=(segment,),
        stimulus_windows_video_s=(safe.StimulusWindow(7.0, 8.0, "test"),),
    )

    class FakeBoxes:
        conf = np.array([0.9], dtype=np.float32)
        xyxy = np.array([[1.0, 1.0, 20.0, 20.0]], dtype=np.float32)

        def __len__(self):
            return 1

    class FakeResult:
        boxes = FakeBoxes()

    class FakeModel:
        def predict(self, _frame, **_kwargs):
            return [FakeResult()]

    arguments = SimpleNamespace(
        sample_every=1.0,
        boundary_buffer=1.0,
        post_end_window=10.0,
        false_positive_min_conf=0.12,
        detect_floor=0.01,
        imgsz=640,
        device="0",
    )

    true_candidates, general_false, post_false, stats = harvest.scan_session(
        inputs,
        FakeModel(),
        arguments,
    )

    assert len(true_candidates[1]) == 2
    assert len(post_false[1]) == 9
    assert len(general_false) == 4
    assert stats["sampled_frames"] == 21
    assert stats["inferred_frames"] == 15
    assert stats["stimulus_excluded_samples"] == 2
    assert stats["boundary_excluded_samples"] == 4
    assert stats["processed_through_video_s"] == 20.0
    assert stats["unscanned_tail_s"] == 10.0


def test_post_mating_candidates_are_ten_per_true_mating_by_default():
    parser = harvest.build_parser()

    arguments = parser.parse_args(
        [
            "--gt",
            "ground_truth.csv",
            "--video-dir",
            "videos",
            "--model",
            "WITHOUT=without.engine",
            "--model",
            "NEWEST=newest.engine",
            "--out",
            "output",
        ]
    )

    assert arguments.post_end_per_mating == 10
    assert arguments.post_end_window == 120.0
    assert arguments.min_gap == 7.0
    assert arguments.stimulus_padding == 5.0


def test_combined_manifest_reports_exact_dual_model_overlap(tmp_path):
    model_specs = [
        harvest.ModelSpec("WITHOUT", Path("without.engine")),
        harvest.ModelSpec("NEWEST", Path("newest.engine")),
    ]
    for model_spec in model_specs:
        model_root = tmp_path / model_spec.name
        model_root.mkdir()
        manifest = model_root / "harvest_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = __import__("csv").DictWriter(
                handle,
                fieldnames=harvest.MANIFEST_HEADER,
            )
            writer.writeheader()
            row = {name: "" for name in harvest.MANIFEST_HEADER}
            row.update(
                {
                    "model_name": model_spec.name,
                    "session_key": "session_a",
                    "segment_number": "1",
                    "local_frame_index": "100",
                    "video_time_s": "10.000",
                    "model_confidence": "0.500",
                    "category": harvest.TRUE_LOW,
                    "relative_path": f"{harvest.TRUE_LOW}/frame.jpg",
                }
            )
            writer.writerow(row)

    summary = harvest.write_combined_manifests(tmp_path, model_specs)

    assert summary["unique_physical_frames"] == 1
    assert summary["selected_by_multiple_models"] == 1
    overlap = (tmp_path / "dual_model_overlap.csv").read_text(encoding="utf-8")
    assert "WITHOUT;NEWEST" in overlap


def test_resume_config_records_model_size_and_mtime(tmp_path):
    model_path = tmp_path / "model.engine"
    model_path.write_bytes(b"engine")
    model = harvest.ModelSpec("MODEL", model_path)

    fingerprint = harvest._model_fingerprint(model)

    assert fingerprint["name"] == "MODEL"
    assert fingerprint["bytes"] == 6
    assert fingerprint["modified_ns"] > 0


def test_dual_model_launcher_double_click_uses_exact_downloads_layout():
    launcher = Path(__file__).with_name(
        "run_dual_model_overnight_harvest.cmd"
    )
    text = launcher.read_text(encoding="utf-8")

    assert (
        r'set "MEDIA_DIR=%DOWNLOADS%\Vib 30 sec after each mate + vib 8 min into 6th mate"'
        in text
    )
    assert r'set "GROUND_TRUTH=%MEDIA_DIR%\30_sec_ground_truth.csv"' in text
    assert r'set "OUT_DIR=%DOWNLOADS%\30_sec_dual_model_harvest"' in text
    assert (
        r'set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"'
        in text
    )
    assert (
        r'set "NEWEST_MODEL=%DOWNLOADS%\mating_train_v1\finetune_updated\weights\best_fp32.engine"'
        in text
    )
    assert 'if "%~1"=="" goto :standard_run' in text
    assert r'anaconda\envs\pytorch_env\python.exe' in text
    assert r'"%PYTHON_BIN%" -u "%SCRIPT%" ^' in text
    assert 'Press any key to close this window.' in text


def test_short_30_second_launcher_delegates_to_double_click_mode():
    launcher = Path(__file__).with_name("run_30_sec_folder_harvest.cmd")
    text = launcher.read_text(encoding="utf-8")

    assert r'set "RUNNER=%~dp0run_dual_model_overnight_harvest.cmd"' in text
    assert r'set "DUAL_HARVEST_HOLDOUTS=%~1"' in text
    assert r'call "%RUNNER%"' in text


def test_later_satiety_launcher_uses_nested_media_folder_and_allows_no_pause():
    launcher = Path(__file__).with_name(
        "run_satiety8_later_dual_harvest.cmd"
    )
    text = launcher.read_text(encoding="utf-8")

    assert (
        r'set "MEDIA_DIR=%DOWNLOADS%\aviv_mating_stuff\Vibration 8 min into every mating"'
        in text
    )
    assert (
        'if not defined DUAL_HARVEST_PAUSE set "DUAL_HARVEST_PAUSE=1"'
        in text
    )


def test_later_satiety_wsl_wrapper_disables_pause_and_writes_log():
    wrapper = Path(__file__).with_name("run_satiety8_later_in_tmux.sh")
    text = wrapper.read_text(encoding="utf-8")

    assert 'windows_script_dir="$(wslpath -w "$script_dir")"' in text
    assert "set DUAL_HARVEST_PAUSE=0&& call" in text
    assert 'log_path="$script_dir/satiety8_later_harvest.log"' in text
    assert "exit_code=${PIPESTATUS[0]}" in text


def test_recent_three_min_batch_uses_four_complete_unharvested_sessions():
    ground_truth_path = TOOLS_DIR / "recent_three_min_scored.csv"
    records = harvest.load_ground_truth_source(ground_truth_path)
    _, complete_stimulus_logs = safe.stimulus_windows_from_ground_truth_csv(
        ground_truth_path,
        default_duration_s=10.0,
        padding_s=5.0,
    )

    assert set(records) == {"mating53", "mating60", "mating61", "mating67"}
    assert all(len(record.intervals) == 6 for record in records.values())
    assert all(record.ground_truth_complete for record in records.values())
    assert complete_stimulus_logs == set(records)
    assert records["mating67"].intervals[-1].end_s == pytest.approx(35583.0)


def test_recent_every_other_batch_preserves_segment_local_ground_truth():
    ground_truth_path = TOOLS_DIR / "recent_every_other_scored.csv"
    records = harvest.load_ground_truth_source(ground_truth_path)

    assert set(records) == {
        "ov1_20260726_165451_799285",
        "ov4_20260726_170200_375855",
        "ov8_20260726_171141_289277",
    }
    assert len(records["ov1_20260726_165451_799285"].intervals) == 9
    assert len(records["ov4_20260726_170200_375855"].intervals) == 14
    assert len(records["ov8_20260726_171141_289277"].intervals) == 15
    assert records["ov1_20260726_165451_799285"].ground_truth_complete
    assert not records["ov4_20260726_170200_375855"].ground_truth_complete
    assert records["ov8_20260726_171141_289277"].ground_truth_complete
    assert records["ov1_20260726_165451_799285"].intervals[7].end.segment_number == 5


def test_recent_novel_launcher_runs_all_three_nested_download_batches():
    launcher = Path(__file__).with_name("run_recent_novel_harvest.cmd")
    text = launcher.read_text(encoding="utf-8")

    assert "recent_three_min_scored.csv" in text
    assert "recent_every_other_scored.csv" in text
    assert "satiety8_later_scored.csv" in text
    assert r"%DOWNLOADS%\aviv_mating_stuff\Vib 3 min into each mating" in text
    assert (
        r"%DOWNLOADS%\aviv_mating_stuff\Vibration every other mating overnight"
        in text
    )
    assert r"%DOWNLOADS%\aviv_mating_stuff\Vibration 8 min into every mating" in text
    assert 'set "DUAL_HARVEST_PAUSE=0"' in text


def test_recent_novel_wsl_wrapper_runs_combined_launcher_and_logs_output():
    wrapper = Path(__file__).with_name("run_recent_novel_in_tmux.sh")
    text = wrapper.read_text(encoding="utf-8")

    assert 'windows_script_dir="$(wslpath -w "$script_dir")"' in text
    assert "run_recent_novel_harvest.cmd" in text
    assert 'log_path="$script_dir/recent_novel_harvest.log"' in text
    assert "exit_code=${PIPESTATUS[0]}" in text
