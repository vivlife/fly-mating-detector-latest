"""Regression tests for the leakage-safe retraining-frame harvester."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import harvest_safe_retraining_frames as harvest


Cand = harvest.Cand


def test_loads_wide_ground_truth_and_ignores_incomplete_intervals(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "title,,,,\n"
        "video_filename,n_true,m1s,m1e,m2s,m2e\n"
        "mating101,2,00:20,10:20,20:00,n\n",
        encoding="utf-8",
    )

    records = harvest.load_ground_truth(ground_truth)

    assert records["mating101"].intervals == (
        harvest.MatingInterval(1, 20.0, 620.0),
    )
    assert records["mating101"].declared_count == 2
    assert not records["mating101"].ground_truth_complete
    assert not harvest.negative_sampling_allowed(records["mating101"])


def test_wide_ground_truth_honors_explicit_key_and_positive_only_flag(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,n_true,ground_truth_complete,m1s,m1e\n"
        "mating_safe,mating_safe_20260723_123456.mp4,1,0,00:20,10:20\n",
        encoding="utf-8",
    )

    records = harvest.load_ground_truth(ground_truth)

    assert list(records) == ["mating_safe"]
    assert records["mating_safe"].filename == "mating_safe_20260723_123456.mp4"
    assert records["mating_safe"].intervals == (
        harvest.MatingInterval(1, 20.0, 620.0),
    )
    assert not records["mating_safe"].ground_truth_complete
    assert not harvest.negative_sampling_allowed(records["mating_safe"])


def test_loads_long_ground_truth_and_keeps_zero_mating_controls(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,declared_true_count,ground_truth_complete,record_type,mating_number,start_s,end_s\n"
        "mating102,mating102_full.mp4,1,1,true_mating,1,30,300\n"
        "mating102,mating102_full.mp4,1,1,observed_stimulus,,,,\n"
        "control12,control12_full.mp4,0,1,observed_stimulus,,,,\n",
        encoding="utf-8",
    )

    records = harvest.load_ground_truth(ground_truth)

    assert records["mating102"].intervals == (
        harvest.MatingInterval(1, 30.0, 300.0),
    )
    assert records["control12"].intervals == ()
    assert records["mating102"].ground_truth_complete
    assert records["control12"].ground_truth_complete
    assert harvest.negative_sampling_allowed(records["control12"])


def test_boundary_buffer_trims_both_sides_and_protects_negative_sampling():
    intervals = (harvest.MatingInterval(1, 100.0, 200.0),)

    assert harvest.core_mating_indices(109.9, intervals, 10.0) == ()
    assert harvest.core_mating_indices(110.0, intervals, 10.0) == (1,)
    assert harvest.core_mating_indices(190.0, intervals, 10.0) == (1,)
    assert harvest.core_mating_indices(190.1, intervals, 10.0) == ()
    assert not harvest.outside_buffered_matings(90.0, intervals, 10.0)
    assert not harvest.outside_buffered_matings(210.0, intervals, 10.0)
    assert harvest.outside_buffered_matings(89.9, intervals, 10.0)
    assert harvest.outside_buffered_matings(210.1, intervals, 10.0)


def test_stimulus_windows_use_actual_delivery_and_duration():
    summary = {
        "matings": [
            {
                "punishments": [
                    {
                        "delivered": True,
                        "delivery_session_time_s": 517.25,
                        "stimulus_duration_s": 9.5,
                    },
                    {
                        "delivered": False,
                        "delivery_session_time_s": None,
                    },
                ]
            }
        ],
        "observed_stimuli": [
            {"applied": True, "time_s": 900.0, "duration_s": 5.0},
        ],
    }

    windows = harvest.stimulus_windows_from_summary(
        summary,
        default_duration_s=10.0,
        padding_s=1.0,
    )

    assert windows == [
        harvest.StimulusWindow(516.25, 527.75, "matings"),
        harvest.StimulusWindow(899.0, 906.0, "observed_stimuli"),
    ]
    assert harvest.time_in_windows(520.0, windows)
    assert not harvest.time_in_windows(528.0, windows)


def test_stimulus_windows_load_from_complete_long_csv(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,declared_true_count,ground_truth_complete,"
        "stimulus_log_complete,record_type,mating_number,start_s,end_s,"
        "observed_stimulus_s,stimulus_duration_s\n"
        "mating103,mating103_full.mp4,1,1,1,true_mating,1,30,900,,\n"
        "mating103,mating103_full.mp4,1,1,1,observed_stimulus,,,,00:08:37.25,9.5\n"
        "mating103,mating103_full.mp4,1,1,1,observed_stimulus,,,,900,5\n",
        encoding="utf-8",
    )

    windows, complete = harvest.stimulus_windows_from_ground_truth_csv(
        ground_truth,
        default_duration_s=10.0,
        padding_s=1.0,
    )

    assert complete == {"mating103"}
    assert windows["mating103"] == [
        harvest.StimulusWindow(516.25, 527.75, "ground_truth_csv"),
        harvest.StimulusWindow(899.0, 906.0, "ground_truth_csv"),
    ]


def test_stimulus_windows_load_from_compact_wide_csv(tmp_path):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        "video_key,video_filename,n_true,ground_truth_complete,"
        "stimulus_log_complete,observed_stimuli_s,stimulus_duration_s,m1s,m1e\n"
        "mating104,mating104_full.mp4,1,1,1,517.25;15:00,9.5,30,1200\n",
        encoding="utf-8",
    )

    windows, complete = harvest.stimulus_windows_from_ground_truth_csv(
        ground_truth,
        default_duration_s=10.0,
        padding_s=1.0,
    )

    assert complete == {"mating104"}
    assert windows["mating104"] == [
        harvest.StimulusWindow(516.25, 527.75, "ground_truth_csv"),
        harvest.StimulusWindow(899.0, 910.5, "ground_truth_csv"),
    ]


def test_stimulus_window_merge_deduplicates_csv_and_summary_sources():
    merged = harvest.merge_stimulus_windows(
        [harvest.StimulusWindow(517.25, 526.75, "ground_truth_csv")],
        [harvest.StimulusWindow(517.251, 526.751, "matings")],
    )

    assert merged == [
        harvest.StimulusWindow(
            517.25,
            526.751,
            "ground_truth_csv+matings",
        )
    ]


def test_packaged_seven_video_training_csv_is_safe_and_complete():
    csv_path = Path(__file__).with_name("satiety_training_seven.csv")

    records = harvest.load_ground_truth(csv_path)
    windows, complete_stimulus_logs = harvest.stimulus_windows_from_ground_truth_csv(
        csv_path,
        default_duration_s=10.0,
        padding_s=0.0,
    )

    assert set(records) == {
        "7_8min",
        "16_8min",
        "18_8min",
        "25_8min",
        "26_8min",
        "mating91",
        "mating93",
    }
    assert sum(len(record.intervals) for record in records.values()) == 38
    assert sum(len(video_windows) for video_windows in windows.values()) == 36
    assert complete_stimulus_logs == set(records)
    assert records["mating91"].declared_count == 5
    assert records["mating93"].declared_count == 5
    assert not records["mating91"].ground_truth_complete
    assert not records["mating93"].ground_truth_complete
    assert not harvest.negative_sampling_allowed(records["mating91"])
    assert not harvest.negative_sampling_allowed(records["mating93"])
    assert all(
        interval.end_s - interval.start_s == 170.0
        for key in ("mating91", "mating93")
        for interval in records[key].intervals
    )


def test_packaged_remaining_satiety_csv_is_safe_and_complete():
    csv_path = Path(__file__).with_name("satiety8_remaining.csv")

    records = harvest.load_ground_truth(csv_path)
    windows, complete_stimulus_logs = harvest.stimulus_windows_from_ground_truth_csv(
        csv_path,
        default_duration_s=10.0,
        padding_s=0.0,
    )

    assert len(records) == 18
    assert sum(len(record.intervals) for record in records.values()) == 102
    assert sum(len(video_windows) for video_windows in windows.values()) == 99
    assert complete_stimulus_logs == set(records)
    assert {
        key for key, record in records.items() if not record.ground_truth_complete
    } == {"8_8min", "9_8min", "17_8min", "20_8min"}
    assert {
        key for key, record in records.items() if not harvest.negative_sampling_allowed(record)
    } == {"8_8min", "9_8min", "17_8min", "20_8min"}
    assert set(records).isdisjoint(
        harvest.load_ground_truth(
            Path(__file__).with_name("satiety_training_seven.csv")
        )
    )


def _candidate(frame_index, time_s, confidence, feature_value):
    feature = np.array([feature_value, 1.0 - feature_value], dtype=np.float32)
    return Cand(frame_index, time_s, confidence, feature)


def test_choose_frames_keeps_categories_disjoint_and_limits_negatives():
    candidates = {
        1: [
            _candidate(10, 10.0, 0.00, 0.0),
            _candidate(20, 20.0, 0.10, 0.2),
            _candidate(30, 30.0, 0.90, 0.5),
            _candidate(40, 40.0, 0.80, 1.0),
        ]
    }
    negatives = [
        _candidate(100, 100.0, 0.95, 0.0),
        _candidate(110, 110.0, 0.90, 0.5),
        _candidate(120, 120.0, 0.85, 1.0),
    ]

    selected = harvest.choose_frames(
        candidates_by_mating=candidates,
        negative_candidates=negatives,
        hard_confidence=0.35,
        hard_per_mating=1,
        diverse_per_mating=2,
        negative_per_video=2,
        min_gap_s=7.0,
        interval_membership={candidate.frame_idx: (1,) for candidate in candidates[1]},
    )

    frame_ids = [item.candidate.frame_idx for item in selected]
    assert len(frame_ids) == len(set(frame_ids))
    assert sum(item.category == "positive_hard" for item in selected) == 1
    assert sum(item.category == "positive_diverse" for item in selected) == 2
    assert sum(item.category == "negative_review_only" for item in selected) == 2


def test_writer_creates_images_but_never_label_files(tmp_path):
    class FakeCapture:
        def __init__(self, _path):
            self.frame_index = 0

        def isOpened(self):
            return True

        def set(self, _property, value):
            self.frame_index = int(value)

        def read(self):
            return True, f"frame-{self.frame_index}".encode()

        def release(self):
            return None

    def fake_imwrite(path, frame):
        Path(path).write_bytes(frame)
        return True

    fake_cv2 = SimpleNamespace(
        VideoCapture=FakeCapture,
        CAP_PROP_POS_FRAMES=1,
        imwrite=fake_imwrite,
    )
    previous_cv2 = sys.modules.get("cv2")
    sys.modules["cv2"] = fake_cv2
    try:
        output = tmp_path / "harvest"
        output.mkdir()
        manifest_path = output / "manifest.csv"
        arguments = SimpleNamespace(out=output, boundary_buffer=10.0, min_gap=7.0)
        record = harvest.VideoGroundTruth(
            key="mating101",
            filename="mating101.mp4",
            intervals=(harvest.MatingInterval(1, 0.0, 100.0),),
        )
        selected = [
            harvest.SelectedFrame(
                "positive_hard",
                Cand(10, 10.0, 0.1, None),
                (1,),
            ),
            harvest.SelectedFrame(
                "negative_review_only",
                Cand(30, 30.0, 0.9, None),
                (),
            ),
        ]
        with manifest_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            harvest.write_selected_frames(
                video=tmp_path / "mating101.mp4",
                clip_output=output / "mating101",
                selected=selected,
                manifest_writer=writer,
                record=record,
                summary_path=None,
                arguments=arguments,
            )

        assert len(list(output.rglob("*.jpg"))) == 2
        assert list(output.rglob("*.txt")) == []
    finally:
        if previous_cv2 is None:
            del sys.modules["cv2"]
        else:
            sys.modules["cv2"] = previous_cv2
