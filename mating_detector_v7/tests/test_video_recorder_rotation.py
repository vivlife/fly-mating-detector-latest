"""Regression coverage for crash-bounded, numbered live video segments."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mating_detector_v7 import experiment
from mating_detector_v7.experiment import (
    RecordingInitError,
    RecordingSegmentError,
    VideoRecorder,
)


class FakeVideoWriter:
    """Small file-backed stand-in for OpenCV's writer."""

    def __init__(self, filepath, _fourcc, _fps, _frame_size, *, opens=True):
        self.filepath = Path(filepath)
        self.opened = opens
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if opens:
            self.filepath.write_bytes(b"header")

    def isOpened(self):
        return self.opened

    def write(self, _frame):
        with self.filepath.open("ab") as handle:
            handle.write(b"frame")

    def release(self):
        self.opened = False


def install_writer_factory(monkeypatch, *, fail_on_call=None):
    calls = []

    def factory(filepath, fourcc, fps, frame_size):
        calls.append(filepath)
        return FakeVideoWriter(
            filepath,
            fourcc,
            fps,
            frame_size,
            opens=len(calls) != fail_on_call,
        )

    monkeypatch.setattr(experiment.cv2, "VideoWriter", factory)
    return calls


def test_numbered_segments_rotate_without_resetting_total_frame_count(
    tmp_path,
    monkeypatch,
):
    calls = install_writer_factory(monkeypatch)
    recorder = VideoRecorder(
        str(tmp_path / "overnight.mp4"),
        fps=10,
        frame_size=(2, 2),
        segment_seconds=3.0,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    recorder.start()
    assert recorder.filepath.endswith("overnight_v1.mp4")
    assert recorder.write_frame(frame, 0.0) is False
    assert recorder.write_frame(frame, 2.9) is False
    assert recorder.write_frame(frame, 3.0) is True

    assert calls == [
        str(tmp_path / "overnight_v1.mp4"),
        str(tmp_path / "overnight_v2.mp4"),
    ]
    assert recorder.frame_count == 3
    assert recorder.segments[0]["status"] == "finalized"
    assert recorder.segments[0]["frames_written"] == 2
    assert recorder.segments[1]["status"] == "recording"
    assert recorder.segments[1]["frames_written"] == 1

    assert recorder.stop(4.0) is True
    assert [segment["status"] for segment in recorder.segment_manifest()] == [
        "finalized",
        "finalized",
    ]
    assert [segment["frames_written"] for segment in recorder.segments] == [2, 1]


def test_next_segment_open_failure_preserves_the_finalized_previous_file(
    tmp_path,
    monkeypatch,
):
    install_writer_factory(monkeypatch, fail_on_call=2)
    recorder = VideoRecorder(
        str(tmp_path / "overnight.mp4"),
        fps=10,
        frame_size=(2, 2),
        segment_seconds=3.0,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    recorder.start()
    recorder.write_frame(frame, 0.0)

    with pytest.raises(RecordingSegmentError):
        recorder.write_frame(frame, 3.0)

    first_segment = recorder.segments[0]
    assert first_segment["status"] == "finalized"
    assert first_segment["ok"] is True
    assert Path(first_segment["path"]).stat().st_size > 0
    assert recorder.segments[1]["status"] == "failed_to_open"
    assert recorder.stop(3.0) is False


def test_disk_reserve_refuses_to_start_before_creating_an_unsafe_session(
    tmp_path,
    monkeypatch,
):
    install_writer_factory(monkeypatch)
    monkeypatch.setattr(
        experiment.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=1 * 1024 ** 3),
    )
    recorder = VideoRecorder(
        str(tmp_path / "overnight.mp4"),
        frame_size=(2, 2),
        min_free_space_gb=5.0,
    )

    with pytest.raises(RecordingInitError, match="below the 5.00 GiB safety reserve"):
        recorder.start()

    assert recorder.segments == []


def test_zero_segment_interval_preserves_the_original_single_file_name(
    tmp_path,
    monkeypatch,
):
    calls = install_writer_factory(monkeypatch)
    filepath = str(tmp_path / "ordinary.mp4")
    recorder = VideoRecorder(
        filepath,
        frame_size=(2, 2),
        segment_seconds=0.0,
    )
    recorder.start()
    recorder.write_frame(np.zeros((2, 2, 3), dtype=np.uint8), 0.0)

    assert calls == [filepath]
    assert recorder.first_output_filepath() == filepath
    assert recorder.stop(1.0) is True


def test_every_mating_launcher_pins_manual_all_matings_and_three_hour_segments():
    launcher = (
        Path(__file__).resolve().parents[2]
        / "vibration_8min_into_every_mating.sh"
    ).read_text(encoding="utf-8")

    expected_settings = (
        "FLY_MATING_PROFILE_NAME=vibration_8min_into_every_mating",
        "FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=1",
        "FLY_MATING_STOP_AFTER_MATINGS=0",
        "FLY_MATING_DEFAULT_DURING_VIBRATION_MIN=8",
        "FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS=All",
        "FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS=0",
        "FLY_MATING_DEFAULT_OPTOGENETICS=0",
        "FLY_MATING_VIDEO_SEGMENT_S=10800",
        "FLY_MATING_VIDEO_MIN_FREE_GB=5",
    )
    for setting in expected_settings:
        assert setting in launcher
