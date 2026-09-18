"""Regression coverage for count floors and scheduled-time pair evidence."""

from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.experiment import (  # noqa: E402
    MatingEvent,
    ScheduledPunishment,
    effective_min_valid_duration_seconds,
    mating_validity_failure,
)
from mating_detector_v7.monitor import V7MatingMonitor  # noqa: E402
from mating_detector_v7.tracking import EventState  # noqa: E402


@contextmanager
def patched_config(**overrides):
    previous = {name: getattr(config, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(config, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(config, name, value)


def ended_mating(duration_seconds: float, evidence_fraction: float = 0.9) -> MatingEvent:
    mating = MatingEvent(1, 100.0, datetime.now())
    mating.end_time_session = 100.0 + duration_seconds
    mating.duration_seconds = duration_seconds
    mating.pair_evidence_frames = 100
    mating.pair_evidence_present_frames = int(round(100 * evidence_fraction))
    return mating


def test_unstimulated_split_fragment_uses_240_second_floor():
    mating = ended_mating(178.0)

    with patched_config(STIMULATED_MIN_VALID_DURATION_SECONDS=120.0):
        assert effective_min_valid_duration_seconds(mating, 240.0) == 240.0
        assert mating_validity_failure(mating, 240.0, 0.70) == "below_min_duration"


def test_qualifying_during_mating_vibration_uses_120_second_floor():
    mating = ended_mating(190.0)
    mating.scheduled_punishments = [
        ScheduledPunishment(
            180.0,
            delivered=True,
            delivery_session_time=280.0,
            pre_stimulus_duration_seconds=180.0,
            pre_stimulus_pair_evidence_fraction=0.9,
            live_pair_evidence_at_delivery=True,
            stimulated_duration_floor_qualified=True,
        )
    ]

    with patched_config(STIMULATED_MIN_VALID_DURATION_SECONDS=120.0):
        assert effective_min_valid_duration_seconds(mating, 240.0) == 120.0
        assert mating_validity_failure(mating, 240.0, 0.70) is None


def test_early_or_post_mating_vibration_does_not_lower_floor():
    for punishment in (
        ScheduledPunishment(
            30.0,
            delivered=True,
            delivery_session_time=130.0,
            stimulated_duration_floor_qualified=False,
        ),
        ScheduledPunishment(
            30.0,
            delivered=True,
            delivery_session_time=330.0,
            schedule_basis="mating_end",
            stimulated_duration_floor_qualified=True,
        ),
    ):
        mating = ended_mating(190.0)
        mating.scheduled_punishments = [punishment]
        with patched_config(STIMULATED_MIN_VALID_DURATION_SECONDS=120.0):
            assert effective_min_valid_duration_seconds(mating, 240.0) == 240.0
            assert mating_validity_failure(mating, 240.0, 0.70) == "below_min_duration"


def test_delivery_records_the_pre_stimulus_validity_snapshot():
    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        STIMULUS_HARD_LOCK_ENABLED=False,
        POST_STIMULUS_CONTINUITY_SECONDS=0.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
        STIMULATED_MIN_VALID_DURATION_SECONDS=120.0,
    ):
        monitor = V7MatingMonitor(
            fly_length_pixels=30.0,
            pixels_per_mm=10.0,
            punishment_timepoints_minutes=[3.0],
            camera_fps=10,
            verify_enabled=False,
        )
        mating = MatingEvent(
            1,
            100.0,
            datetime.now(),
            scheduled_punishments=[ScheduledPunishment(180.0)],
            lineage_id=1,
        )
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 80
        tracker_event = SimpleNamespace(event_id="pair", state=EventState.CONFIRMED)
        monitor.current_mating = mating
        monitor._event_map = {"pair": mating}
        monitor.tracker.active_events = {"pair": tracker_event}
        monitor._event_has_live_pair_evidence = lambda _event: True

        assert monitor.mark_punishment_delivered(180.0, 280.0, 9.5) is True

    punishment = mating.scheduled_punishments[0]
    assert punishment.pre_stimulus_duration_seconds == 180.0
    assert punishment.pre_stimulus_pair_evidence_fraction == 0.8
    assert punishment.live_pair_evidence_at_delivery is True
    assert punishment.stimulated_duration_floor_qualified is True


def test_scheduled_output_uses_trailing_five_seconds_at_seventy_percent():
    with patched_config(
        STIMULUS_EVIDENCE_WINDOW_SECONDS=5.0,
        STIMULUS_EVIDENCE_MIN_FRACTION=0.70,
    ):
        monitor = V7MatingMonitor(
            fly_length_pixels=30.0,
            pixels_per_mm=10.0,
            punishment_timepoints_minutes=[3.0],
            camera_fps=10,
            verify_enabled=False,
        )
        mating = MatingEvent(1, 100.0, datetime.now())
        tracker_event = SimpleNamespace(event_id="pair", state=EventState.CONFIRMED)
        monitor.current_mating = mating
        monitor._event_map = {"pair": mating}
        monitor.tracker.active_events = {"pair": tracker_event}
        monitor._event_has_live_pair_evidence = lambda _event: True
        assert monitor._stimulus_evidence_window_frames == 50

        monitor._stimulus_evidence_windows["pair"] = deque(
            [True] * 34 + [False] * 15 + [True],
            maxlen=50,
        )
        assert monitor._current_mating_stimulus_evidence_failure() is None

        monitor._stimulus_evidence_windows["pair"] = deque(
            [True] * 33 + [False] * 16 + [True],
            maxlen=50,
        )
        assert "0.68 < 0.70" in monitor._current_mating_stimulus_evidence_failure()


def test_live_launcher_pins_the_new_policy_defaults():
    launcher = (Path(__file__).resolve().parents[2] / "run_main.sh").read_text()

    assert 'FLY_MATING_MIN_VALID_DURATION_S:-240' in launcher
    assert 'FLY_MATING_STIMULATED_MIN_VALID_DURATION_S:-120' in launcher
    assert "FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S=5" in launcher
    assert "FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION=0.70" in launcher
