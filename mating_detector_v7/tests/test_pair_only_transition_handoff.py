"""Regression coverage for the opt-in pair-only separate-pair handoff."""

from contextlib import contextmanager
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mating_detector_v7 import config
from mating_detector_v7.detection import FlyDetection, synthetic_pair_from_boxes
from mating_detector_v7.monitor import V7MatingMonitor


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


def settings(**overrides):
    values = {
        "PAIR_ONLY": True,
        "PAIR_ONLY_EXCLUSIVE_CONFIRMATION": True,
        "PAIR_ONLY_ACTIVE_REACQUIRE_FL": 3.0,
        "PAIR_ONLY_TRANSITION_HANDOFF": True,
        "PAIR_ONLY_TRANSITION_MIN_HOST_SECONDS": 1.0,
        "PAIR_ONLY_TRANSITION_HOST_ABSENCE_SECONDS": 0.2,
        "PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL": 8.0,
        "POST_STIMULUS_REACQUIRE_FL": 20.0,
        "POST_STIMULUS_CONTINUITY_SECONDS": 60.0,
        "PERSIST_WINDOW_SECONDS": 0.8,
        "PERSIST_MIN_SECONDS": 0.8,
        "PERSIST_GAP_SECONDS": 0.2,
        "PERSIST_FRACTION": 0.7,
        "END_GRACE_SECONDS": 0.4,
        "REJOIN_SECONDS": 1.8,
        "REJOIN_DISTANCE_FL": 2.5,
        "SAME_MATING_REACQUIRE_FL": 6.0,
        "POSITION_AWARE_REJOIN": True,
        "REQUIRE_COMOTION": False,
        "MATING_PAIR_CONF": 0.2,
        "MATING_PAIR_SUSTAIN_CONF": 0.2,
        "PAIR_COVERAGE_END": True,
        "PAIR_END_WINDOW_SECONDS": 5.0,
        "PAIR_END_FRACTION": 0.7,
        "NUM_FLIES": 0,
        "USE_BYTETRACK": True,
        "MIN_VALID_DURATION_SECONDS": 0.0,
        "MIN_VALID_PAIR_EVIDENCE_FRACTION": 0.0,
        "PUNISHMENT_OUTPUTS_ENABLED": False,
        "SUPPRESS_CONCURRENT_ONSET": True,
        "MERGE_OVERLAPPING": True,
        "MERGE_OVERLAPPING_FL": 8.0,
    }
    values.update(overrides)
    return values


def pair_box(center_x, track_id):
    return FlyDetection(
        bbox=(center_x - 22, 90, center_x + 22, 112),
        confidence=0.8,
        center=(center_x, 101),
        area=968.0,
        track_id=track_id,
    )


def feed(monitor, time_s, box=None):
    pairs = [] if box is None else [box]
    return monitor.update(
        synthetic_pair_from_boxes(pairs),
        (config.OUTPUT_SIZE, config.OUTPUT_SIZE),
        pairs,
        None,
        now=1000.0 + time_s,
    )


def build_confirmed_host(fps):
    monitor = V7MatingMonitor(
        30.0,
        10.0,
        [],
        camera_fps=fps,
        verify_enabled=False,
    )
    for frame_index in range(int(2.5 * fps)):
        feed(monitor, frame_index / fps, pair_box(100, 7))
    assert monitor.mating_counter == 1
    return monitor, monitor.current_mating


def test_persistent_separate_pair_supersedes_mature_absent_host_at_10_and_25_fps():
    for fps in (10, 25):
        with patched_config(**settings()):
            monitor, first_mating = build_confirmed_host(fps)
            for frame_index in range(int(1.2 * fps)):
                feed(
                    monitor,
                    2.5 + frame_index / fps,
                    pair_box(400, 8),
                )

            assert monitor.mating_counter == 2
            assert len(monitor.completed_matings) == 1
            assert monitor.completed_matings[0] is first_mating
            assert first_mating.end_method == "transition"
            assert first_mating.transition_successor_app_id == 2
            assert abs(first_mating.end_time_session - 2.5) <= 1.0 / fps
            assert abs(
                (first_mating.end_time_real - first_mating.start_time_real).total_seconds()
                - first_mating.duration_seconds
            ) < 1e-6
            assert monitor.current_mating is not first_mating
            assert monitor.current_mating.transition_from_app_id == 1
            assert list(monitor._event_map.values()) == [monitor.current_mating]
            monitor.finalize_all_active_matings(session_time=4.0, reason="end of clip")
            assert [mating.event_id for mating in monitor.completed_matings] == [1, 2]


def test_replacement_inside_same_mating_radius_remains_one_lineage():
    with patched_config(**settings()):
        monitor, first_mating = build_confirmed_host(10)
        for frame_index in range(35):
            feed(
                monitor,
                2.5 + frame_index / 10.0,
                pair_box(250, 8),
            )

        assert monitor.mating_counter == 1
        assert monitor.current_mating is first_mating
        assert first_mating.transition_successor_app_id is None
        assert len(first_mating.tracker_event_history) >= 2


def test_known_six_point_one_five_fl_handoff_remains_one_lineage():
    with patched_config(**settings()):
        monitor, first_mating = build_confirmed_host(10)
        for frame_index in range(35):
            feed(
                monitor,
                2.5 + frame_index / 10.0,
                pair_box(284.5, 8),
            )

        assert monitor.mating_counter == 1
        assert monitor.current_mating is first_mating
        assert first_mating.transition_successor_app_id is None


def test_post_stimulus_protection_blocks_transition_and_preserves_lineage():
    with patched_config(**settings()):
        monitor, first_mating = build_confirmed_host(10)
        monitor._arm_stimulus_hard_lock(
            first_mating,
            2.4,
            stimulus_duration_seconds=10.0,
            source="test vibration",
        )
        monitor._arm_post_stimulus_rejoin_protection(
            first_mating,
            2.4,
            source="test vibration",
        )
        for frame_index in range(35):
            feed(
                monitor,
                2.5 + frame_index / 10.0,
                pair_box(400, 8),
            )

        assert monitor.mating_counter == 1
        assert first_mating.transition_successor_app_id is None
        assert monitor.current_mating is first_mating


def test_brief_far_candidate_is_rejected_when_host_evidence_returns():
    with patched_config(**settings()):
        monitor, first_mating = build_confirmed_host(10)
        for frame_index in range(4):
            feed(
                monitor,
                2.5 + frame_index / 10.0,
                pair_box(400, 8),
            )
        for frame_index in range(12):
            feed(
                monitor,
                2.9 + frame_index / 10.0,
                pair_box(100, 7),
            )

        assert monitor.mating_counter == 1
        assert monitor.current_mating is first_mating
        assert not monitor._transition_candidate_hosts


def test_transition_handoff_is_off_by_default():
    with patched_config(**settings(PAIR_ONLY_TRANSITION_HANDOFF=False)):
        monitor, first_mating = build_confirmed_host(10)
        for frame_index in range(12):
            feed(
                monitor,
                2.5 + frame_index / 10.0,
                pair_box(400, 8),
            )

        assert monitor.mating_counter == 1
        assert not monitor.completed_matings
        assert monitor.current_mating is first_mating
