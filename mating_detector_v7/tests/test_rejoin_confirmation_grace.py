"""Regression coverage for rejoin candidates that confirm after the rejoin deadline."""

import datetime
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = ModuleType("cv2")

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.detection import FlyDetection, synthetic_pair_from_boxes  # noqa: E402
from mating_detector_v7.experiment import MatingEvent  # noqa: E402
from mating_detector_v7.monitor import V7MatingMonitor  # noqa: E402
from mating_detector_v7.tracking import EventState  # noqa: E402


class PersistenceGate:
    def __init__(self):
        self.persistent = False

    def is_persistent(self, _event_id):
        return self.persistent


def bare_monitor():
    monitor = object.__new__(V7MatingMonitor)
    gate = PersistenceGate()
    state = dict(
        fly_length=30.0,
        _pending_end={},
        _pending_ids=set(),
        _event_map={},
        _event_order=[],
        _separation_seen={},
        _post_stimulus_rejoin_until={},
        _movement_bins={},
        _bin_distance_px={},
        _bin_start_session_time={},
        _last_positions={},
        _mating_blob_anchor={},
        _finalized_event_ids=set(),
        _rejoin_confirmation_grace_seconds=8.7,
        frame_count=5000,
        persistence_gate=gate,
        tracker=SimpleNamespace(active_events={}),
        logger=logging.getLogger("test"),
    )
    for name, value in state.items():
        setattr(monitor, name, value)
    return monitor, gate


def candidate(event_id, started_at, center=(200.0, 200.0)):
    return SimpleNamespace(
        event_id=event_id,
        last_centroid=center,
        start_timestamp=started_at,
        state=EventState.CANDIDATE,
        confirm_frame=None,
        confirmed_start_frame=None,
        start_frame=4990,
        blob_id=7,
    )


def pending_mating(monitor, rejoin_until=18.0):
    mating = MatingEvent(1, 0.0, datetime.datetime.now())
    monitor._pending_end["old"] = {
        "mating": mating,
        "centroid": (200.0, 200.0),
        "ended_at": 0.0,
        "rejoin_until": rejoin_until,
    }
    monitor._pending_ids.add("old")
    return mating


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


def pair_box(track_id):
    return FlyDetection(
        bbox=(90, 90, 134, 112),
        confidence=0.6,
        center=(112, 101),
        area=968.0,
        track_id=track_id,
    )


def feed(monitor, time_s, box=None):
    pair_detections = [] if box is None else [box]
    return monitor.update(
        synthetic_pair_from_boxes(pair_detections),
        (config.OUTPUT_SIZE, config.OUTPUT_SIZE),
        pair_detections,
        None,
        now=1000.0 + time_s,
    )


def test_candidate_started_before_deadline_can_finish_confirmation():
    monitor, gate = bare_monitor()
    mating = pending_mating(monitor)
    event = candidate("new", started_at=12.0)
    monitor.tracker.active_events[event.event_id] = event

    monitor._apply_mating_rejoin(SimpleNamespace(active_events=[event]), 12.0)
    record = monitor._pending_end["old"]
    assert record["rejoin_candidate_event_id"] == "new"
    assert record["rejoin_candidate_deadline"] > 20.0

    monitor._resolve_pending_ends(18.0)
    assert "old" in monitor._pending_end

    gate.persistent = True
    monitor._apply_mating_rejoin(SimpleNamespace(active_events=[event]), 20.0)

    assert "old" not in monitor._pending_end
    assert monitor._event_map["new"] is mating
    assert monitor._event_map["new"].event_id == 1


def test_candidate_started_after_deadline_cannot_extend_it():
    monitor, _gate = bare_monitor()
    pending_mating(monitor)
    event = candidate("new", started_at=18.1)
    monitor.tracker.active_events[event.event_id] = event

    monitor._apply_mating_rejoin(SimpleNamespace(active_events=[event]), 18.1)

    assert "rejoin_candidate_event_id" not in monitor._pending_end["old"]


def test_mating88_logged_return_keeps_the_original_identity():
    """Recreate the boundary that split one real mating in mating88.

    The old event exited at 3244.58 s. Its replacement began 12.06 s later, inside the
    18-second rejoin window, but did not finish the normal 8-second confirmation gate
    until 19.99 s after the exit. The onset decides eligibility; confirmation may safely
    finish during the bounded grace period.
    """
    monitor, gate = bare_monitor()
    original_onset = 2838.508921146393
    mating = pending_mating(monitor, rejoin_until=3262.580746650696)
    mating.start_time_session = original_onset
    punishment_record = object()
    mating.scheduled_punishments = [punishment_record]
    event = candidate(
        "event_202",
        started_at=3256.6392374038696,
        center=(200.0, 200.0),
    )
    monitor.tracker.active_events[event.event_id] = event

    monitor._apply_mating_rejoin(
        SimpleNamespace(active_events=[event]),
        3256.6392374038696,
    )
    monitor._resolve_pending_ends(3262.580746650696)

    assert "old" in monitor._pending_end
    assert monitor._pending_end["old"]["rejoin_candidate_event_id"] == "event_202"

    gate.persistent = True
    monitor._apply_mating_rejoin(
        SimpleNamespace(active_events=[event]),
        3264.5777871608734,
    )

    assert "old" not in monitor._pending_end
    assert monitor._event_map["event_202"] is mating
    assert mating.start_time_session == original_onset
    assert mating.scheduled_punishments == [punishment_record]


def test_full_monitor_keeps_a_returning_pair_as_one_mating():
    settings = {
        "PAIR_ONLY": True,
        "PAIR_ONLY_EXCLUSIVE_CONFIRMATION": True,
        "PAIR_ONLY_ACTIVE_REACQUIRE_FL": 3.0,
        "POST_STIMULUS_REACQUIRE_FL": 0.0,
        "POST_STIMULUS_CONTINUITY_SECONDS": 0.0,
        "PERSIST_WINDOW_SECONDS": 0.8,
        "PERSIST_MIN_SECONDS": 0.8,
        "PERSIST_GAP_SECONDS": 0.2,
        "PERSIST_FRACTION": 0.7,
        "END_GRACE_SECONDS": 0.4,
        "REJOIN_SECONDS": 1.8,
        "REJOIN_DISTANCE_FL": 5.0,
        "SAME_MATING_REACQUIRE_FL": 5.0,
        "POSITION_AWARE_REJOIN": True,
        "REQUIRE_COMOTION": False,
        "MATING_PAIR_CONF": 0.2,
        "MATING_PAIR_SUSTAIN_CONF": 0.2,
        "PAIR_COVERAGE_END": True,
        "PAIR_END_WINDOW_SECONDS": 0.4,
        "PAIR_END_FRACTION": 0.7,
        "NUM_FLIES": 0,
        "USE_BYTETRACK": True,
        "MIN_VALID_DURATION_SECONDS": 0.0,
        "MIN_VALID_PAIR_EVIDENCE_FRACTION": 0.0,
        "PUNISHMENT_OUTPUTS_ENABLED": False,
    }
    with patched_config(**settings):
        monitor = V7MatingMonitor(30.0, 10.0, [], camera_fps=10, verify_enabled=False)
        for frame_index in range(12):
            feed(monitor, frame_index / 10.0, pair_box(7))
        original_mating = monitor.current_mating

        for frame_index in range(12, 22):
            feed(monitor, frame_index / 10.0)
            if monitor._pending_end:
                break
        pending = next(iter(monitor._pending_end.values()))
        return_at = pending["ended_at"] + 1.2

        for frame_index in range(10):
            feed(monitor, return_at + frame_index / 10.0, pair_box(8))

    assert monitor.mating_counter == 1
    assert monitor.current_mating is original_mating


def test_rejoin_confirmation_is_seconds_based_across_supported_fps():
    settings = {
        "PAIR_ONLY": True,
        "PAIR_ONLY_EXCLUSIVE_CONFIRMATION": True,
        "PAIR_ONLY_ACTIVE_REACQUIRE_FL": 3.0,
        "POST_STIMULUS_REACQUIRE_FL": 0.0,
        "POST_STIMULUS_CONTINUITY_SECONDS": 0.0,
        "PERSIST_WINDOW_SECONDS": 0.8,
        "PERSIST_MIN_SECONDS": 0.8,
        "PERSIST_GAP_SECONDS": 0.2,
        "PERSIST_FRACTION": 0.7,
        "END_GRACE_SECONDS": 0.4,
        "REJOIN_SECONDS": 1.8,
        "REJOIN_DISTANCE_FL": 5.0,
        "SAME_MATING_REACQUIRE_FL": 5.0,
        "POSITION_AWARE_REJOIN": True,
        "REQUIRE_COMOTION": False,
        "MATING_PAIR_CONF": 0.2,
        "MATING_PAIR_SUSTAIN_CONF": 0.2,
        "PAIR_COVERAGE_END": True,
        "PAIR_END_WINDOW_SECONDS": 0.4,
        "PAIR_END_FRACTION": 0.7,
        "NUM_FLIES": 0,
        "USE_BYTETRACK": True,
        "MIN_VALID_DURATION_SECONDS": 0.0,
        "MIN_VALID_PAIR_EVIDENCE_FRACTION": 0.0,
        "PUNISHMENT_OUTPUTS_ENABLED": False,
    }
    with patched_config(**settings):
        for fps in (5, 10, 25, 30):
            monitor = V7MatingMonitor(30.0, 10.0, [], camera_fps=fps, verify_enabled=False)
            frame_index = 0
            for frame_index in range(int(1.2 * fps)):
                feed(monitor, frame_index / fps, pair_box(7))
            original_mating = monitor.current_mating
            assert original_mating is not None, f"confirmation failed at {fps} fps"

            for _ in range(int(2.0 * fps)):
                frame_index += 1
                feed(monitor, frame_index / fps)
                if monitor._pending_end:
                    break
            pending = next(iter(monitor._pending_end.values()))
            return_at = pending["ended_at"] + 1.2

            for return_frame in range(int(1.1 * fps)):
                feed(
                    monitor,
                    return_at + return_frame / fps,
                    pair_box(8),
                )

            assert monitor.mating_counter == 1, f"duplicate count at {fps} fps"
            assert monitor.current_mating is original_mating, f"identity split at {fps} fps"


if __name__ == "__main__":
    for test_name, test_function in sorted(globals().items()):
        if test_name.startswith("test_"):
            test_function()
            print(f"ok  {test_name}")
    print("all rejoin-confirmation-grace tests passed")
