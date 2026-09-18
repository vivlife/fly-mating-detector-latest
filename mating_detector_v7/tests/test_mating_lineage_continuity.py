"""Regression coverage for the duplicate vibrations observed on mating91 and mating93."""

from contextlib import contextmanager
import datetime
import logging
from pathlib import Path
from types import SimpleNamespace
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = types.ModuleType("cv2")

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.experiment import MatingEvent, ScheduledPunishment  # noqa: E402
from mating_detector_v7.monitor import V7MatingMonitor  # noqa: E402
from mating_detector_v7.tracking import EventState  # noqa: E402


class Gate:
    def __init__(self, persistent=False):
        self.persistent = persistent
        self.dropped = []

    def is_persistent(self, _event_id):
        return self.persistent

    def drop_event(self, event_id):
        self.dropped.append(event_id)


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


def settings():
    return {
        "SUPPRESS_CONCURRENT_ONSET": True,
        "MERGE_OVERLAPPING_FL": 8.0,
        "REJOIN_SECONDS": 18.0,
        "REJOIN_DISTANCE_FL": 2.5,
        "SAME_MATING_REACQUIRE_FL": 6.0,
        "POSITION_AWARE_REJOIN": True,
        "REJOIN_SHORT_GAP_SECONDS": 3.0,
        "REJOIN_SHORT_GAP_REACQUIRE_FL": 8.0,
        "POST_STIMULUS_REACQUIRE_FL": 20.0,
        "POST_STIMULUS_CONTINUITY_SECONDS": 60.0,
        "PUNISHMENT_OUTPUTS_ENABLED": True,
        "STIMULUS_HARD_LOCK_ENABLED": True,
        "POST_STIMULUS_HARD_LOCK_PADDING_SECONDS": 3.0,
    }


def tracker_event(event_id, center, started_at=0.0, state=EventState.CANDIDATE):
    return SimpleNamespace(
        event_id=event_id,
        last_centroid=center,
        start_timestamp=started_at,
        state=state,
        confirm_frame=None,
        confirmed_start_frame=None,
        start_frame=1,
        blob_id=7,
        candidate_frames=10,
        fusion_consecutive_frames=10,
        copulation_consecutive_frames=10,
        copulation_run_start_frame=1,
        longest_copulation_run_start_frame=1,
        longest_copulation_run_length=10,
    )


def mating(event_id="old"):
    event = MatingEvent(
        event_id=1,
        start_time_session=100.0,
        start_time_real=datetime.datetime.now(),
        scheduled_punishments=[
            ScheduledPunishment(
                time_into_mating_seconds=180.0,
                delivered=True,
                delivery_session_time=280.0,
            )
        ],
        lineage_id=1,
        tracker_event_history=[event_id],
    )
    event.v_event_id = event_id
    return event


def bare_monitor(gate=None):
    monitor = object.__new__(V7MatingMonitor)
    gate = gate or Gate()
    state = {
        "fly_length": 30.0,
        "camera_fps": 10,
        "frame_count": 5000,
        "last_session_time": 0.0,
        "persistence_gate": gate,
        "verify_enabled": False,
        "_rejoin_confirmation_grace_seconds": 8.7,
        "_pending_end": {},
        "_pending_ids": set(),
        "_event_map": {},
        "_event_order": [],
        "_candidate_lineage": {},
        "_suppressed_event_ids": set(),
        "_overlapped_confirmed": set(),
        "_separation_seen": {},
        "_merge_apart_frames": {},
        "_post_stimulus_rejoin_until": {},
        "_stimulus_hard_lock_until": {},
        "_movement_bins": {},
        "_bin_distance_px": {},
        "_bin_start_session_time": {},
        "_last_positions": {},
        "_mating_blob_anchor": {},
        "_finalized_event_ids": set(),
        "_delivered_lineage_timepoints": {},
        "active_post_punishment_trackers": [],
        "_active_punishment_mating_id": None,
        "_active_punishment_time_into_mating": None,
        "logger": logging.getLogger("lineage-test"),
    }
    for name, value in state.items():
        setattr(monitor, name, value)
    monitor.tracker = SimpleNamespace(active_events={}, fly_tracks={}, blob_tracks={})
    return monitor


def put_pending(monitor, host, ended_at, center=(200.0, 200.0)):
    monitor._pending_end["old"] = {
        "mating": host,
        "centroid": center,
        "ended_at": ended_at,
        "reason": "test exit",
        "rejoin_until": ended_at + config.REJOIN_SECONDS,
    }
    monitor._pending_ids.add("old")


def test_mating93_short_gap_6_15_fl_replacement_resumes_one_lineage():
    """The real replacement began 1.607 s after exit at 6.15 FL; 6.0 FL used to split it."""
    with patched_config(**settings()):
        gate = Gate(False)
        monitor = bare_monitor(gate)
        host = mating()
        ended_at = 2212.306
        put_pending(monitor, host, ended_at)
        replacement = tracker_event(
            "event_463",
            (200.0 + 6.15 * monitor.fly_length, 200.0),
            started_at=ended_at + 1.607,
        )
        monitor.tracker.active_events[replacement.event_id] = replacement

        monitor._apply_mating_rejoin(
            SimpleNamespace(active_events=[replacement]),
            ended_at + 1.7,
        )
        assert monitor._pending_end["old"]["rejoin_candidate_event_id"] == "event_463"

        gate.persistent = True
        monitor._apply_mating_rejoin(
            SimpleNamespace(active_events=[replacement]),
            ended_at + 9.0,
        )

    assert monitor._event_map["event_463"] is host
    assert host.tracker_event_history == ["old", "event_463"]
    assert sum(sp.delivered for sp in host.scheduled_punishments) == 1
    assert monitor._post_stimulus_rejoin_until[host.event_id] == ended_at + 9.0 + 60.0


def test_short_gap_fallback_does_not_merge_late_or_separated_candidate():
    with patched_config(**settings()):
        for started_after, separated in ((4.0, False), (1.0, True)):
            monitor = bare_monitor(Gate(True))
            host = mating()
            ended_at = 1000.0
            put_pending(monitor, host, ended_at)
            monitor._separation_seen[host.event_id] = separated
            replacement = tracker_event(
                "replacement",
                (200.0 + 6.15 * monitor.fly_length, 200.0),
                started_at=ended_at + started_after,
            )
            monitor._apply_mating_rejoin(
                SimpleNamespace(active_events=[replacement]),
                ended_at + max(4.1, started_after),
            )
            assert "old" in monitor._pending_end
            assert "replacement" not in monitor._event_map


def test_mating91_candidate_born_during_host_resumes_even_after_large_drift():
    """A bounded concurrent alias must survive the old tracker event and retain one stimulus clock."""
    with patched_config(**settings()):
        monitor = bare_monitor(Gate(True))
        host = mating("event_214")
        confirmed = tracker_event(
            "event_214", (200.0, 200.0), state=EventState.CONFIRMED
        )
        alias = tracker_event("event_215", (200.0 + 5.0 * monitor.fly_length, 200.0))
        monitor._event_map[confirmed.event_id] = host
        monitor.tracker.active_events = {
            confirmed.event_id: confirmed,
            alias.event_id: alias,
        }

        monitor._register_candidate_lineages([confirmed, alias])
        assert monitor._candidate_lineage[alias.event_id] is host
        assert alias.event_id in monitor._suppressed_event_ids

        monitor._event_map.pop(confirmed.event_id)
        put_pending(monitor, host, ended_at=3376.989)
        alias.last_centroid = (200.0 + 20.0 * monitor.fly_length, 200.0)
        monitor._apply_mating_rejoin(
            SimpleNamespace(active_events=[alias]),
            3377.5,
        )

    assert monitor._event_map[alias.event_id] is host
    assert alias.event_id not in monitor._suppressed_event_ids
    assert host.tracker_event_history == ["event_214", "event_215"]
    assert sum(sp.delivered for sp in host.scheduled_punishments) == 1


def test_finalized_host_releases_alias_as_fresh_candidate():
    with patched_config(**settings()):
        gate = Gate(True)
        monitor = bare_monitor(gate)
        host = mating("host")
        alias = tracker_event("alias", (300.0, 200.0), started_at=50.0)
        monitor.tracker.active_events[alias.event_id] = alias
        monitor._candidate_lineage[alias.event_id] = host
        monitor._suppressed_event_ids.add(alias.event_id)
        monitor._overlapped_confirmed.add(alias.event_id)
        monitor.last_session_time = 500.0

        monitor._release_lineages_for_mating(host)

    assert alias.event_id not in monitor._candidate_lineage
    assert alias.event_id not in monitor._suppressed_event_ids
    assert gate.dropped == [alias.event_id]
    assert alias.start_timestamp == 500.0
    assert alias.start_frame == monitor.frame_count


def test_ordinary_late_rejoin_does_not_restart_broad_stimulus_window():
    with patched_config(**settings()):
        monitor = bare_monitor(Gate(True))
        host = mating()
        monitor._post_stimulus_rejoin_until[host.event_id] = 900.0
        put_pending(monitor, host, ended_at=1000.0)
        replacement = tracker_event(
            "ordinary",
            (200.0 + 2.0 * monitor.fly_length, 200.0),
            started_at=1005.0,
        )

        monitor._apply_mating_rejoin(
            SimpleNamespace(active_events=[replacement]),
            1005.0,
        )

    assert monitor._event_map[replacement.event_id] is host
    assert monitor._post_stimulus_rejoin_until[host.event_id] == 900.0


def test_same_lineage_cannot_deliver_duplicate_timepoint():
    with patched_config(**settings()):
        monitor = bare_monitor()
        host = mating("host")
        host.scheduled_punishments = [
            ScheduledPunishment(time_into_mating_seconds=180.0),
            ScheduledPunishment(time_into_mating_seconds=180.0),
        ]
        monitor.current_mating = host

        assert monitor.mark_punishment_delivered(180.0, 280.0, 9.5) is True
        assert monitor.mark_punishment_delivered(180.0, 281.0, 9.5) is False

    assert [sp.delivered for sp in host.scheduled_punishments] == [True, False]
