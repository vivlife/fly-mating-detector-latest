"""Maintain the mating state machine used by live and offline runs.

The monitor receives normalized detections once per processed frame. It asks the
tracker which pair box belongs to which event, updates each event's persistence
window, confirms candidates, records retroactive onset times, evaluates end and
rejoin evidence, and finalizes valid or discarded matings.

The pair model supplies positive evidence. Fly tracking and co-motion can reject
or associate evidence but cannot create a mating. Stimulus hard locks and bounded
post-stimulus rejoin windows keep one biological mating attached to one event when
the relay moves the flies or the detector briefly loses the box.

This class does not operate the relay or light. It exposes pending decisions and
records the result after the GUI or offline runner applies or skips them.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from . import config
from .confirmation import (
    PersistenceGate,
    VerifyPhase,
    VibrationTestConfig,
    VibrationTestCoordinator,
)
from .detection import _suppress_duplicate_detections, fuse, to_v2_detection
from .experiment import (
    effective_min_valid_duration_seconds,
    MatingEvent,
    MatingState,
    PostPunishmentMovement,
    ScheduledPunishment,
    mating_validity_failure,
    pair_evidence_fraction,
)
from .tracking import (
    EventState,
    MotionAwareArenaTracker,
    SharedArenaConfig,
    _bbox_edge_distance,
    comotion_ok,
    event_to_dict,
)


def _fmt_mmss(seconds: float) -> str:
    """Seconds -> M:SS, for human-readable live logs."""
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


class V7MatingMonitor:
    """Application-compatible mating detector and lifecycle coordinator."""

    def __init__(
        self,
        fly_length_pixels: float,
        pixels_per_mm: float,
        punishment_timepoints_minutes: List[float],
        optogenetic_blocks: List = None,
        camera_fps: int = None,
        verify_enabled: Optional[bool] = None,
    ):
        """Create frame-scaled gates, trackers, event stores, and stimulus state.

        ``punishment_timepoints_minutes`` becomes one schedule per confirmed
        mating. ``camera_fps`` converts all second-based thresholds to frames.
        ``verify_enabled`` overrides the optional pre-confirmation vibration test.
        """
        self.fly_length = float(fly_length_pixels)
        self.pixels_per_mm = float(pixels_per_mm)
        self.camera_fps = max(1, int(camera_fps or config.DEFAULT_CAMERA_FPS))
        self.punishment_timepoints = [t * 60 for t in punishment_timepoints_minutes]
        self.optogenetic_blocks = optogenetic_blocks or []
        self.verify_enabled = config.VERIFY_ENABLED if verify_enabled is None else bool(verify_enabled)

        self.expected_fly_area = self.fly_length * self.fly_length * 0.5
        fps = self.camera_fps

        # Frame-denominated lifecycle constants (seconds * fps -> constant in real time).
        self._end_grace_frames = max(1, int(round(config.END_GRACE_SECONDS * fps)))
        self._members_lost_frames_needed = max(1, int(round(config.MEMBERS_LOST_SECONDS * fps)))
        self._persist_window_frames = max(2, int(round(config.PERSIST_WINDOW_SECONDS * fps)))
        self._persist_min_frames = max(1, int(round(config.PERSIST_MIN_SECONDS * fps)))
        self._persist_gap_frames = max(0, int(round(config.PERSIST_GAP_SECONDS * fps)))
        self._rejoin_confirmation_grace_seconds = (
            self._persist_min_frames + self._persist_gap_frames + 1
        ) / float(fps)
        self._pair_end_window_frames = max(1, int(round(config.PAIR_END_WINDOW_SECONDS * fps)))
        self._stimulus_evidence_window_frames = max(
            1, int(round(config.STIMULUS_EVIDENCE_WINDOW_SECONDS * fps))
        )
        candidate_missing_grace_frames = (
            self._persist_gap_frames + 1
            if config.PAIR_ONLY
            else max(18, int(round(config.END_GRACE_SECONDS * fps)))
        )

        self.tracker = MotionAwareArenaTracker(
            SharedArenaConfig(
                fly_length_px=self.fly_length,
                min_fly_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_blob_confidence=config.MATING_PAIR_CONF,
                min_pair_score=0.50,
                candidate_confirm_frames=self._persist_window_frames,
                candidate_confirm_required_frames=self._persist_min_frames,
                exit_confirm_frames=max(3, int(round(config.END_GRACE_SECONDS * fps))),
                event_missing_grace_frames=candidate_missing_grace_frames,
                max_fly_missed_frames=max(15, int(round(config.FLY_COAST_S * fps))),
                max_blob_missed_frames=max(10, int(round(config.BLOB_COAST_S * fps))),
            )
        )

        # Frame-level boxes become matings only through this persistence gate.
        self.persistence_gate = PersistenceGate(
            window_frames=self._persist_window_frames,
            fraction=config.PERSIST_FRACTION,
            min_frames=self._persist_min_frames,
            gap_frames=self._persist_gap_frames,
        )

        self.state = MatingState.BASELINE
        self.current_mating = None
        self.completed_matings: List[MatingEvent] = []
        self.mating_counter = 0
        self._suppressed_event_ids = set()
        self._candidate_lineage: Dict[str, MatingEvent] = {}
        self._transition_candidate_hosts: Dict[str, str] = {}
        self._transition_host_absent_frames: Dict[str, int] = {}
        self._transition_origins: Dict[str, int] = {}
        self._delivered_lineage_timepoints: Dict[int, set] = {}
        self.discarded_short_matings: List[MatingEvent] = []
        # Positive separation evidence is keyed by application mating ID, not
        # tracker ID. It distinguishes a real dismount from a pair-box blink.
        self._separation_seen: Dict[str, bool] = {}
        self._overlapped_confirmed = set()
        self._merge_apart_frames: Dict[str, int] = {}
        self.active_post_punishment_trackers: List[PostPunishmentMovement] = []

        self.frame_count = 0
        self.session_start_time: Optional[float] = None
        self.last_session_time = 0.0
        self.candidate_start_time: Optional[float] = None

        self._event_map: Dict[str, MatingEvent] = {}
        self._event_order: List[str] = []
        self._finalized_event_ids = set()
        self._last_positions: Dict[str, Tuple[int, int]] = {}
        self._bin_distance_px: Dict[str, float] = {}
        self._bin_start_session_time: Dict[str, float] = {}
        self._movement_bins: Dict[str, List[Dict]] = {}

        # The optional co-motion veto only stores frames where both flies are visible.
        self._comotion_windows: Dict[str, List[dict]] = {}
        self._comotion_window_frames = max(
            config.COMOTION_MIN_SAMPLES, int(round(config.COMOTION_WINDOW_S * fps))
        )

        # Exit and stimulus-evidence history for each confirmed event.
        self._box_absent_frames: Dict[str, int] = {}
        self._coverage_windows: Dict[str, deque] = {}
        self._stimulus_evidence_windows: Dict[str, deque] = {}
        self._sustain_boxes: List = []
        self._separation_frames: Dict[str, int] = {}
        self._members_lost_frames: Dict[str, int] = {}
        self._dismount_windows: Dict[str, List[dict]] = {}
        self._dismount_diverged: Dict[str, bool] = {}
        self._dismount_window_frames = max(
            config.DISMOUNT_DIVERGENCE_MIN_SAMPLES,
            int(round(config.DISMOUNT_DIVERGENCE_WINDOW_SECONDS * fps)),
        )

        # Debounced positive-divergence state for the optional two-fly end signal.
        self._divergence_state: Dict[str, dict] = {}
        self._divergence_end_frames = max(
            config.END_ON_DIVERGENCE_MIN_SAMPLES,
            int(round(config.END_ON_DIVERGENCE_DEBOUNCE_SECONDS * fps)),
        )

        self._pending_end: Dict[str, dict] = {}
        self._pending_ids = set()
        self._mating_blob_anchor: Dict[str, str] = {}
        self._post_stimulus_rejoin_until: Dict[int, float] = {}
        self._stimulus_hard_lock_until: Dict[int, float] = {}
        self._active_punishment_mating_id: Optional[int] = None
        self._active_punishment_time_into_mating: Optional[float] = None

        self.logger = logging.getLogger("V7MatingMonitor")
        self.logger.info(
            "V7 mating logic: model-primary + persistence gate "
            "(window=%df, min=%df, gap=%df, frac=%.2f), verify=%s",
            self._persist_window_frames, self._persist_min_frames,
            self._persist_gap_frames, config.PERSIST_FRACTION, self.verify_enabled,
        )

        self.vib_coordinator = VibrationTestCoordinator(
            VibrationTestConfig(
                sustain_seconds=config.VERIFY_SUSTAIN_SECONDS,
                sustain_fraction=config.VERIFY_SUSTAIN_FRACTION,
                window_seconds=config.VERIFY_WINDOW_SECONDS,
                fraction=config.VERIFY_FRACTION,
                cooldown_seconds=config.VERIFY_COOLDOWN_SECONDS,
                max_retests=config.VERIFY_MAX_RETESTS,
            )
        )
        self._vibration_fire_pending = False
        self._last_bindings = []   # last fuse() output: [(pair_box, [member_fly_id, ...])]

    # ------------------------------------------------------------------ utils
    def reset(self):
        """Re-initialise for a new session (called by the GUI on start)."""
        self.tracker = MotionAwareArenaTracker(self.tracker.cfg)
        self.persistence_gate = PersistenceGate(
            window_frames=self._persist_window_frames,
            fraction=config.PERSIST_FRACTION,
            min_frames=self._persist_min_frames,
            gap_frames=self._persist_gap_frames,
        )
        self.state = MatingState.BASELINE
        self.current_mating = None
        self.completed_matings = []
        self.mating_counter = 0
        self._suppressed_event_ids = set()
        self._candidate_lineage = {}
        self._transition_candidate_hosts = {}
        self._transition_host_absent_frames = {}
        self._transition_origins = {}
        self._delivered_lineage_timepoints = {}
        self.discarded_short_matings = []
        self._separation_seen = {}
        self._overlapped_confirmed = set()
        self._merge_apart_frames = {}
        self.active_post_punishment_trackers = []
        self.frame_count = 0
        self.session_start_time = None
        self.last_session_time = 0.0
        self.candidate_start_time = None
        self._event_map = {}
        self._event_order = []
        self._finalized_event_ids = set()
        self._last_positions = {}
        self._bin_distance_px = {}
        self._bin_start_session_time = {}
        self._movement_bins = {}
        self._comotion_windows = {}
        self._box_absent_frames = {}
        self._coverage_windows = {}
        self._stimulus_evidence_windows = {}
        self._sustain_boxes = []
        self._separation_frames = {}
        self._members_lost_frames = {}
        self._dismount_windows = {}
        self._dismount_diverged = {}
        self._divergence_state = {}
        self._pending_end = {}
        self._pending_ids = set()
        self._mating_blob_anchor = {}
        self._post_stimulus_rejoin_until = {}
        self._stimulus_hard_lock_until = {}
        self._active_punishment_mating_id = None
        self._active_punishment_time_into_mating = None
        self.vib_coordinator = VibrationTestCoordinator(self.vib_coordinator.cfg)
        self._vibration_fire_pending = False
        self._last_bindings = []

    def filter_detections(self, detections: List) -> List:
        """Filter fly detections by confidence + area; do NOT cap at 2."""
        min_area = self.expected_fly_area * config.MIN_FLY_AREA_FRACTION
        max_area = self.expected_fly_area * config.MAX_FLY_AREA_FRACTION
        filtered = [
            det for det in detections
            if det.confidence >= config.MIN_DETECTION_CONFIDENCE
            and min_area <= det.area <= max_area
        ]
        return _suppress_duplicate_detections(filtered, center_distance_px=self.fly_length * 0.20)

    def _event_has_box(self, event) -> bool:
        """Return whether the event's bound pair box is visible on this frame."""
        bid = event.blob_id
        if not bid:
            return False
        blob = self.tracker.blob_tracks.get(bid)
        return blob is not None and blob.visible

    def _event_has_live_pair_evidence(self, event) -> bool:
        """Return whether this event has pair-model evidence on the current frame."""
        if not config.PAIR_ONLY:
            return self._event_has_box(event)

        anchor = self._mating_blob_anchor.get(event.event_id, event.blob_id)
        if anchor is not None:
            blob = self.tracker.blob_tracks.get(anchor)
            if blob is not None and blob.visible:
                return True

        center = self._event_reference_center(event)
        if center is None:
            return False
        reach = config.BLOB_REACQUIRE_FL * self.tracker.cfg.fly_length_px
        if self.tracker._nearest_visible_blob(center, reach) is not None:
            return True
        if config.MATING_PAIR_SUSTAIN_CONF < config.MATING_PAIR_CONF:
            tight = config.PAIR_SUSTAIN_REACH_FL * self.tracker.cfg.fly_length_px
            return self._sustain_box_near(center, tight)
        return False

    def _record_confirmed_pair_evidence(self, active_events) -> None:
        """Record real current-frame pair evidence for active confirmed matings.

        This is intentionally independent of the visual overlay and the event's duration. It is
        used to reject a long false latch made of sparse, intermittent boxes and to ensure a
        scheduled stimulus is tied to a presently credible mating.
        """
        active_ids = set()
        for event in active_events:
            mating = self._event_map.get(event.event_id)
            if mating is None or event.state != EventState.CONFIRMED:
                continue
            present = self._event_has_live_pair_evidence(event)
            if not self._stimulus_hard_locked(mating, self.last_session_time):
                mating.pair_evidence_frames += 1
                if present:
                    mating.pair_evidence_present_frames += 1
            window = self._stimulus_evidence_windows.get(event.event_id)
            if window is None:
                window = deque(maxlen=self._stimulus_evidence_window_frames)
                self._stimulus_evidence_windows[event.event_id] = window
            window.append(bool(present))
            active_ids.add(event.event_id)

        for event_id in list(self._stimulus_evidence_windows):
            if event_id not in active_ids and event_id not in self._event_map:
                self._stimulus_evidence_windows.pop(event_id, None)

    def _current_mating_stimulus_evidence_failure(self) -> Optional[str]:
        """Return why a scheduled output cannot safely fire on this processed frame."""
        if self.current_mating is None:
            return "No confirmed mating is active at scheduled time"
        for event in self.tracker.active_events.values():
            if (event.state != EventState.CONFIRMED
                    or self._event_map.get(event.event_id) is not self.current_mating):
                continue
            if not self._event_has_live_pair_evidence(event):
                return "No current live pair evidence at scheduled time"
            window = self._stimulus_evidence_windows.get(event.event_id)
            if not window:
                return "No recent live pair evidence at scheduled time"
            fraction = sum(window) / len(window)
            if fraction < config.STIMULUS_EVIDENCE_MIN_FRACTION:
                return (
                    "Recent live pair evidence below scheduled-time threshold "
                    f"({fraction:.2f} < {config.STIMULUS_EVIDENCE_MIN_FRACTION:.2f})"
                )
            return None
        return "No active tracker event for confirmed mating at scheduled time"

    # ------------------------------------------------------------------ main
    def update(
        self,
        detections: List,
        frame_size: Tuple[int, int],
        mating_detections: Optional[List] = None,
        optogenetic_controller=None,
        now: Optional[float] = None,
        sustain_mating_detections: Optional[List] = None,
    ):
        """Process one frame and return state, confirmation, and stimulus decisions.

        The method updates detection association, persistence, confirmation,
        stimulus continuity, exits, pending rejoin windows, movement, and GUI state
        in that order. It mutates monitor state and returns
        ``(MatingState, mating_just_confirmed, pending_punishment)``.
        """
        self.frame_count += 1
        if now is None:
            now = time.time()
        if self.session_start_time is None:
            self.session_start_time = now
        session_time = now - self.session_start_time
        self.last_session_time = max(0.0, session_time)

        filtered_fly = self.filter_detections(detections)
        filtered_pair = [
            det for det in (mating_detections or [])
            if det.confidence >= config.MATING_PAIR_CONF
        ]
        # Sustain-grade boxes may keep an existing pair-only event alive but are
        # never sent to tracking or confirmation.
        sustain_src = sustain_mating_detections if sustain_mating_detections is not None else mating_detections
        self._sustain_boxes = [
            det for det in (sustain_src or [])
            if det.confidence >= config.MATING_PAIR_SUSTAIN_CONF
        ]

        # Supply tracked fly IDs and pair-box IDs to the shared association layer.
        # Untracked detections receive frame-local temporary IDs.
        fly_items = []
        for i, det in enumerate(filtered_fly):
            tid = getattr(det, "track_id", None)
            key = f"fly_{tid}" if tid is not None else f"fly_tmp{self.frame_count}_{i}"
            fly_items.append((key, to_v2_detection(det)))
        pair_items = []
        for i, det in enumerate(filtered_pair):
            tid = getattr(det, "track_id", None)
            key = f"pair_{tid}" if tid is not None else f"pair_tmp{self.frame_count}_{i}"
            pair_items.append((key, to_v2_detection(det)))

        # Bind each pair box to up to two contained fly tracks for diagnostics and
        # the legacy two-model relationship view.
        self._last_bindings = fuse(
            self.frame_count, [d for _, d in pair_items], fly_items, self.fly_length
        )

        if config.USE_BYTETRACK:
            result = self.tracker.update_tracked(
                self.frame_count, fly_items, pair_items, timestamp=session_time,
            )
        else:
            result = self.tracker.update(
                frame_index=self.frame_count,
                fly_detections=[d for _, d in fly_items],
                mating_blob_detections=[d for _, d in pair_items],
                timestamp=session_time,
            )

        # Update evidence before any confirm, rejoin, or end decision.
        self._update_persistence(result.active_events)
        self._update_comotion(result.active_events)
        self._update_transition_host_absence(result.active_events, session_time)

        # A tracker candidate born beside an already-confirmed mating is an alternate tracker identity
        # for that same biological mating. Capture that relationship while both are still visible; if
        # the confirmed tracker event exits on this frame, the candidate can then resume its lineage on
        # the next frame instead of becoming a second count and a second scheduled vibration.
        self._register_candidate_lineages(result.active_events, session_time)

        # A re-persistent pair near a just-ended mating resumes it (no new count).
        self._apply_mating_rejoin(result, session_time)

        mating_just_confirmed = self._run_confirmation(result, session_time, now)

        self._anchor_confirmed_mating_blobs(result)
        self._update_current_mating()
        self._record_confirmed_pair_evidence(result.active_events)
        self._update_active_movement(result.active_events, session_time)

        # Exit checks run after confirmation and movement updates for this frame.
        self._check_confirmed_exits(result, session_time)
        self._resolve_pending_ends(session_time)
        # Separation observed here informs overlap decisions on the next frame.
        self._track_separation_evidence(result)

        active_confirmed = [e for e in result.active_events if e.event_id in self._event_map]
        active_candidates = [
            e for e in result.active_events
            if e.event_id not in self._event_map and e.event_id not in self._suppressed_event_ids
        ]
        if active_confirmed:
            self.state = MatingState.MATING_CONFIRMED
            self.candidate_start_time = None
        elif active_candidates:
            self.state = MatingState.MATING_CANDIDATE
            if self.candidate_start_time is None:
                self.candidate_start_time = now
        else:
            self.state = MatingState.BASELINE
            self.candidate_start_time = None

        # Drop gate / vib state for events that no longer exist and were never confirmed.
        active_ids = {e.event_id for e in result.active_events}
        for eid in self.persistence_gate.active_event_ids():
            if eid not in active_ids and eid not in self._event_map:
                self.persistence_gate.drop_event(eid)
        for eid in list(self._candidate_lineage):
            if eid not in active_ids:
                self._release_candidate_lineage(eid)
        for eid in list(self._transition_candidate_hosts):
            if eid not in active_ids:
                self._transition_candidate_hosts.pop(eid, None)
        self._overlapped_confirmed &= active_ids


        if self.verify_enabled:
            for eid in self.vib_coordinator.active_event_ids():
                if eid not in active_ids or eid in self._event_map:
                    self.vib_coordinator.drop_event(eid)

        pending_punishment = self._next_pending_punishment(session_time)
        return self.state, mating_just_confirmed, pending_punishment

    # ------------------------------------------------------------- evidence
    def _update_persistence(self, active_events) -> None:
        """Record pair-box presence for every tracker event on the current frame."""
        for event in active_events:
            self.persistence_gate.update(event.event_id, self.frame_count, self._event_has_box(event))

    def _update_comotion(self, active_events) -> None:
        """Record co-motion only while both member flies are visible.

        A fused or missing member contributes no sample, so lack of individual-fly
        evidence cannot veto an otherwise valid pair-model candidate.
        """
        if not config.REQUIRE_COMOTION:
            return
        active_ids = set()
        cutoff = self.frame_count - self._comotion_window_frames
        for event in active_events:
            active_ids.add(event.event_id)
            window = self._comotion_windows.setdefault(event.event_id, [])
            fly_a = self.tracker.fly_tracks.get(event.fly_a_id)
            fly_b = self.tracker.fly_tracks.get(event.fly_b_id)
            if fly_a is not None and fly_b is not None and fly_a.visible and fly_b.visible:
                window.append({"frame": self.frame_count, "a": fly_a.center, "b": fly_b.center,
                               "va": fly_a.velocity, "vb": fly_b.velocity})
            # stale window: once a pair merges and stops feeding samples, age them out by
            # frame so the veto decays to no-data instead of latching its last verdict
            window[:] = [s for s in window if s["frame"] > cutoff]
        for eid in list(self._comotion_windows):
            if eid not in active_ids and eid not in self._event_map:
                del self._comotion_windows[eid]

    def _update_transition_host_absence(self, active_events, session_time: float) -> None:
        """Track box absence at each confirmed host's own anchor for transition handoff."""
        if not (config.PAIR_ONLY and config.PAIR_ONLY_TRANSITION_HANDOFF):
            self._transition_host_absent_frames.clear()
            self._transition_candidate_hosts.clear()
            return
        active_host_ids = set()
        for event in active_events:
            mating = self._event_map.get(event.event_id)
            if mating is None or event.state != EventState.CONFIRMED:
                continue
            active_host_ids.add(event.event_id)
            protected = (
                self._stimulus_hard_locked(mating, session_time)
                or session_time < self._post_stimulus_rejoin_deadline(mating)
            )
            if protected or self._event_has_live_pair_evidence(event):
                self._transition_host_absent_frames[event.event_id] = 0
            else:
                self._transition_host_absent_frames[event.event_id] = (
                    self._transition_host_absent_frames.get(event.event_id, 0) + 1
                )
        for event_id in list(self._transition_host_absent_frames):
            if event_id not in active_host_ids:
                self._transition_host_absent_frames.pop(event_id, None)

    def _candidate_start_session_time(self, event, session_time: float) -> float:
        """Return a finite candidate onset clamped to the current session."""
        started_at = getattr(event, "start_timestamp", None)
        if started_at is None or not math.isfinite(float(started_at)):
            return session_time
        return min(session_time, max(0.0, float(started_at)))

    def _transition_host_is_potential(self, candidate, host_event, session_time: float) -> bool:
        """Return whether this candidate should wait instead of being captured as an alias."""
        if not (config.PAIR_ONLY and config.PAIR_ONLY_TRANSITION_HANDOFF):
            return False
        mating = self._event_map.get(host_event.event_id)
        if mating is None or host_event.state != EventState.CONFIRMED:
            return False
        if self._stimulus_hard_locked(mating, session_time):
            return False
        if session_time < self._post_stimulus_rejoin_deadline(mating):
            return False
        if self._transition_host_absent_frames.get(host_event.event_id, 0) <= 0:
            return False
        candidate_center = self._event_reference_center(candidate)
        host_center = self._event_reference_center(host_event)
        if candidate_center is None or host_center is None:
            return False
        distance_fl = math.hypot(
            candidate_center[0] - host_center[0],
            candidate_center[1] - host_center[1],
        ) / max(1e-6, self.fly_length)
        if distance_fl <= config.PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL:
            return False
        candidate_start = self._candidate_start_session_time(candidate, session_time)
        return (
            candidate_start - mating.start_time_session
            >= config.PAIR_ONLY_TRANSITION_MIN_HOST_SECONDS
        )

    def _transition_host_is_eligible(self, candidate, host_event, session_time: float) -> bool:
        """Return whether a separate persistent pair may supersede this active host."""
        if not self._transition_host_is_potential(candidate, host_event, session_time):
            return False
        absent_seconds = (
            self._transition_host_absent_frames.get(host_event.event_id, 0)
            / max(1.0, float(self.camera_fps))
        )
        return absent_seconds >= config.PAIR_ONLY_TRANSITION_HOST_ABSENCE_SECONDS

    def _closest_transition_host(self, candidate, session_time: float, predicate):
        """Return the nearest active host accepted by a transition predicate."""
        candidate_center = self._event_reference_center(candidate)
        if candidate_center is None:
            return None
        eligible = []
        for host_event in self.tracker.active_events.values():
            if host_event.event_id == candidate.event_id:
                continue
            if not predicate(candidate, host_event, session_time):
                continue
            host_center = self._event_reference_center(host_event)
            distance = math.hypot(
                candidate_center[0] - host_center[0],
                candidate_center[1] - host_center[1],
            )
            eligible.append((distance, host_event))
        if not eligible:
            return None
        eligible.sort(key=lambda item: item[0])
        return eligible[0][1]

    def _transition_host_for_candidate(self, candidate, session_time: float):
        """Return the mature host this persistent, separate candidate may replace."""
        candidate_hosts = getattr(self, "_transition_candidate_hosts", {})
        mapped_host_id = candidate_hosts.get(candidate.event_id)
        if mapped_host_id is not None:
            mapped_host = self.tracker.active_events.get(mapped_host_id)
            if (mapped_host is not None
                    and self._transition_host_is_eligible(
                        candidate, mapped_host, session_time
                    )):
                return mapped_host
            if (mapped_host is not None
                    and self._transition_host_is_potential(
                        candidate, mapped_host, session_time
                    )):
                return None
            candidate_hosts.pop(candidate.event_id, None)

        return self._closest_transition_host(
            candidate,
            session_time,
            self._transition_host_is_eligible,
        )

    def _transition_probation_host_for_candidate(self, candidate, session_time: float):
        """Return a potential host while its required absence time is still accruing."""
        return self._closest_transition_host(
            candidate,
            session_time,
            self._transition_host_is_potential,
        )

    def _register_candidate_lineages(self, active_events, session_time: Optional[float] = None) -> None:
        """Bind a concurrent nearby candidate to the active biological mating it came from.

        Tracker IDs are implementation details. A replacement candidate can be born while the old
        confirmed event is still alive, then outlast it and move farther away. Remembering the bounded
        overlap now lets the replacement resume that exact mating later without relying on its final
        position. This is the live mating91 failure mode.
        """
        if not config.SUPPRESS_CONCURRENT_ONSET:
            return
        if session_time is None:
            session_time = self.last_session_time
        confirmed = [event for event in active_events if event.event_id in self._event_map]
        if not confirmed:
            return
        reach = config.MERGE_OVERLAPPING_FL * self.fly_length
        for candidate in active_events:
            if candidate.event_id in self._event_map or candidate.event_id in self._candidate_lineage:
                continue
            candidate_center = self._event_reference_center(candidate)
            if candidate_center is None:
                continue
            transition_host = self._transition_host_for_candidate(candidate, session_time)
            if transition_host is None:
                transition_host = self._transition_probation_host_for_candidate(
                    candidate, session_time
                )
            if transition_host is not None:
                previous_host = getattr(self, "_transition_candidate_hosts", {}).get(
                    candidate.event_id
                )
                self._transition_candidate_hosts[candidate.event_id] = transition_host.event_id
                if previous_host != transition_host.event_id:
                    mating = self._event_map[transition_host.event_id]
                    self.logger.info(
                        "V7 separate-pair transition candidate: event=%s may supersede "
                        "app_id=%s after persistence",
                        candidate.event_id,
                        mating.event_id,
                    )
                continue
            getattr(self, "_transition_candidate_hosts", {}).pop(candidate.event_id, None)
            for host_event in confirmed:
                host_center = self._event_reference_center(host_event)
                if host_center is None:
                    continue
                distance = math.hypot(
                    candidate_center[0] - host_center[0],
                    candidate_center[1] - host_center[1],
                )
                if distance > reach:
                    continue
                mating = self._event_map[host_event.event_id]
                self._candidate_lineage[candidate.event_id] = mating
                self._overlapped_confirmed.add(candidate.event_id)
                self._suppressed_event_ids.add(candidate.event_id)
                self.logger.info(
                    "V7 tracker lineage captured: candidate=%s belongs to app_id=%s "
                    "(host=%s distance=%.2f FL)",
                    candidate.event_id,
                    mating.event_id,
                    host_event.event_id,
                    distance / max(1e-6, self.fly_length),
                )
                break

    def _release_candidate_lineage(self, event_id: str, reset_event: bool = False) -> None:
        """Forget one tracker alias, optionally restarting it as a genuinely new candidate."""
        getattr(self, "_candidate_lineage", {}).pop(event_id, None)
        getattr(self, "_transition_candidate_hosts", {}).pop(event_id, None)
        getattr(self, "_suppressed_event_ids", set()).discard(event_id)
        getattr(self, "_overlapped_confirmed", set()).discard(event_id)
        if not reset_event:
            return
        self.persistence_gate.drop_event(event_id)
        if self.verify_enabled:
            self.vib_coordinator.drop_event(event_id)
        event = self.tracker.active_events.get(event_id)
        if event is None or event.state == EventState.ENDED:
            return
        event.state = EventState.CANDIDATE
        event.start_frame = self.frame_count
        event.start_timestamp = self.last_session_time
        event.confirmed_start_frame = None
        event.confirm_frame = None
        event.candidate_frames = 0
        event.fusion_consecutive_frames = 0
        event.copulation_consecutive_frames = 0
        event.copulation_run_start_frame = None
        event.longest_copulation_run_start_frame = None
        event.longest_copulation_run_length = 0

    def _release_lineages_for_mating(self, mating) -> None:
        """Release surviving aliases when their host is definitively finalized."""
        for event_id, host in list(getattr(self, "_candidate_lineage", {}).items()):
            if host is mating:
                self._release_candidate_lineage(event_id, reset_event=True)

    def _event_comotion_ok(self, event) -> bool:
        """Veto a confirmation only when recent both-visible motion PROVES the two flies
        move independently (a clump). Insufficient data => not a veto."""
        if not config.REQUIRE_COMOTION:
            return True
        window = self._comotion_windows.get(event.event_id, [])
        ok, _ = comotion_ok(
            list(window), self.tracker.cfg.fly_length_px,
            gap_apart_fl=config.COMOTION_GAP_APART_FL,
            vel_div_max=config.COMOTION_VEL_DIV_MAX,
            moving_floor_fl=config.COMOTION_MOVING_FLOOR_FL,
            min_samples=config.COMOTION_MIN_SAMPLES,
        )
        return ok

    # ---------------------------------------------------------- confirmation
    def _run_confirmation(self, result, session_time: float, now: float) -> bool:
        """Promote persistent, co-motion-clean candidates to CONFIRMED -- optionally
        gated by the behavioral vibration test. Returns True if a mating was confirmed."""
        candidates = [
            e for e in result.active_events
            if e.event_id not in self._event_map and e.event_id not in self._suppressed_event_ids
        ]
        mating_just_confirmed = False

        if self.verify_enabled:
            # Feed the vibration coordinator strict evidence for ripe (persistent) pairs;
            # also keep feeding pairs already mid-test so a momentary dip doesn't reset.
            tracked = set(self.vib_coordinator.active_event_ids())
            evidence = {}
            for event in candidates:
                persistent = self.persistence_gate.is_persistent(event.event_id)
                if persistent or event.event_id in tracked:
                    evidence[event.event_id] = (
                        self._event_has_box(event) and self._event_comotion_ok(event)
                    )
            vib = self.vib_coordinator.update(now, evidence)
            self._vibration_fire_pending = self._vibration_fire_pending or vib.fire_now
            by_id = {e.event_id: e for e in result.active_events}
            for eid in vib.newly_confirmed:
                event = by_id.get(eid)
                if event is not None:
                    mating_just_confirmed = (
                        self._promote(event, session_time, result) or mating_just_confirmed
                    )
        else:
            for event in candidates:
                if (self.persistence_gate.is_persistent(event.event_id)
                        and self._event_comotion_ok(event)):
                    mating_just_confirmed = (
                        self._promote(event, session_time, result) or mating_just_confirmed
                    )

        return mating_just_confirmed

    def _promote(self, event, session_time: float, result=None) -> bool:
        """Stamp the tracker event CONFIRMED (so anchoring/continuity engage) and create
        the 3_5-compatible MatingEvent with a retroactive start at pair-box onset."""
        transition_host = self._transition_host_for_candidate(event, session_time)
        if transition_host is not None and result is not None:
            previous_mating = self._event_map.get(transition_host.event_id)
            transition_time = self._candidate_start_session_time(event, session_time)
            if previous_mating is not None:
                successor_app_id = self.mating_counter + 1
                previous_mating.transition_successor_app_id = successor_app_id
                self._transition_origins[event.event_id] = previous_mating.event_id
                self._end_confirmed_event(
                    transition_host,
                    result,
                    transition_time,
                    "ended (superseded by persistent separate pair)",
                    allow_rejoin=False,
                )
                self.logger.info(
                    "V7 separate-pair transition accepted: app_id=%s ended at %.1fs; "
                    "event=%s becomes app_id=%s",
                    previous_mating.event_id,
                    transition_time,
                    event.event_id,
                    successor_app_id,
                )
            getattr(self, "_transition_candidate_hosts", {}).pop(event.event_id, None)
        if config.PAIR_ONLY and config.PAIR_ONLY_EXCLUSIVE_CONFIRMATION:
            for active in self.tracker.active_events.values():
                if active.event_id == event.event_id:
                    continue
                if active.state == EventState.CONFIRMED and active.event_id in self._event_map:
                    return False
        # Suppress a candidate born during an existing mating before changing its
        # tracker state. Otherwise downstream tracking would treat a rejected
        # duplicate as a real confirmed event.
        if config.SUPPRESS_CONCURRENT_ONSET and event.event_id in self._overlapped_confirmed:
            self._suppressed_event_ids.add(event.event_id)
            self.logger.info("V7 concurrent candidate suppressed (one male, no two matings at once): "
                             "event=%s was born during an active mating -> not a new count", event.event_id)
            return False
        if config.MERGE_OVERLAPPING and self._overlapping_active_mating(event) is not None:
            self._suppressed_event_ids.add(event.event_id)
            self.logger.info(
                "V7 overlapping mating suppressed before confirmation: event=%s",
                event.event_id,
            )
            return False
        event.state = EventState.CONFIRMED
        event.confirm_frame = self.frame_count
        if event.confirmed_start_frame is None:
            event.confirmed_start_frame = event.start_frame
        self._create_mating_event(event, session_time)
        return event.event_id in self._event_map

    def _overlapping_active_mating(self, v_event):
        """Return the active mating duplicated by a nearby confirming event.

        Location identifies a possible host. Positive separation means a real
        dismount occurred and allows the new event to count independently.
        """
        new_pos = self._event_reference_center(v_event)
        if new_pos is None:
            return None
        reach = config.MERGE_OVERLAPPING_FL * self.fly_length
        for eid, mating in self._event_map.items():
            if eid in self._finalized_event_ids:
                continue
            active = self.tracker.active_events.get(eid)
            if active is None or active.state != EventState.CONFIRMED:
                continue
            # A real observed separation takes priority over proximity or gap length.
            if self._separation_seen.get(mating.event_id):
                continue
            ref = self._event_reference_center(active)
            if ref is None:
                continue
            if math.hypot(new_pos[0] - ref[0], new_pos[1] - ref[1]) <= reach:
                return mating
        return None

    def _track_separation_evidence(self, result) -> None:
        """Guard 1 support (ID-INDEPENDENT): latch, per active confirmed mating, whether two fly
        tracks near its location have moved clearly apart -- positive evidence the flies actually
        separated (a real dismount) rather than the box merely flickering. Reuses the same
        candidate-pair and edge-distance threshold the exit uses (exit_pair_edge_distance_fl),
        over a short sustain to reject single-frame jitter. Never uses fly ids."""
        if not config.MERGE_OVERLAPPING:
            return
        apart_fl = self.tracker.cfg.exit_pair_edge_distance_fl
        need = max(1, config.MERGE_SEPARATION_MIN_FRAMES)
        for event in result.active_events:
            eid = event.event_id
            mating = self._event_map.get(eid)
            if mating is None or eid in self._finalized_event_ids:
                continue
            key = mating.event_id
            if self._stimulus_hard_locked(mating, self.last_session_time):
                self._merge_apart_frames[key] = 0
                continue
            if self._separation_seen.get(key):
                continue
            pair = self._candidate_dismount_pair(event)
            apart = False
            if pair is not None:
                fly_a, fly_b = pair
                edge_fl = _bbox_edge_distance(fly_a.bbox, fly_b.bbox) / max(1e-6, self.fly_length)
                apart = edge_fl >= apart_fl
            if apart:
                self._merge_apart_frames[key] = self._merge_apart_frames.get(key, 0) + 1
                if self._merge_apart_frames[key] >= need:
                    self._separation_seen[key] = True
            else:
                self._merge_apart_frames[key] = 0

    def _log_merge_diag(self, v_event) -> None:
        """Log nearby active and pending events before counting a new mating."""
        new_pos = getattr(v_event, "last_centroid", None) or self._event_reference_center(v_event)
        if new_pos is None:
            self.logger.info("  [merge-diag] new event=%s: no reference centroid", v_event.event_id)
            return
        found = False
        for eid, rec in self._pending_end.items():
            c = rec.get("centroid")
            if not c:
                continue
            found = True
            app_id = rec["mating"].event_id
            dist_fl = math.hypot(new_pos[0] - c[0], new_pos[1] - c[1]) / max(1e-6, self.fly_length)
            self.logger.info(
                "  [merge-diag] new event=%s vs PENDING app_id=%s: dist=%.2f FL, separation_seen=%s "
                "(rejoin reach tight=%.1f / wide=%.1f FL)", v_event.event_id, app_id, dist_fl,
                self._separation_seen.get(app_id, False), config.REJOIN_DISTANCE_FL,
                config.SAME_MATING_REACQUIRE_FL)
        for eid, mating in list(self._event_map.items()):
            active = self.tracker.active_events.get(eid)
            if active is None:
                continue
            ref = self._event_reference_center(active)
            if ref is None:
                continue
            found = True
            dist_fl = math.hypot(new_pos[0] - ref[0], new_pos[1] - ref[1]) / max(1e-6, self.fly_length)
            self.logger.info(
                "  [merge-diag] new event=%s vs ACTIVE app_id=%s: dist=%.2f FL, separation_seen=%s",
                v_event.event_id, mating.event_id, dist_fl, self._separation_seen.get(mating.event_id, False))
        if not found:
            self.logger.info("  [merge-diag] new event=%s: nothing pending/active nearby to merge into",
                             v_event.event_id)

    def _create_mating_event(self, v_event, session_time: float):
        """Create one application mating from a newly confirmed tracker event.

        The stored onset is the first candidate frame that ultimately confirmed,
        not the later confirmation frame. Concurrent or overlapping tracker
        identities may be suppressed before a new application event is created.
        """
        # A nearby overlap without separation belongs to the existing application
        # mating, regardless of the tracker IDs involved.
        if config.MERGE_OVERLAPPING:
            host = self._overlapping_active_mating(v_event)
            if host is not None:
                self._suppressed_event_ids.add(v_event.event_id)
                self.logger.info(
                    "V7 overlapping mating suppressed (id-independent merge): "
                    "event=%s folds into app_id=%s", v_event.event_id, host.event_id,
                )
                return
        # In the one-male rig, a candidate whose onset overlaps an active mating
        # cannot become a second simultaneous count.
        if config.SUPPRESS_CONCURRENT_ONSET and v_event.event_id in self._overlapped_confirmed:
            self._suppressed_event_ids.add(v_event.event_id)
            self.logger.info(
                "V7 concurrent candidate suppressed (one male, no two matings at once): event=%s "
                "was born during an active mating -> not a new count", v_event.event_id)
            return
        self._log_merge_diag(v_event)   # why wasn't this folded into a nearby mating?
        self.mating_counter += 1
        # Canonical onset: the timestamp of the first pair candidate that ultimately passed
        # confirmation. The tracker records it when the candidate begins, so it is more accurate
        # than inferring backward from the configured FPS if processing is uneven.
        start_frame = (
            v_event.confirmed_start_frame
            if v_event.confirmed_start_frame is not None
            else v_event.start_frame
        )
        start_timestamp = getattr(v_event, "start_timestamp", None)
        if start_timestamp is not None and math.isfinite(float(start_timestamp)):
            adjusted_start = min(session_time, max(0.0, float(start_timestamp)))
        else:
            frames_since_start = max(0, self.frame_count - int(start_frame))
            adjusted_start = max(
                0.0,
                session_time - frames_since_start / max(1, self.camera_fps),
            )

        summary = event_to_dict(v_event, self.tracker.cfg)
        # event_to_dict retains a geometry-only sustained-run onset for diagnostics. The live
        # application, its GUI duration, and its session artifacts must instead agree on the first
        # candidate of the event that was actually confirmed.
        summary["diagnostic_mating_start_frame"] = summary.get("mating_start_frame")
        summary["diagnostic_onset_source"] = summary.get("onset_source")
        summary["mating_start_frame"] = start_frame
        summary["start_frame"] = start_frame
        summary["onset_source"] = "first_candidate_of_confirmed_mating"
        summary["onset_time_s"] = adjusted_start
        summary["confirm_time_s"] = session_time
        confirmation_time_real = datetime.now()
        onset_time_real = confirmation_time_real - timedelta(
            seconds=max(0.0, session_time - adjusted_start)
        )

        mating = MatingEvent(
            event_id=self.mating_counter,
            start_time_session=adjusted_start,
            start_time_real=onset_time_real,
            confirmation_time_real=confirmation_time_real,
            scheduled_punishments=[
                ScheduledPunishment(time_into_mating_seconds=t)
                for t in self.punishment_timepoints
            ],
            lineage_id=self.mating_counter,
            tracker_event_history=[v_event.event_id],
            transition_from_app_id=self._transition_origins.pop(v_event.event_id, None),
        )
        mating.v_event_id = v_event.event_id
        mating.v_summary = summary
        self._event_map[v_event.event_id] = mating
        self._event_order.append(v_event.event_id)
        self._movement_bins[v_event.event_id] = []
        self._bin_distance_px[v_event.event_id] = 0.0
        self._bin_start_session_time[v_event.event_id] = session_time
        self._mating_blob_anchor[v_event.event_id] = v_event.blob_id

        for block in self.optogenetic_blocks:
            block.started = False
            block.start_session_time = None
            block.skipped_reason = None

        confirm_t = session_time
        self.logger.info(
            ">>> MATING CONFIRMED  -  #%s this session  |  confirmed at %s, onset %s (frame %s)  "
            "[event=%s confirm_frame=%s]",
            self.mating_counter, _fmt_mmss(confirm_t), _fmt_mmss(adjusted_start), start_frame,
            v_event.event_id, v_event.confirm_frame,
        )

    # --------------------------------------------------------------- anchor
    def _anchor_confirmed_mating_blobs(self, result) -> None:
        """Once CONFIRMED, lock the pair-box id to one anchor and keep it while the box
        track survives (ByteTrack bridges brief dropout); re-acquire the nearest visible
        box only if the anchor is truly gone -- without stealing another mating's box."""
        radius = config.BLOB_REACQUIRE_FL * self.fly_length
        taken = {bid for eid, bid in self._mating_blob_anchor.items() if eid in self._event_map}
        for event in result.active_events:
            if event.event_id not in self._event_map:
                continue
            anchor = self._mating_blob_anchor.get(event.event_id)
            if anchor is not None and anchor in self.tracker.blob_tracks:
                event.blob_id = anchor
                continue
            ref = event.last_centroid
            if ref is None and event.blob_id in self.tracker.blob_tracks:
                ref = self.tracker.blob_tracks[event.blob_id].center
            best_id, best_d, best_source = None, None, None
            if ref is not None:
                for bid, blob in self.tracker.blob_tracks.items():
                    if not blob.visible or (bid in taken and bid != anchor):
                        continue
                    d = math.hypot(blob.center[0] - ref[0], blob.center[1] - ref[1])
                    if d <= radius and (best_d is None or d < best_d):
                        best_id, best_d = bid, d
            if best_id is not None:
                self._mating_blob_anchor[event.event_id] = best_id
                event.blob_id = best_id
                taken.add(best_id)
            elif anchor is not None:
                event.blob_id = anchor

    def _update_current_mating(self):
        """Select the earliest active confirmed mating for single-pair GUI actions."""
        active_ids = [
            e.event_id for e in self.tracker.active_events.values()
            if e.state == EventState.CONFIRMED and e.event_id in self._event_map
        ]
        if not active_ids:
            self.current_mating = None
            return
        active_ids.sort(key=lambda eid: self._event_map[eid].start_time_session)
        self.current_mating = self._event_map[active_ids[0]]

    # ------------------------------------------------------------- movement
    def _update_active_movement(self, active_events, session_time: float):
        """Accumulate centroid distance and feed active post-punishment trackers."""
        for event in active_events:
            if event.event_id not in self._event_map or event.last_centroid is None:
                continue
            mating = self._event_map[event.event_id]
            center = (int(event.last_centroid[0]), int(event.last_centroid[1]))
            mating.centroid_history.append((session_time, center))
            last = self._last_positions.get(event.event_id)
            if last is not None:
                movement_px = math.hypot(center[0] - last[0], center[1] - last[1])
                mating.total_movement_pixels += movement_px
                self._bin_distance_px[event.event_id] += movement_px
            self._last_positions[event.event_id] = center
            self._update_bins(event.event_id, mating, session_time)
            for tracker in self.active_post_punishment_trackers:
                if not tracker.tracking_complete:
                    tracker.add_movement(session_time, center, self.pixels_per_mm)
        self.active_post_punishment_trackers = [
            t for t in self.active_post_punishment_trackers if not t.tracking_complete
        ]

    def _update_bins(self, event_id: str, mating, session_time: float):
        """Close one movement bin when its configured duration has elapsed."""
        bin_start = self._bin_start_session_time.get(event_id)
        if bin_start is None:
            self._bin_start_session_time[event_id] = session_time
            return
        if session_time - bin_start < config.MOVEMENT_BIN_SECONDS:
            return
        bin_start_mating = bin_start - mating.start_time_session
        bin_end_mating = session_time - mating.start_time_session
        has_punishment = False
        for sp in mating.scheduled_punishments:
            if sp.delivered and sp.delivery_session_time:
                punish_time = sp.delivery_session_time - mating.start_time_session
                if bin_start_mating <= punish_time <= bin_end_mating:
                    has_punishment = True
                    break
        self._movement_bins[event_id].append({
            "start_s": bin_start_mating,
            "end_s": bin_end_mating,
            "distance_mm": self._bin_distance_px[event_id] / self.pixels_per_mm if self.pixels_per_mm > 0 else 0,
            "has_punishment": has_punishment,
        })
        self._bin_distance_px[event_id] = 0.0
        self._bin_start_session_time[event_id] = session_time

    # ----------------------------------------------------------------- exit
    def _sustain_box_near(self, center, reach_px) -> bool:
        """Return whether a sustain-grade box is near the tracked position."""
        for b in self._sustain_boxes:
            if math.hypot(b.center[0] - center[0], b.center[1] - center[1]) <= reach_px:
                return True
        return False

    def _coverage_end_reached(self, event_id, present) -> bool:
        """Update rolling pair coverage and report whether it crossed the end threshold."""
        win = self._coverage_windows.get(event_id)
        if win is None:
            win = deque([True] * self._pair_end_window_frames, maxlen=self._pair_end_window_frames)
            self._coverage_windows[event_id] = win
        win.append(bool(present))
        return (sum(win) / len(win)) < config.PAIR_END_FRACTION

    def _post_stimulus_rejoin_deadline(self, mating) -> float:
        """Return the extended rejoin deadline for a stimulated mating."""
        if mating is None or config.POST_STIMULUS_CONTINUITY_SECONDS <= 0.0:
            return 0.0
        return self._post_stimulus_rejoin_until.get(mating.event_id, 0.0)

    def _stimulus_hard_lock_deadline(self, mating) -> float:
        """Return the short no-end deadline covering an active stimulus bout."""
        if mating is None:
            return 0.0
        return self._stimulus_hard_lock_until.get(mating.event_id, 0.0)

    def _stimulus_hard_locked(self, mating, session_time: float) -> bool:
        """Return whether stimulus protection currently blocks event end logic."""
        if not config.STIMULUS_HARD_LOCK_ENABLED:
            return False
        return session_time < self._stimulus_hard_lock_deadline(mating)

    def _set_stimulus_hard_lock(self, mating, deadline: float,
                                allow_shorten: bool = False) -> float:
        """Store a hard-lock deadline on the mating and every mapped tracker event."""
        if mating is None or not config.STIMULUS_HARD_LOCK_ENABLED:
            return 0.0
        previous = self._stimulus_hard_lock_until.get(mating.event_id, 0.0)
        lock_until = float(deadline) if allow_shorten else max(previous, float(deadline))
        self._stimulus_hard_lock_until[mating.event_id] = lock_until
        for event_id, mapped_mating in self._event_map.items():
            if mapped_mating is not mating:
                continue
            event = self.tracker.active_events.get(event_id)
            if event is not None:
                event.stimulus_lock_until = (
                    lock_until
                    if allow_shorten else max(event.stimulus_lock_until, lock_until)
                )
        return lock_until

    def _arm_stimulus_hard_lock(self, mating, session_time: float,
                                stimulus_duration_seconds: float, source: str) -> float:
        """Protect one mating for the planned stimulus duration plus padding."""
        if not config.STIMULUS_HARD_LOCK_ENABLED:
            return 0.0
        duration = max(0.0, float(stimulus_duration_seconds))
        deadline = session_time + duration + config.POST_STIMULUS_HARD_LOCK_PADDING_SECONDS
        lock_until = self._set_stimulus_hard_lock(mating, deadline)
        self._separation_seen.pop(mating.event_id, None)
        self._merge_apart_frames[mating.event_id] = 0
        self.logger.info(
            "V7 stimulus hard lock armed: app_id=%s source=%s duration_s=%.2f padding_s=%.2f until_s=%.2f",
            mating.event_id, source, duration,
            config.POST_STIMULUS_HARD_LOCK_PADDING_SECONDS, lock_until,
        )
        return lock_until

    def _hold_confirmed_event_during_stimulus(self, event, mating) -> None:
        """Clear end evidence while the relay or light may be moving the pair."""
        event_id = event.event_id
        self._box_absent_frames[event_id] = 0
        self._separation_frames[event_id] = 0
        self._members_lost_frames[event_id] = 0
        self._dismount_windows.pop(event_id, None)
        self._dismount_diverged.pop(event_id, None)
        self._divergence_state.pop(event_id, None)
        self._merge_apart_frames[mating.event_id] = 0

    def _arm_post_stimulus_rejoin_protection(self, mating, session_time: float, source: str) -> None:
        """Extend the bounded rejoin window after a delivered or resumed stimulus."""
        if mating is None or config.POST_STIMULUS_CONTINUITY_SECONDS <= 0.0:
            return
        rejoin_until = session_time + config.POST_STIMULUS_CONTINUITY_SECONDS
        previous = self._post_stimulus_rejoin_until.get(mating.event_id, 0.0)
        self._post_stimulus_rejoin_until[mating.event_id] = max(previous, rejoin_until)
        self.logger.info(
            "V7 post-stimulus rejoin protection armed: app_id=%s source=%s rejoin_s=%.1f",
            mating.event_id, source, config.POST_STIMULUS_CONTINUITY_SECONDS,
        )

    def _check_confirmed_exits(self, result, session_time: float) -> None:
        """A CONFIRMED mating ends only after offset hysteresis.

        Legacy mode keeps the shipped behavior: box-gone plus either observed
        separation or the members-lost orphan branch. Opt-in strict mode removes
        members_lost as a separation proxy and requires positive separation /
        divergence evidence, with a generous max-duration timeout as a backstop.

          (1) the pair-box has been gone for END_GRACE consecutive frames, AND
          (2) the two flies are observed clearly separated, co-motion proves they
              moved apart, or strict mode sees identity-free divergence.

        Box-absence alone never ends a mating (the model blinks); separation alone
        never ends it (flies drift while mounted). Then REJOIN grace applies."""
        exit_px = self.tracker.cfg.exit_pair_edge_distance_fl * self.tracker.cfg.fly_length_px
        sep_needed = max(1, self.tracker.cfg.exit_confirm_frames)
        for event in list(result.active_events):
            if event.event_id not in self._event_map:
                continue
            mating = self._event_map[event.event_id]
            if self._stimulus_hard_locked(mating, session_time):
                self._hold_confirmed_event_during_stimulus(event, mating)
                continue

            if config.PAIR_ONLY:
                # Pair-only mode has no individual-fly separation signal. Check for
                # a box near the tracked position rather than trusting one detector ID.
                box_here = self._event_has_live_pair_evidence(event)

                if config.PAIR_COVERAGE_END:
                    # The rolling coverage rule replaces consecutive absence when enabled.
                    if self._coverage_end_reached(event.event_id, box_here):
                        self._end_confirmed_event(event, result, session_time,
                                                  "ended (coverage, pair-only)")
                    continue

                # Otherwise, use consecutive absence followed by normal rejoin handling.
                if box_here:
                    self._box_absent_frames[event.event_id] = 0
                else:
                    self._box_absent_frames[event.event_id] = self._box_absent_frames.get(event.event_id, 0) + 1
                    if self._box_absent_frames[event.event_id] >= self._end_grace_frames:
                        self._end_confirmed_event(event, result, session_time, "ended (box gone, pair-only)")
                continue

            # The optional divergence signal is independent of the box-loss path.
            if config.END_ON_DIVERGENCE:
                mating = self._event_map[event.event_id]
                if self._divergence_end_reached(event):
                    mating.divergence_end_time_session = session_time
                    self._end_confirmed_event(
                        event, result, session_time, "ended (positive divergence)"
                    )
                    continue
                if (config.END_ON_DIVERGENCE_MAX_DURATION_SECONDS > 0
                        and session_time - mating.start_time_session
                        >= config.END_ON_DIVERGENCE_MAX_DURATION_SECONDS):
                    self._end_confirmed_event(
                        event, result, session_time,
                        "ended (divergence timeout, low confidence)", allow_rejoin=False,
                    )
                    continue

            has_box = self._event_has_box(event)
            if has_box:
                self._box_absent_frames[event.event_id] = 0
                self._dismount_windows.pop(event.event_id, None)
                self._dismount_diverged.pop(event.event_id, None)
            else:
                self._box_absent_frames[event.event_id] = self._box_absent_frames.get(event.event_id, 0) + 1

            fly_a = self.tracker.fly_tracks.get(event.fly_a_id)
            fly_b = self.tracker.fly_tracks.get(event.fly_b_id)
            observed_apart = (
                fly_a is not None and fly_b is not None
                and fly_a.visible and fly_b.visible
                and _bbox_edge_distance(fly_a.bbox, fly_b.bbox) > exit_px
            )
            if observed_apart:
                self._separation_frames[event.event_id] = self._separation_frames.get(event.event_id, 0) + 1
            else:
                self._separation_frames[event.event_id] = 0

            members_visible = (fly_a is not None and fly_a.visible) or (fly_b is not None and fly_b.visible)
            if members_visible:
                self._members_lost_frames[event.event_id] = 0
            else:
                self._members_lost_frames[event.event_id] = self._members_lost_frames.get(event.event_id, 0) + 1

            comotion_proves_apart = not self._event_comotion_ok(event)
            identity_free_divergence = self._update_identity_free_dismount_evidence(event, has_box)
            separation_observed = (
                self._separation_frames[event.event_id] >= sep_needed
                or comotion_proves_apart
                or identity_free_divergence
            )
            box_gone = self._box_absent_frames[event.event_id] >= self._end_grace_frames
            # orphan: members re-IDed away so separation can never register -> box-gone alone ends it
            members_lost = self._members_lost_frames[event.event_id] >= self._members_lost_frames_needed
            timeout = self._dismount_timeout_reached(event, session_time)

            if timeout:
                self._end_confirmed_event(
                    event, result, session_time, "ended (max duration timeout)", allow_rejoin=False
                )
            elif config.STRICT_DISMOUNT_EXIT:
                if box_gone and separation_observed:
                    reason = (
                        "ended (box gone + identity-free divergence)"
                        if identity_free_divergence
                        else "ended (box gone + separated)"
                    )
                    self._end_confirmed_event(event, result, session_time, reason)
            elif box_gone and (separation_observed or members_lost):
                reason = (
                    "ended (box gone + separated)"
                    if separation_observed
                    else "ended (box gone + members lost)"
                )
                self._end_confirmed_event(event, result, session_time, reason)

    def _event_reference_center(self, event):
        """Return the best available recent center for an event."""
        if event.last_centroid is not None:
            return event.last_centroid
        mating = self._event_map.get(event.event_id)
        if mating is not None and mating.centroid_history:
            return mating.centroid_history[-1][1]
        anchor = self._mating_blob_anchor.get(event.event_id)
        if anchor is not None and anchor in self.tracker.blob_tracks:
            return self.tracker.blob_tracks[anchor].center
        return None

    def _candidate_dismount_pair(self, event):
        """Find the two visible fly tracks nearest an ending event's center."""
        ref = self._event_reference_center(event)
        if ref is None:
            return None
        radius = max(config.REJOIN_DISTANCE_FL, config.BLOB_REACQUIRE_FL) * self.fly_length
        visible = [
            track for track in self.tracker.fly_tracks.values()
            if track.visible and math.hypot(track.center[0] - ref[0], track.center[1] - ref[1]) <= radius
        ]
        if len(visible) < 2:
            return None

        best = None
        best_midpoint_distance = None
        for i, fly_a in enumerate(visible):
            for fly_b in visible[i + 1:]:
                mid = ((fly_a.center[0] + fly_b.center[0]) / 2.0,
                       (fly_a.center[1] + fly_b.center[1]) / 2.0)
                d_mid = math.hypot(mid[0] - ref[0], mid[1] - ref[1])
                if best_midpoint_distance is None or d_mid < best_midpoint_distance:
                    best = (fly_a, fly_b)
                    best_midpoint_distance = d_mid
        return best

    def _update_identity_free_dismount_evidence(self, event, has_box: bool) -> bool:
        """Latch positive post-box-loss divergence without depending on original fly ids."""
        if not config.STRICT_DISMOUNT_EXIT:
            return False
        if has_box:
            return False
        if self._dismount_diverged.get(event.event_id, False):
            return True

        pair = self._candidate_dismount_pair(event)
        if pair is None:
            return False

        fly_a, fly_b = pair
        distance_fl = math.hypot(
            fly_a.center[0] - fly_b.center[0],
            fly_a.center[1] - fly_b.center[1],
        ) / max(1e-6, self.fly_length)
        edge_distance_fl = _bbox_edge_distance(fly_a.bbox, fly_b.bbox) / max(1e-6, self.fly_length)
        window = self._dismount_windows.setdefault(event.event_id, [])
        window.append({
            "frame": self.frame_count,
            "distance_fl": distance_fl,
            "edge_distance_fl": edge_distance_fl,
            "fly_ids": (fly_a.track_id, fly_b.track_id),
        })
        cutoff = self.frame_count - self._dismount_window_frames
        window[:] = [sample for sample in window if sample["frame"] > cutoff]

        if self._window_proves_divergence(window):
            self._dismount_diverged[event.event_id] = True
            return True
        return False

    def _window_proves_divergence(self, window: List[dict]) -> bool:
        """Return whether a sampled fly pair moved apart far and fast enough."""
        if len(window) < config.DISMOUNT_DIVERGENCE_MIN_SAMPLES:
            return False
        samples = sorted(window, key=lambda sample: sample["frame"])
        best = None
        start_close_fl = self.tracker.cfg.candidate_pair_edge_distance_fl
        for i, start in enumerate(samples[:-1]):
            if start["edge_distance_fl"] > start_close_fl:
                continue
            for end in samples[i + 1:]:
                delta_fl = end["distance_fl"] - start["distance_fl"]
                if delta_fl <= 0:
                    continue
                frame_delta = max(1, end["frame"] - start["frame"])
                velocity_fl_s = delta_fl / (frame_delta / max(1.0, float(self.camera_fps)))
                candidate = (delta_fl, velocity_fl_s, end)
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best is None:
            return False
        delta_fl, velocity_fl_s, end = best
        return (
            end["edge_distance_fl"] >= self.tracker.cfg.exit_pair_edge_distance_fl
            and delta_fl >= config.DISMOUNT_DIVERGENCE_MIN_DELTA_FL
            and velocity_fl_s >= config.DISMOUNT_DIVERGENCE_MIN_VELOCITY_FL_S
        )

    def _divergence_end_reached(self, event) -> bool:
        """Return whether the event's two tracked members prove a dismount.

        Both original member tracks must be visible. The method never substitutes
        a nearby bystander for a missing member. The two tracks must first be seen
        together, then move apart for the configured debounce window.
        """
        state = self._divergence_state.get(event.event_id)
        # Count nearby tracks for the diagnostic log only.
        ref = self._event_reference_center(event)
        near_radius = max(config.REJOIN_DISTANCE_FL, config.BLOB_REACQUIRE_FL) * self.fly_length
        tracks_near = 0 if ref is None else sum(
            1 for t in self.tracker.fly_tracks.values()
            if t.visible and math.hypot(t.center[0] - ref[0], t.center[1] - ref[1]) <= near_radius
        )

        # Only the event's original member tracks may establish separation.
        fly_a = self.tracker.fly_tracks.get(event.fly_a_id)
        fly_b = self.tracker.fly_tracks.get(event.fly_b_id)
        both_members_seen = (
            fly_a is not None and fly_b is not None and fly_a.visible and fly_b.visible
        )
        if not both_members_seen:
            # Missing or coasting members provide no usable separation measurement.
            if state is not None:
                state["apart_frames"] = 0
            self._log_divergence_decision(
                event, "member_missing", tracks_near=tracks_near, cand_ids=None,
                separation_fl=None, apart_frames=(state or {}).get("apart_frames", 0),
                seen_close=(state or {}).get("seen_close", False))
            return False

        ids = tuple(sorted((fly_a.track_id, fly_b.track_id)))
        separation_fl = _bbox_edge_distance(fly_a.bbox, fly_b.bbox) / max(1e-6, self.fly_length)
        if state is None or state["ids"] != ids:
            state = {"ids": ids, "seen_close": False, "apart_frames": 0, "start_fl": separation_fl}
            self._divergence_state[event.event_id] = state
        close_fl = self.tracker.cfg.candidate_pair_edge_distance_fl
        if separation_fl <= close_fl:
            state["seen_close"] = True
            state["apart_frames"] = 0
            state["start_fl"] = separation_fl
            self._log_divergence_decision(
                event, "together", tracks_near=tracks_near, cand_ids=ids,
                separation_fl=separation_fl, apart_frames=0, seen_close=True)
            return False
        if not state["seen_close"]:
            self._log_divergence_decision(
                event, "not_seen_close", tracks_near=tracks_near, cand_ids=ids,
                separation_fl=separation_fl, apart_frames=state["apart_frames"], seen_close=False)
            return False
        if separation_fl >= config.END_ON_DIVERGENCE_SEPARATION_FL and separation_fl > state["start_fl"]:
            state["apart_frames"] += 1
        else:
            state["apart_frames"] = 0
        apart_sustained = state["apart_frames"] >= self._divergence_end_frames

        # Before the minimum age, only a very large split may override the guard.
        start_frame = getattr(event, "confirmed_start_frame", None) or getattr(event, "start_frame", self.frame_count)
        elapsed_s = (self.frame_count - int(start_frame)) / max(1, self.camera_fps)
        before_min = (config.END_ON_DIVERGENCE_MIN_MATING_SECONDS > 0.0
                      and elapsed_s < config.END_ON_DIVERGENCE_MIN_MATING_SECONDS)
        strong_split = separation_fl >= config.END_ON_DIVERGENCE_STRONG_SEPARATION_FL
        suppressed_early = before_min and not strong_split

        fired = apart_sustained and not suppressed_early
        decision = "FIRE" if fired else ("too_early" if (apart_sustained and suppressed_early) else "accruing")
        self._log_divergence_decision(
            event, decision, tracks_near=tracks_near, cand_ids=ids,
            separation_fl=separation_fl, apart_frames=state["apart_frames"], seen_close=True)
        return fired

    def _log_divergence_decision(self, event, decision, *, tracks_near, cand_ids,
                                 separation_fl, apart_frames, seen_close) -> None:
        """Diagnostic only: log the state behind every END_ON_DIVERGENCE decision so a
        false fire (e.g. a fly-tracker ID dropout misread as separation) can be
        confirmed against hand-scoring. Reads existing state only; never affects the
        exit, thresholds, or rejoin. `member_status` reads FlyTrack.missed_frames:
        "seen" = detected this frame, "missedN" = coasting N frames (dropout),
        "gone" = track deleted."""
        start_frame = getattr(event, "confirmed_start_frame", None) or getattr(event, "start_frame", self.frame_count)
        elapsed_s = (self.frame_count - int(start_frame)) / max(1, self.camera_fps)
        a_id = getattr(event, "fly_a_id", None)
        b_id = getattr(event, "fly_b_id", None)

        def _member_status(tid):
            """Describe whether one original member is seen, coasting, or gone."""
            track = self.tracker.fly_tracks.get(tid)
            if track is None:
                return "gone"
            return "seen" if track.missed_frames == 0 else "missed%d" % track.missed_frames

        self.logger.info(
            "DIVERGENCE-DECISION event=%s frame=%s elapsed_s=%.1f decision=%s "
            "tracks_near=%s cand_ids=%s members=(%s,%s) member_status=(%s,%s) "
            "separation_fl=%s sep_threshold_fl=%.2f apart_frames=%s/%s seen_close=%s",
            event.event_id, self.frame_count, elapsed_s, decision, tracks_near, cand_ids,
            a_id, b_id, _member_status(a_id), _member_status(b_id),
            ("%.2f" % separation_fl) if separation_fl is not None else "NA",
            config.END_ON_DIVERGENCE_SEPARATION_FL, apart_frames, self._divergence_end_frames,
            seen_close,
        )

    def _dismount_timeout_reached(self, event, session_time: float) -> bool:
        """Return whether strict dismount mode reached its maximum event duration."""
        if not config.STRICT_DISMOUNT_EXIT or config.DISMOUNT_MAX_DURATION_SECONDS <= 0:
            return False
        mating = self._event_map.get(event.event_id)
        if mating is None:
            return False
        return (session_time - mating.start_time_session) >= config.DISMOUNT_MAX_DURATION_SECONDS

    def _end_confirmed_event(self, event, result, session_time: float,
                             reason: str = "ended (box gone + separated)",
                             allow_rejoin: bool = True) -> None:
        """Remove an active tracker event and either pend or finalize its mating."""
        mating = self._event_map.get(event.event_id)
        # mark the tracker event ended and move it out of active
        ended = self.tracker.active_events.pop(event.event_id, None)
        if ended is not None:
            ended.mark_ended(self.frame_count, session_time)
            self.tracker.completed_events.append(ended)
        result.active_events = [e for e in result.active_events if e.event_id != event.event_id]
        self._box_absent_frames.pop(event.event_id, None)
        self._coverage_windows.pop(event.event_id, None)
        self._stimulus_evidence_windows.pop(event.event_id, None)
        self._separation_frames.pop(event.event_id, None)
        self._members_lost_frames.pop(event.event_id, None)
        self._dismount_windows.pop(event.event_id, None)
        self._dismount_diverged.pop(event.event_id, None)
        self._divergence_state.pop(event.event_id, None)
        self._transition_host_absent_frames.pop(event.event_id, None)
        self.persistence_gate.drop_event(event.event_id)
        if self.verify_enabled:
            self.vib_coordinator.drop_event(event.event_id)
        if mating is None:
            return
        if allow_rejoin and config.REJOIN_SECONDS > 0.0:
            self._move_mating_to_pending(event, mating, session_time, reason)
        else:
            self._event_map.pop(event.event_id, None)
            if event.event_id in self._event_order:
                self._event_order.remove(event.event_id)
            self._finalize_mating(event.event_id, mating, session_time, reason)
        self.logger.info("V7 mating exit: event=%s frame=%s reason=%s",
                         event.event_id, self.frame_count, reason)

    def _move_mating_to_pending(self, event, mating, session_time: float, reason: str) -> None:
        """Preserve an observed end while waiting for a valid same-pair return."""
        centroid = None
        if mating.centroid_history:
            centroid = mating.centroid_history[-1][1]
        elif getattr(event, "last_centroid", None) is not None:
            centroid = (int(event.last_centroid[0]), int(event.last_centroid[1]))
        rejoin_until = max(
            session_time + config.REJOIN_SECONDS,
            self._post_stimulus_rejoin_deadline(mating),
        )
        self._pending_end[event.event_id] = {
            "mating": mating, "centroid": centroid, "ended_at": session_time, "reason": reason,
            "rejoin_until": rejoin_until,
        }
        self._pending_ids.add(event.event_id)
        # Remove the tracker key from the active map while retaining the application
        # mating in ``_pending_end`` for possible rejoin.
        self._event_map.pop(event.event_id, None)
        if event.event_id in self._event_order:
            self._event_order.remove(event.event_id)
        if rejoin_until > session_time + config.REJOIN_SECONDS:
            self.logger.info(
                "V7 post-stimulus dropout pending: app_id=%s observed_end_s=%.1f rejoin_until_s=%.1f",
                mating.event_id, session_time, rejoin_until,
            )

    def _resolve_pending_ends(self, session_time: float) -> None:
        """Finalize pending matings whose rejoin and candidate grace have expired."""
        for eid in list(self._pending_end):
            rec = self._pending_end[eid]
            rejoin_until = rec.get("rejoin_until", rec["ended_at"] + config.REJOIN_SECONDS)
            candidate_id = rec.get("rejoin_candidate_event_id")
            candidate_deadline = rec.get("rejoin_candidate_deadline")
            candidate = (
                self.tracker.active_events.get(candidate_id)
                if candidate_id is not None else None
            )
            if (candidate is not None and candidate.state != EventState.ENDED
                    and candidate_deadline is not None
                    and session_time <= candidate_deadline):
                continue
            if candidate_id is not None:
                rec.pop("rejoin_candidate_event_id", None)
                rec.pop("rejoin_candidate_deadline", None)
            if session_time >= rejoin_until:
                reason = rec.get("reason", "ended")
                self._finalize_mating(eid, rec["mating"], rec["ended_at"], f"{reason}; no rejoin")
                del self._pending_end[eid]
                self._pending_ids.discard(eid)

    def _apply_mating_rejoin(self, result, session_time: float) -> None:
        """A freshly re-persistent pair reappearing close to where a recorded mating just
        broke, within the rejoin window, is the SAME mating: same onset, same poke clock,
        no new count, no second vibration."""
        if config.REJOIN_SECONDS <= 0.0 or not self._pending_end:
            return
        tight = config.REJOIN_DISTANCE_FL * self.fly_length
        wide = max(tight, config.SAME_MATING_REACQUIRE_FL * self.fly_length)
        for event in result.active_events:
            if event.event_id in self._event_map:
                continue
            centroid = getattr(event, "last_centroid", None)
            is_persistent = self.persistence_gate.is_persistent(event.event_id)
            lineage_mating = getattr(self, "_candidate_lineage", {}).get(event.event_id)
            best_id, best_d = None, None
            for eid, rec in self._pending_end.items():
                rejoin_until = rec.get("rejoin_until", rec["ended_at"] + config.REJOIN_SECONDS)
                candidate_id = rec.get("rejoin_candidate_event_id")
                candidate_deadline = rec.get("rejoin_candidate_deadline")
                candidate_is_latched = candidate_id == event.event_id
                if candidate_is_latched:
                    if candidate_deadline is None or session_time > candidate_deadline:
                        continue
                elif session_time >= rejoin_until or candidate_id is not None:
                    continue
                # Strongest evidence: this tracker candidate was observed beside this exact mating
                # while the mating was still active. Its lineage is already bounded at capture time,
                # so later vibration displacement does not need to pass a second spatial test.
                if lineage_mating is rec["mating"]:
                    best_id, best_d, best_source = eid, -1.0, "captured lineage"
                    break
                if centroid is None or rec["centroid"] is None:
                    continue
                # Without observed separation, a wider radius may repair pair-box
                # drift. A real dismount keeps the ordinary tight radius.
                app_id = rec["mating"].event_id
                reach = tight
                if config.POSITION_AWARE_REJOIN and not self._separation_seen.get(app_id):
                    reach = wide
                # During post-stimulus continuity, use the temporary displacement
                # radius before confirmation can create a duplicate event.
                inside_post_stimulus_window = (
                    config.POST_STIMULUS_REACQUIRE_FL > 0.0
                    and session_time < self._post_stimulus_rejoin_deadline(rec["mating"])
                )
                if inside_post_stimulus_window:
                    reach = max(reach, config.POST_STIMULUS_REACQUIRE_FL * self.fly_length)
                # A replacement born almost immediately after an unseparated exit is also likely a
                # tracker handoff. Keep this fallback deliberately short and bounded: mating93 began
                # 1.6 s after the old tracker event and landed at 6.15 FL, only 0.15 FL beyond the
                # ordinary 6 FL limit.
                candidate_started_at = getattr(event, "start_timestamp", None)
                short_gap_handoff = (
                    config.REJOIN_SHORT_GAP_SECONDS > 0.0
                        and config.REJOIN_SHORT_GAP_REACQUIRE_FL > 0.0
                        and not self._separation_seen.get(app_id)
                        and candidate_started_at is not None
                        and math.isfinite(float(candidate_started_at))
                        and 0.0 <= float(candidate_started_at) - rec["ended_at"]
                        <= config.REJOIN_SHORT_GAP_SECONDS
                )
                if short_gap_handoff:
                    reach = max(reach, config.REJOIN_SHORT_GAP_REACQUIRE_FL * self.fly_length)
                d = math.hypot(centroid[0] - rec["centroid"][0], centroid[1] - rec["centroid"][1])
                if d <= reach and (best_d is None or d < best_d):
                    if inside_post_stimulus_window:
                        source = "post-stimulus displacement"
                    elif short_gap_handoff:
                        source = "short-gap tracker handoff"
                    else:
                        source = "ordinary spatial rejoin"
                    best_id, best_d, best_source = eid, d, source
            if best_id is not None:
                rec = self._pending_end[best_id]
                if is_persistent:
                    self._resume_mating(best_id, event, session_time, best_source)
                    continue
                if rec.get("rejoin_candidate_event_id") is None:
                    candidate_started_at = getattr(event, "start_timestamp", None)
                    if candidate_started_at is None or not math.isfinite(float(candidate_started_at)):
                        candidate_started_at = session_time
                    candidate_deadline = max(session_time, float(candidate_started_at)) + (
                        self._rejoin_confirmation_grace_seconds
                    )
                    rec["rejoin_candidate_event_id"] = event.event_id
                    rec["rejoin_candidate_deadline"] = candidate_deadline
                    self.logger.info(
                        "V7 rejoin candidate held: app_id=%s event=%s appeared before "
                        "deadline %.1f; awaiting persistence until %.1f",
                        rec["mating"].event_id,
                        event.event_id,
                        rec.get("rejoin_until", session_time),
                        candidate_deadline,
                    )

    def _resume_mating(self, old_id: str, event, session_time: float,
                       rejoin_source: Optional[str] = None) -> None:
        """Attach a persistent replacement tracker event to the same mating record."""
        rec = self._pending_end.pop(old_id, None)
        self._pending_ids.discard(old_id)
        if rec is None:
            return
        mating = rec["mating"]
        new_id = event.event_id
        self._release_candidate_lineage(new_id)
        # Re-key the same application mating onto its replacement tracker event.
        event.state = EventState.CONFIRMED
        event.confirm_frame = self.frame_count
        if event.confirmed_start_frame is None:
            event.confirmed_start_frame = event.start_frame
        mating.v_event_id = new_id
        if new_id not in mating.tracker_event_history:
            mating.tracker_event_history.append(new_id)
        self._event_map[new_id] = mating
        self._event_order.append(new_id)
        self._movement_bins[new_id] = self._movement_bins.pop(old_id, [])
        self._bin_distance_px[new_id] = self._bin_distance_px.pop(old_id, 0.0)
        self._bin_start_session_time[new_id] = session_time
        if old_id in self._last_positions:
            self._last_positions[new_id] = self._last_positions.pop(old_id)
        self._mating_blob_anchor.pop(old_id, None)
        self._mating_blob_anchor[new_id] = event.blob_id
        self._finalized_event_ids.add(old_id)
        getattr(self, "_transition_host_absent_frames", {}).pop(old_id, None)
        # A stimulus-displaced pair may drop out more than once while settling.
        # Re-arm continuity after each protected resume so a chained rebound keeps
        # the same application identity.
        was_stimulated = (
            session_time < self._post_stimulus_rejoin_deadline(mating)
            or (
                rejoin_source in {"captured lineage", "short-gap tracker handoff"}
                and any(bool(getattr(sp, "delivered", False)) for sp in mating.scheduled_punishments)
            )
        )
        if config.POST_STIMULUS_REACQUIRE_FL > 0.0 and was_stimulated:
            self._arm_post_stimulus_rejoin_protection(
                mating, session_time, "stimulated lineage reacquire"
            )
        self.logger.info(
            "... same pair resumed, NO new count: app_id=%s continues after a %.1fs gap "
            "(old=%s new=%s source=%s)", mating.event_id, session_time - rec["ended_at"],
            old_id, new_id, rejoin_source or "unspecified")

    def _finalize_mating(self, event_id: str, mating, session_time: float, reason: str):
        """Set final timing, validity metadata, movement, and skipped stimuli once."""
        if event_id in self._finalized_event_ids:
            return
        mating.end_time_session = session_time
        mating.end_time_real = datetime.now()
        mating.duration_seconds = mating.end_time_session - mating.start_time_session
        # record which end signal finalized this mating, for box-vs-divergence comparison
        if reason.startswith("session stopped"):
            mating.end_method = "session_stop"
        elif reason == "end of clip":
            mating.end_method = "clip_end"
        elif "positive divergence" in reason:
            mating.end_method = "divergence"
        elif "divergence timeout" in reason:
            mating.end_method = "divergence_timeout"
            mating.low_confidence_end = True
        elif "superseded by persistent separate pair" in reason:
            mating.end_method = "transition"
            mating.box_end_time_session = mating.end_time_session
            mating.end_time_real = mating.start_time_real + timedelta(
                seconds=max(0.0, mating.duration_seconds)
            )
        else:
            mating.end_method = "box"
            mating.box_end_time_session = mating.end_time_session
        if self.pixels_per_mm > 0:
            mating.total_movement_mm = mating.total_movement_pixels / self.pixels_per_mm
        if self._bin_distance_px.get(event_id, 0.0) > 0:
            self._update_bins(event_id, mating, session_time + config.MOVEMENT_BIN_SECONDS)
        mating.movement_bins = self._movement_bins.get(event_id, []).copy()
        for sp in mating.scheduled_punishments:
            if not sp.delivered and sp.skipped_reason is None:
                sp.skipped_reason = "Mating ended before punishment time"
        self.completed_matings.append(mating)
        self._finalized_event_ids.add(event_id)
        self._mating_blob_anchor.pop(event_id, None)
        self._post_stimulus_rejoin_until.pop(mating.event_id, None)
        self._stimulus_hard_lock_until.pop(mating.event_id, None)
        self._transition_host_absent_frames.pop(event_id, None)
        for candidate_id, host_id in list(self._transition_candidate_hosts.items()):
            if host_id == event_id:
                self._transition_candidate_hosts.pop(candidate_id, None)
        self._release_lineages_for_mating(mating)
        if self._active_punishment_mating_id == mating.event_id:
            self._active_punishment_mating_id = None
            self._active_punishment_time_into_mating = None
        if self.current_mating is mating:
            self.current_mating = None
        self.logger.info(
            "V7 mating ended: app_id=%s reason=%s method=%s divergence_end_s=%s box_end_s=%s",
            mating.event_id, reason, mating.end_method,
            mating.divergence_end_time_session, mating.box_end_time_session,
        )

    # -------------------------------------------------------- punishment/opto
    def _current_mating_has_live_pair_evidence(self) -> bool:
        """Return whether the current confirmed mating has a pair box this frame."""
        if self.current_mating is None:
            return False
        for event in self.tracker.active_events.values():
            if (event.state == EventState.CONFIRMED
                    and self._event_map.get(event.event_id) is self.current_mating):
                return self._event_has_live_pair_evidence(event)
        return False

    def _next_pending_punishment(self, session_time: float):
        """Return the due during-mating timepoint, skipping it if evidence fails."""
        if not config.PUNISHMENT_OUTPUTS_ENABLED or self.current_mating is None:
            return None
        time_into_mating = session_time - self.current_mating.start_time_session
        for sp in self.current_mating.scheduled_punishments:
            if not sp.delivered and sp.skipped_reason is None:
                if time_into_mating >= sp.time_into_mating_seconds:
                    if config.REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS:
                        reason = self._current_mating_stimulus_evidence_failure()
                        if reason is not None:
                            # A scheduled output is a timepoint, not a deferred reminder. If the
                            # pair is not currently credible, preserve protocol timing by recording
                            # a skip rather than firing later on a stale detector recovery.
                            self.mark_punishment_skipped(sp.time_into_mating_seconds, reason)
                            continue
                    return sp.time_into_mating_seconds
        return None

    @staticmethod
    def _default_stimulus_duration_seconds() -> float:
        """Return the configured worst-case duration of one relay pulse bout."""
        pulses = max(1, int(config.DEFAULT_PULSES_PER_PUNISHMENT))
        pulse_seconds = max(0.0, float(config.PULSE_DURATION_MAX_MS)) / 1000.0
        pause_seconds = max(0.0, float(config.PAUSE_DURATION_MAX_MS)) / 1000.0
        return pulses * pulse_seconds + max(0, pulses - 1) * pause_seconds

    def mark_punishment_delivered(self, time_into_mating: float, session_time: float,
                                  stimulus_duration_seconds: Optional[float] = None) -> bool:
        """Record one delivered timepoint and arm continuity for its mating lineage."""
        if not config.PUNISHMENT_OUTPUTS_ENABLED or not self.current_mating:
            return False
        mating = self.current_mating
        lineage_id = mating.lineage_id if mating.lineage_id is not None else mating.event_id
        timepoint_key = round(float(time_into_mating), 6)
        delivered = self._delivered_lineage_timepoints.setdefault(lineage_id, set())
        if timepoint_key in delivered:
            self.logger.warning(
                "Duplicate stimulus blocked for mating lineage=%s timepoint_s=%.1f",
                lineage_id,
                time_into_mating,
            )
            return False
        for sp in self.current_mating.scheduled_punishments:
            if sp.time_into_mating_seconds == time_into_mating and not sp.delivered:
                duration = (
                    self._default_stimulus_duration_seconds()
                    if stimulus_duration_seconds is None
                    else max(0.0, float(stimulus_duration_seconds))
                )
                pre_stimulus_duration = max(
                    0.0,
                    float(session_time) - float(mating.start_time_session),
                )
                pre_stimulus_evidence = pair_evidence_fraction(mating)
                live_pair_evidence = self._current_mating_has_live_pair_evidence()
                sp.delivered = True
                sp.delivery_session_time = session_time
                sp.stimulus_duration_seconds = duration
                sp.pre_stimulus_duration_seconds = pre_stimulus_duration
                sp.pre_stimulus_pair_evidence_fraction = pre_stimulus_evidence
                sp.live_pair_evidence_at_delivery = live_pair_evidence
                sp.stimulated_duration_floor_qualified = (
                    sp.schedule_basis == "mating_start"
                    and pre_stimulus_duration
                    >= config.STIMULATED_MIN_VALID_DURATION_SECONDS
                    and live_pair_evidence
                    and pre_stimulus_evidence is not None
                    and pre_stimulus_evidence
                    >= config.MIN_VALID_PAIR_EVIDENCE_FRACTION
                )
                sp.post_movement = PostPunishmentMovement(punishment_delivery_time=session_time)
                self.active_post_punishment_trackers.append(sp.post_movement)
                delivered.add(timepoint_key)
                self._active_punishment_mating_id = mating.event_id
                self._active_punishment_time_into_mating = sp.time_into_mating_seconds
                sp.hard_lock_until_session_time = self._arm_stimulus_hard_lock(
                    mating,
                    session_time,
                    duration,
                    source="scheduled punishment",
                )
                self._arm_post_stimulus_rejoin_protection(
                    mating, session_time, source="scheduled punishment"
                )
                self.logger.info(
                    "V7 stimulus validity snapshot: app_id=%s pre_stimulus_s=%.1f "
                    "pair_evidence=%s live_pair=%s shortened_floor_qualified=%s",
                    mating.event_id,
                    pre_stimulus_duration,
                    (
                        "NA"
                        if pre_stimulus_evidence is None
                        else f"{pre_stimulus_evidence:.2f}"
                    ),
                    live_pair_evidence,
                    sp.stimulated_duration_floor_qualified,
                )
                return True
        return False

    def force_punishment_now(self, session_time: float,
                             stimulus_duration_seconds: Optional[float] = None) -> bool:
        """Deliver a buzz on the current mating right now, ignoring its minutes-into-mating schedule.

        Offline replay uses this to fire the vibration at the exact frame it fired live (read from the
        m41 logs) instead of a fixed rule. It synthesizes a scheduled-punishment record on the active
        mating so delivery, telemetry, and the hard lock all run through the normal path. Returns False
        when no mating is active or punishment outputs are disabled.
        """
        if not config.PUNISHMENT_OUTPUTS_ENABLED or not self.current_mating:
            return False
        mating = self.current_mating
        onset = mating.start_time_session if mating.start_time_session is not None else session_time
        time_into_mating = max(0.0, session_time - onset)
        mating.scheduled_punishments.append(
            ScheduledPunishment(time_into_mating_seconds=time_into_mating)
        )
        return self.mark_punishment_delivered(
            time_into_mating, session_time, stimulus_duration_seconds
        )

    def observe_external_stimulus(self, session_time: float,
                                  stimulus_duration_seconds: Optional[float] = None) -> bool:
        """Apply continuity effects from a vibration already present in a recorded live video.

        This intentionally does not create or deliver a scheduled punishment. The 5070 replay uses it
        to reproduce the Jetson's physical vibration timing while independently reporting what the new
        algorithm would schedule on that video.
        """
        if self.current_mating is None:
            return False
        duration = (
            self._default_stimulus_duration_seconds()
            if stimulus_duration_seconds is None
            else max(0.0, float(stimulus_duration_seconds))
        )
        mating = self.current_mating
        self._arm_stimulus_hard_lock(
            mating,
            session_time,
            duration,
            source="observed replay stimulus",
        )
        self._arm_post_stimulus_rejoin_protection(
            mating,
            session_time,
            source="observed replay stimulus",
        )
        return True

    def note_punishment_activity(self, session_time: float, completed: bool = False) -> None:
        """Keep the delivered mating locked through the relay bout and exactly three seconds after it.

        The initial deadline uses the controller's planned upper bound so a temporarily stalled GUI
        cannot let the event exit mid-bout. Each live actuator frame extends that deadline. When the
        controller reports completion, the deadline is replaced with the observed completion time plus
        the configured padding, removing any unused conservative allowance.
        """
        app_id = self._active_punishment_mating_id
        if app_id is None:
            return
        mating = next(
            (candidate for candidate in self._event_map.values()
             if candidate.event_id == app_id),
            None,
        )
        if mating is None:
            return
        deadline = session_time + config.POST_STIMULUS_HARD_LOCK_PADDING_SECONDS
        lock_until = self._set_stimulus_hard_lock(
            mating,
            deadline,
            allow_shorten=completed,
        )
        active_timepoint = self._active_punishment_time_into_mating
        active_schedule = next(
            (sp for sp in mating.scheduled_punishments
             if sp.delivered and sp.time_into_mating_seconds == active_timepoint),
            None,
        )
        if active_schedule is not None:
            active_schedule.hard_lock_until_session_time = lock_until
        if completed:
            self.logger.info(
                "V7 stimulus hard lock observing actuator completion: app_id=%s "
                "padding_s=%.2f until_s=%.2f",
                mating.event_id,
                config.POST_STIMULUS_HARD_LOCK_PADDING_SECONDS,
                lock_until,
            )
            self._active_punishment_mating_id = None
            self._active_punishment_time_into_mating = None

    def mark_punishment_skipped(self, time_into_mating: float, reason: str) -> None:
        """Record a scheduled output that could not be started without claiming delivery."""
        if not config.PUNISHMENT_OUTPUTS_ENABLED or not self.current_mating:
            return
        for sp in self.current_mating.scheduled_punishments:
            if (sp.time_into_mating_seconds == time_into_mating
                    and not sp.delivered and sp.skipped_reason is None):
                sp.skipped_reason = reason
                self.logger.warning(
                    "Scheduled punishment skipped: app_id=%s time_s=%.1f reason=%s",
                    self.current_mating.event_id, time_into_mating, reason,
                )
                break

    def check_optogenetic_blocks(self, optogenetic_controller) -> None:
        """Apply legacy monitor-owned light transitions for the current mating.

        The live customizable GUI uses its newer scheduler. This method remains for
        compatibility with callers that pass blocks directly to the monitor.
        """
        if not config.PUNISHMENT_OUTPUTS_ENABLED:
            return
        if not self.current_mating or not self.optogenetic_blocks or not optogenetic_controller:
            return
        if self.session_start_time is None:
            return
        current_session_time = self.last_session_time
        time_into_mating = current_session_time - self.current_mating.start_time_session
        for block in self.optogenetic_blocks:
            if block.started:
                continue
            if time_into_mating >= block.time_seconds:
                if block.light_on and config.REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS:
                    reason = self._current_mating_stimulus_evidence_failure()
                    if reason is not None:
                        block.started = True
                        block.skipped_reason = reason
                        self.logger.warning(
                            "Optogenetic light-on skipped: app_id=%s time_s=%.1f reason=%s",
                            self.current_mating.event_id, block.time_seconds, reason,
                        )
                        continue
                block.started = True
                block.start_session_time = current_session_time
                if block.light_on:
                    optogenetic_controller.start_light(block)
                    self._arm_post_stimulus_rejoin_protection(
                        self.current_mating, current_session_time, source="optogenetic light"
                    )
                elif optogenetic_controller.is_active:
                    optogenetic_controller.stop_light()

    def should_trigger_test_punishment(self) -> bool:
        """Consume and return the one-shot pre-confirmation test-pulse request."""
        if self._vibration_fire_pending:
            self._vibration_fire_pending = False
            return True
        return False

    def is_verifying_or_mating(self) -> bool:
        """Return whether a mating or behavioral verification is currently active."""
        if self.current_mating is not None:
            return True
        for status in self.vib_coordinator.last_statuses.values():
            if status.phase == VerifyPhase.TESTING:
                return True
        return False

    # ------------------------------------------------------------ GUI helpers
    def get_current_mating_duration(self):
        """Return elapsed seconds for the current mating, or ``None``."""
        if self.current_mating is None or self.session_start_time is None:
            return None
        return self.last_session_time - self.current_mating.start_time_session

    # These adapters expose the multi-event monitor through the GUI's compact
    # single-state status fields.
    def get_candidate_duration(self):
        """Return wall-clock seconds in the legacy single-candidate GUI state."""
        if self.state == MatingState.MATING_CANDIDATE and self.candidate_start_time:
            return time.time() - self.candidate_start_time
        return None

    def get_candidate_frame_ratio(self):
        """Return the highest persistence fraction among unconfirmed candidates."""
        # best persistence fraction among unconfirmed candidates, if any
        best = None
        for e in self.tracker.active_events.values():
            if (e.event_id not in self._event_map
                    and e.event_id not in self._suppressed_event_ids):
                frac = self.persistence_gate.present_fraction(e.event_id)
                best = frac if best is None else max(best, frac)
        return best

    def get_testing_duration(self):
        """Return no legacy testing duration; per-pair rows carry verification time."""
        return None

    def get_testing_frame_ratio(self):
        """Return no legacy testing ratio; per-pair rows carry verification evidence."""
        return None

    def get_exit_hysteresis_remaining(self):
        """Return no single exit countdown because exit evidence is tracked per pair."""
        return None

    def get_active_pair_rows(self) -> List[Dict]:
        """Compact per-pair state for the GUI (one row per active pair)."""
        if self.session_start_time is None:
            session_time = 0.0
        else:
            session_time = time.time() - self.session_start_time
        rows = []
        events = sorted(
            self.tracker.active_events.values(),
            key=lambda e: (0 if e.event_id in self._event_map else 1, e.start_frame, e.event_id),
        )
        for event in events:
            if event.event_id in self._suppressed_event_ids:
                continue
            mating = self._event_map.get(event.event_id)
            vib_status = self.vib_coordinator.last_statuses.get(event.event_id)
            if vib_status is not None:
                verify_phase = vib_status.phase.value
                verify_remaining = (vib_status.sustain_remaining
                                    if vib_status.phase == VerifyPhase.SUSTAINING
                                    else vib_status.window_remaining
                                    if vib_status.phase == VerifyPhase.TESTING else 0.0)
            else:
                verify_phase = "confirmed" if mating is not None else "candidate"
                verify_remaining = 0.0
            confirmed = mating is not None
            rows.append({
                "event_id": event.event_id,
                "app_event_id": mating.event_id if confirmed else None,
                "state": EventState.CONFIRMED.value if confirmed else EventState.CANDIDATE.value,
                "fly_a_id": event.fly_a_id,
                "fly_b_id": event.fly_b_id,
                "blob_id": event.blob_id,
                "start_frame": event.confirmed_start_frame or event.start_frame,
                "duration_s": (max(0.0, session_time - mating.start_time_session) if confirmed else None),
                "movement_mm": (mating.total_movement_mm if confirmed else None),
                "persistence": self.persistence_gate.present_fraction(event.event_id),
                "has_box": self._event_has_box(event),
                "verify_phase": verify_phase,
                "verify_remaining": verify_remaining,
            })
        return rows

    def finalize_all_active_matings(self, session_time: Optional[float] = None,
                                    reason: str = "experiment stopped") -> None:
        """Finalize active and pending records during orderly session shutdown."""
        if session_time is None:
            session_time = 0.0 if self.session_start_time is None else time.time() - self.session_start_time
        for event_id, event in list(self.tracker.active_events.items()):
            if event_id in self._event_map:
                event.mark_ended(self.frame_count, session_time)
                self._finalize_mating(event_id, self._event_map[event_id], session_time, reason)
                self.tracker.completed_events.append(event)
            del self.tracker.active_events[event_id]
        for eid in list(self._pending_end):
            rec = self._pending_end.pop(eid)
            # The pair already ended before entering the rejoin window. Preserve that observed end
            # instead of stretching the mating to the later session/clip shutdown time.
            self._finalize_mating(
                eid,
                rec["mating"],
                rec.get("ended_at", session_time),
                rec.get("reason", reason),
            )
        self._pending_ids.clear()
        self._coalesce_completed_matings()
        self._apply_min_duration_filter()

    def _coalesce_completed_matings(self) -> None:
        """Safety net for the recorded stats: fold any completed matings that overlap in time AND
        sit in the same place into one (onset = earliest, end = latest). A duplicate of one mount
        slips through as two co-located overlapping events; two real mounts are spatially apart and
        are left untouched. Does not run live -- only when finalizing the record."""
        reach = config.SAME_MATING_REACQUIRE_FL * self.tracker.cfg.fly_length_px

        def pos(m):
            """Return the last recorded centroid for overlap comparison."""
            return m.centroid_history[-1][1] if m.centroid_history else None

        merged: List[MatingEvent] = []
        for m in sorted(self.completed_matings, key=lambda e: e.start_time_session):
            host = None
            for keep in merged:
                pk, pm = pos(keep), pos(m)
                overlaps = keep.end_time_session is None or m.start_time_session <= keep.end_time_session
                explicit_transition = (
                    keep.end_method == "transition"
                    and m.transition_from_app_id == keep.event_id
                )
                if (not explicit_transition and pk is not None and pm is not None and overlaps
                        and math.hypot(pm[0] - pk[0], pm[1] - pk[1]) <= reach):
                    host = keep
                    break
            if host is None:
                merged.append(m)
                continue
            if m.end_time_session is not None:
                host.end_time_session = max(host.end_time_session or m.end_time_session, m.end_time_session)
                host.duration_seconds = host.end_time_session - host.start_time_session
            host.pair_evidence_frames += m.pair_evidence_frames
            host.pair_evidence_present_frames += m.pair_evidence_present_frames
        self.completed_matings = merged
        self._update_current_mating()

    def _apply_min_duration_filter(self) -> None:
        """Keep only completed matings that satisfy the live count-quality requirements."""
        floor = config.MIN_VALID_DURATION_SECONDS
        evidence_floor = config.MIN_VALID_PAIR_EVIDENCE_FRACTION
        kept: List[MatingEvent] = []
        for m in self.completed_matings:
            failure = mating_validity_failure(m, floor, evidence_floor)
            effective_floor = effective_min_valid_duration_seconds(m, floor)
            if failure is not None:
                m.below_min_duration = failure == "below_min_duration"
                m.below_min_pair_evidence = failure == "below_min_pair_evidence"
                self.discarded_short_matings.append(m)
                duration = m.duration_seconds if m.duration_seconds is not None else 0.0
                evidence = pair_evidence_fraction(m)
                self.logger.info(
                    "V7 mating not counted: app_id=%s reason=%s duration=%.1fs floor=%.1fs "
                    "pair_evidence=%s evidence_floor=%.2f",
                    m.event_id, failure, duration, effective_floor,
                    "NA" if evidence is None else f"{evidence:.2f}", evidence_floor,
                )
            else:
                kept.append(m)
        self.completed_matings = kept
        self._update_current_mating()
