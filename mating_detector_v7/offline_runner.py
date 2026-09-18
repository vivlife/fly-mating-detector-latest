"""Run the live mating state machine on recordings or cached detections.

Video mode loads the selected model, reads frames, records normalized detections
to JSONL, and passes those detections through ``V7MatingMonitor``. Report mode
reads an existing JSONL file and reruns only the monitor, which makes lifecycle
parameter comparisons much faster than repeating inference.

Both modes can replay scheduled or historically observed stimuli. They produce
the same event fields used by the live summary, plus optional confidence traces
and annotated review videos. No physical relay or light is activated.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import config
from .detection import FlyDetection, synthetic_pair_from_boxes
from .experiment import effective_min_valid_duration_seconds, pair_evidence_fraction
from .monitor import V7MatingMonitor
from .tracking import EventState

logger = logging.getLogger(__name__)


def _fly_from_record(rec: dict) -> FlyDetection:
    """Rebuild one normalized detection from a cached JSONL object."""
    x1, y1, x2, y2 = rec["bbox"]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return FlyDetection(
        bbox=(int(x1), int(y1), int(x2), int(y2)),
        confidence=float(rec.get("conf", rec.get("confidence", 1.0))),
        center=(int(cx), int(cy)),
        area=float(max(0, x2 - x1) * max(0, y2 - y1)),
        track_id=rec.get("id"),
    )


def _detection_record(det: FlyDetection, with_id: bool) -> dict:
    """Serialize a detection for one compact JSONL frame record."""
    rec = {"bbox": [int(v) for v in det.bbox], "conf": round(float(det.confidence), 4)}
    if with_id:
        rec["id"] = det.track_id
    return rec


def _frame_events(monitor: V7MatingMonitor) -> List[dict]:
    """Return the active tracker events needed for replay and review overlays."""
    events = []
    for e in monitor.tracker.active_events.values():
        confirmed = e.event_id in monitor._event_map
        events.append({
            "id": e.event_id,
            "state": EventState.CONFIRMED.value if confirmed else e.state.value,
            "members": [e.fly_a_id, e.fly_b_id],
            "pos": [round(c, 1) for c in e.last_centroid] if e.last_centroid else None,
            "persistence": round(monitor.persistence_gate.present_fraction(e.event_id), 3),
            "has_box": monitor._event_has_box(e),
        })
    return events


def run_monitor_over_frames(
    frames: Iterable[Tuple[int, float, List[FlyDetection], List[FlyDetection]]],
    fly_length_px: float,
    pixels_per_mm: float,
    fps: int,
    verify_enabled: bool,
    out_jsonl: Optional[Path] = None,
    strict_dismount_exit: Optional[bool] = None,
    punishment_timepoints_minutes: Optional[List[float]] = None,
    punish_at_frames: Optional[List[int]] = None,
    observed_stimulus_frames: Optional[List[int]] = None,
    stimulus_dropout_frames: int = 0,
    conf_trace: Optional[Path] = None,
) -> Tuple[List[dict], dict]:
    """Drive V7MatingMonitor over (frame_index, t, fly_dets, pair_dets) tuples.
    Returns (per_frame_records, summary). This is the exact code path used live.

    punishment_timepoints_minutes turns the replay into a DETERMINISTIC stimulus gate: each confirmed
    mating schedules a buzz that many minutes in, and this loop fires it on time (subject to the same
    live-pair-evidence gate the rig uses) so the post-stimulus rejoin path is actually exercised offline.
    Without it -- the default -- no stimulus fires and the post-stimulus window never arms, which is why
    a plain replay could never validate the split fix. Every delivery is recorded so the caller can check
    'one buzz per true mating, no duplicate'."""
    schedule = punishment_timepoints_minutes or []
    punish_frames = {int(f) for f in (punish_at_frames or [])}
    observed_frames = {int(f) for f in (observed_stimulus_frames or [])}
    dropout_span = max(0, int(stimulus_dropout_frames))
    dropout_until_frame = -1
    injected_dropouts: List[dict] = []
    previous_strict = config.STRICT_DISMOUNT_EXIT
    previous_punish = config.PUNISHMENT_OUTPUTS_ENABLED
    if schedule or punish_frames:
        config.PUNISHMENT_OUTPUTS_ENABLED = True  # restored in the frame-loop's finally below
    if strict_dismount_exit is not None:
        config.STRICT_DISMOUNT_EXIT = bool(strict_dismount_exit)
    try:
        monitor = V7MatingMonitor(
            fly_length_pixels=fly_length_px,
            pixels_per_mm=pixels_per_mm,
            punishment_timepoints_minutes=schedule,
            camera_fps=fps,
            verify_enabled=verify_enabled,
        )
    except BaseException:
        config.PUNISHMENT_OUTPUTS_ENABLED = previous_punish
        raise
    finally:
        config.STRICT_DISMOUNT_EXIT = previous_strict
    punishment_log: List[dict] = []
    observed_stimulus_log: List[dict] = []

    per_frame: List[dict] = []
    max_persistence: Dict[str, float] = {}
    exit_events: List[dict] = []
    frame_stats = {
        "frames_processed": 0,
        "pair_box_frames": 0,
        "max_pair_conf": None,
        "sum_best_pair_conf": 0.0,
        "longest_pair_absence_frames": 0,
        "longest_absence_while_confirmed_frames": 0,
    }
    last_t = 0.0
    current_absent_frames = 0
    current_absent_while_confirmed_frames = 0

    original_end = monitor._end_confirmed_event

    def spy_end_confirmed_event(event, result, session_time,
                                reason="ended (box gone + separated)",
                                allow_rejoin=True):
        """Record the raw exit decision before delegating to the real monitor."""
        mating = monitor._event_map.get(event.event_id)
        exit_events.append({
            "app_id": mating.event_id if mating is not None else None,
            "event_id": event.event_id,
            "frame": monitor.frame_count,
            "time_s": round(session_time, 4),
            "reason": reason,
            "allow_rejoin": bool(allow_rejoin),
        })
        return original_end(event, result, session_time, reason, allow_rejoin)

    monitor._end_confirmed_event = spy_end_confirmed_event

    handle = out_jsonl.open("w", encoding="utf-8") if out_jsonl else None
    conf_handle = conf_trace.open("w", encoding="utf-8") if conf_trace else None
    if conf_handle is not None:
        # The confidence trace includes weak boxes below the monitor threshold so
        # model misses and logic rejections can be distinguished later.
        conf_handle.write("frame,t,n_boxes,best_conf,present_at_confirm,active_app_id,ended_app_id\n")
    try:
        for frame in frames:
            # Accept current six-field frames plus older five- and four-field
            # producers used by saved validation fixtures.
            trace_boxes = None
            if len(frame) >= 6:
                frame_index, t, fly_dets, pair_dets, sustain_dets, trace_boxes = frame[:6]
            elif len(frame) == 5:
                frame_index, t, fly_dets, pair_dets, sustain_dets = frame
            else:
                frame_index, t, fly_dets, pair_dets = frame
                sustain_dets = None
            if dropout_span and 0 <= dropout_until_frame and frame_index <= dropout_until_frame:
                # Simulated post-buzz detector dropout: once a vibration fires we blank the pair box for
                # `stimulus_dropout_frames` frames, reproducing the FP16 flicker that split matings live.
                # With the hard lock on, the event rides over this untouched; with it off, the box goes
                # absent, the event exits, and the displaced return splits -- exactly the A/B we want.
                pair_dets = []
                sustain_dets = []
            last_t = t
            previous_strict = config.STRICT_DISMOUNT_EXIT
            if strict_dismount_exit is not None:
                config.STRICT_DISMOUNT_EXIT = bool(strict_dismount_exit)
            exits_before = len(exit_events)
            try:
                _state, _confirmed, pending_punishment = monitor.update(
                    fly_dets,
                    (config.OUTPUT_SIZE, config.OUTPUT_SIZE),
                    pair_dets,
                    None,
                    now=t,
                    sustain_mating_detections=sustain_dets,
                )
            finally:
                config.STRICT_DISMOUNT_EXIT = previous_strict

            # Reproduce a physical vibration already visible in the recorded Jetson clip. This arms
            # the exact hard-lock and continuity state used live, but it does not create a synthetic
            # punishment record; scheduled outputs from the algorithm under test remain independent.
            if observed_frames and frame_index in observed_frames:
                session_time = monitor.last_session_time
                observed_on = monitor.current_mating
                applied = monitor.observe_external_stimulus(session_time)
                observed_stimulus_log.append({
                    "app_id": observed_on.event_id if observed_on is not None else None,
                    "session_time_s": round(session_time, 1),
                    "buzz_frame": frame_index,
                    "applied": applied,
                    "skipped_reason": None if applied else "no active mating at this frame",
                })

            # The monitor returns the same evidence-gated due time consumed by the live GUI. Marking it
            # delivered here substitutes for the hardware trigger and arms the post-stimulus window.
            if schedule and pending_punishment is not None:
                session_time = monitor.last_session_time
                fired_on = monitor.current_mating
                monitor.mark_punishment_delivered(pending_punishment, session_time)
                punishment_log.append({
                    "app_id": fired_on.event_id if fired_on is not None else None,
                    "time_into_mating_s": round(pending_punishment, 1),
                    "session_time_s": round(session_time, 1),
                    "buzz_frame": frame_index,
                })
                if dropout_span:
                    dropout_until_frame = frame_index + dropout_span
                    injected_dropouts.append({
                        "buzz_frame": frame_index,
                        "dropout_end_frame": dropout_until_frame,
                        "app_id": fired_on.event_id if fired_on is not None else None,
                    })

            # Absolute-frame buzz: fire at the exact frame the vibration fired live (from the m41 logs),
            # regardless of minutes-into-mating. Records a skip if no mating is active at that frame.
            if punish_frames and frame_index in punish_frames:
                session_time = monitor.last_session_time
                fired_on = monitor.current_mating
                if monitor.force_punishment_now(session_time):
                    onset = fired_on.start_time_session if fired_on is not None else None
                    punishment_log.append({
                        "app_id": fired_on.event_id if fired_on is not None else None,
                        "time_into_mating_s": (round(session_time - onset, 1)
                                               if onset is not None else None),
                        "session_time_s": round(session_time, 1),
                        "buzz_frame": frame_index,
                    })
                    if dropout_span:
                        dropout_until_frame = frame_index + dropout_span
                        injected_dropouts.append({
                            "buzz_frame": frame_index,
                            "dropout_end_frame": dropout_until_frame,
                            "app_id": fired_on.event_id if fired_on is not None else None,
                        })
                else:
                    punishment_log.append({
                        "app_id": None,
                        "session_time_s": round(session_time, 1),
                        "buzz_frame": frame_index,
                        "skipped_reason": "no active mating at this frame",
                    })

            frame_stats["frames_processed"] += 1
            if pair_dets:
                frame_stats["pair_box_frames"] += 1
                best_conf = max(float(d.confidence) for d in pair_dets)
                frame_stats["sum_best_pair_conf"] += best_conf
                if frame_stats["max_pair_conf"] is None or best_conf > frame_stats["max_pair_conf"]:
                    frame_stats["max_pair_conf"] = best_conf
                current_absent_frames = 0
            else:
                current_absent_frames += 1
                frame_stats["longest_pair_absence_frames"] = max(
                    frame_stats["longest_pair_absence_frames"], current_absent_frames
                )

            active_confirmed = [
                e for e in monitor.tracker.active_events.values()
                if e.event_id in monitor._event_map
            ]
            if active_confirmed:
                has_confirmed_box = any(monitor._event_has_box(e) for e in active_confirmed)
                if has_confirmed_box:
                    current_absent_while_confirmed_frames = 0
                else:
                    current_absent_while_confirmed_frames += 1
                    frame_stats["longest_absence_while_confirmed_frames"] = max(
                        frame_stats["longest_absence_while_confirmed_frames"],
                        current_absent_while_confirmed_frames,
                    )
            else:
                current_absent_while_confirmed_frames = 0

            for e in monitor.tracker.active_events.values():
                frac = monitor.persistence_gate.present_fraction(e.event_id)
                max_persistence[e.event_id] = max(max_persistence.get(e.event_id, 0.0), frac)
            line = {
                "frame": frame_index,
                "t": round(t, 4),
                "pair_boxes": [_detection_record(d, with_id=False) for d in pair_dets],
                "fly_tracks": [_detection_record(d, with_id=True) for d in fly_dets],
                "events": _frame_events(monitor),
            }
            per_frame.append(line)
            if handle:
                handle.write(json.dumps(line) + "\n")
            if conf_handle is not None:
                pool = trace_boxes if trace_boxes is not None else pair_dets
                best = max((float(d.confidence) for d in pool), default=None)
                active = monitor.current_mating.event_id if monitor.current_mating is not None else ""
                ended = ";".join(
                    str(e["app_id"]) for e in exit_events[exits_before:] if e.get("app_id") is not None
                )
                conf_handle.write(
                    f"{frame_index},{round(t, 3)},{len(pool)},"
                    f"{'' if best is None else round(best, 4)},"
                    f"{1 if (best is not None and best >= config.MATING_PAIR_CONF) else 0},"
                    f"{active},{ended}\n"
                )
    finally:
        if handle:
            handle.close()
        if conf_handle:
            conf_handle.close()
        config.PUNISHMENT_OUTPUTS_ENABLED = previous_punish

    # Finalize against the clip's own timeline (frame-driven), not wall clock.
    final_session_time = (last_t - monitor.session_start_time
                          if monitor.session_start_time is not None else 0.0)
    active_at_clip_end = [
        e.event_id for e in monitor.tracker.active_events.values()
        if e.event_id in monitor._event_map
    ]
    pending_at_clip_end = list(monitor._pending_end.keys())
    monitor.finalize_all_active_matings(session_time=final_session_time, reason="end of clip")
    summary = _build_summary(
        monitor,
        max_persistence,
        exit_events=exit_events,
        active_at_clip_end=active_at_clip_end,
        pending_at_clip_end=pending_at_clip_end,
        frame_stats=frame_stats,
        fps=fps,
        verify_enabled=verify_enabled,
        strict_dismount_exit=(config.STRICT_DISMOUNT_EXIT if strict_dismount_exit is None else bool(strict_dismount_exit)),
    )
    summary["deterministic_stimulus"] = bool(schedule)
    summary["punishments_delivered"] = punishment_log
    summary["forced_punishment_frames"] = sorted(punish_frames)
    summary["observed_stimulus_frames"] = sorted(observed_frames)
    summary["observed_stimuli"] = observed_stimulus_log
    summary["stimulus_dropout_frames"] = dropout_span
    summary["injected_dropout_windows"] = injected_dropouts
    summary["stimulus_hard_lock_enabled"] = bool(config.STIMULUS_HARD_LOCK_ENABLED)
    return per_frame, summary


def _build_summary(
    monitor: V7MatingMonitor,
    max_persistence: Dict[str, float],
    exit_events: Optional[List[dict]] = None,
    active_at_clip_end: Optional[List[str]] = None,
    pending_at_clip_end: Optional[List[str]] = None,
    frame_stats: Optional[dict] = None,
    fps: int = 1,
    verify_enabled: Optional[bool] = None,
    strict_dismount_exit: Optional[bool] = None,
) -> dict:
    """Build the final offline summary from monitor and frame statistics."""

    def mating_row(mating):
        """Serialize one completed or discarded mating to summary JSON."""
        summary = getattr(mating, "v_summary", {}) or {}
        event_id = getattr(mating, "v_event_id", None)
        punishments = [{
            "time_into_mating_s": getattr(sp, "time_into_mating_seconds", None),
            "delivered": getattr(sp, "delivered", False),
            "delivery_session_time_s": getattr(sp, "delivery_session_time", None),
            "stimulus_duration_s": getattr(sp, "stimulus_duration_seconds", None),
            "hard_lock_until_session_time_s": getattr(
                sp, "hard_lock_until_session_time", None
            ),
            "pre_stimulus_duration_s": getattr(
                sp, "pre_stimulus_duration_seconds", None
            ),
            "pre_stimulus_pair_evidence_fraction": getattr(
                sp, "pre_stimulus_pair_evidence_fraction", None
            ),
            "live_pair_evidence_at_delivery": getattr(
                sp, "live_pair_evidence_at_delivery", False
            ),
            "stimulated_duration_floor_qualified": getattr(
                sp, "stimulated_duration_floor_qualified", False
            ),
            "skipped_reason": getattr(sp, "skipped_reason", None),
        } for sp in getattr(mating, "scheduled_punishments", [])]
        return {
            "app_id": mating.event_id,
            "event_id": event_id,
            "lineage_id": getattr(mating, "lineage_id", None),
            "tracker_event_history": list(getattr(mating, "tracker_event_history", []) or []),
            "members": [summary.get("fly_a_id"), summary.get("fly_b_id")],
            "start_time_s": round(mating.start_time_session, 2),
            "end_time_s": round(mating.end_time_session, 2) if mating.end_time_session is not None else None,
            "duration_s": round(mating.duration_seconds, 2) if mating.duration_seconds is not None else None,
            "effective_min_valid_duration_s": effective_min_valid_duration_seconds(
                mating,
                config.MIN_VALID_DURATION_SECONDS,
            ),
            "start_frame": summary.get("mating_start_frame"),
            "confirm_frame": summary.get("confirm_frame"),
            "max_persistence": round(max_persistence.get(event_id, 0.0), 3),
            "pair_evidence_frames": getattr(mating, "pair_evidence_frames", 0),
            "pair_evidence_present_frames": getattr(mating, "pair_evidence_present_frames", 0),
            "pair_evidence_fraction": pair_evidence_fraction(mating),
            "below_min_duration": getattr(mating, "below_min_duration", False),
            "below_min_pair_evidence": getattr(mating, "below_min_pair_evidence", False),
            "end_method": getattr(mating, "end_method", ""),
            "transition_from_app_id": getattr(mating, "transition_from_app_id", None),
            "transition_successor_app_id": getattr(
                mating, "transition_successor_app_id", None
            ),
            "punishments": punishments,
        }

    matings = []
    for m in monitor.completed_matings:
        matings.append(mating_row(m))
    discarded_matings = [mating_row(m) for m in monitor.discarded_short_matings]
    frame_stats = frame_stats or {}
    frames_processed = int(frame_stats.get("frames_processed", 0))
    pair_box_frames = int(frame_stats.get("pair_box_frames", 0))
    max_pair_conf = frame_stats.get("max_pair_conf")
    mean_pair_conf = (
        frame_stats.get("sum_best_pair_conf", 0.0) / pair_box_frames
        if pair_box_frames else None
    )
    fps = max(1, int(fps))
    return {
        "n_confirmed_matings": len(matings),
        "n_created_matings": monitor.mating_counter,
        "n_discarded_invalid_matings": len(discarded_matings),
        "n_discarded_low_pair_evidence_matings": sum(
            bool(row["below_min_pair_evidence"]) for row in discarded_matings
        ),
        "n_exit_events": len(exit_events or []),
        "n_active_at_clip_end": len(active_at_clip_end or []),
        "n_pending_rejoin_at_clip_end": len(pending_at_clip_end or []),
        "verify_enabled": verify_enabled,
        "strict_dismount_exit": strict_dismount_exit,
        "post_stimulus_hard_lock_padding_s": (
            config.POST_STIMULUS_HARD_LOCK_PADDING_SECONDS
        ),
        "post_stimulus_reacquire_fl": config.POST_STIMULUS_REACQUIRE_FL,
        "post_stimulus_continuity_s": config.POST_STIMULUS_CONTINUITY_SECONDS,
        "min_valid_duration_s": config.MIN_VALID_DURATION_SECONDS,
        "stimulated_min_valid_duration_s": (
            config.STIMULATED_MIN_VALID_DURATION_SECONDS
        ),
        "stimulus_evidence_window_s": config.STIMULUS_EVIDENCE_WINDOW_SECONDS,
        "stimulus_evidence_min_fraction": config.STIMULUS_EVIDENCE_MIN_FRACTION,
        "pair_only_transition_handoff": config.PAIR_ONLY_TRANSITION_HANDOFF,
        "pair_only_transition_min_host_s": config.PAIR_ONLY_TRANSITION_MIN_HOST_SECONDS,
        "pair_only_transition_host_absence_s": (
            config.PAIR_ONLY_TRANSITION_HOST_ABSENCE_SECONDS
        ),
        "pair_only_transition_min_distance_fl": (
            config.PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL
        ),
        "frames_processed": frames_processed,
        "pair_box_frames": pair_box_frames,
        "pair_box_coverage_pct": round(100.0 * pair_box_frames / max(1, frames_processed), 2),
        "max_pair_conf": round(max_pair_conf, 4) if max_pair_conf is not None else None,
        "mean_pair_conf": round(mean_pair_conf, 4) if mean_pair_conf is not None else None,
        "longest_pair_absence_s": round(
            float(frame_stats.get("longest_pair_absence_frames", 0)) / fps, 2
        ),
        "longest_absence_while_confirmed_s": round(
            float(frame_stats.get("longest_absence_while_confirmed_frames", 0)) / fps, 2
        ),
        "exit_events": exit_events or [],
        "active_event_ids_at_clip_end": active_at_clip_end or [],
        "pending_event_ids_at_clip_end": pending_at_clip_end or [],
        "matings": matings,
        "discarded_matings": discarded_matings,
    }


def frames_from_jsonl(
    path: Path,
    fly_length_px: float = 32.0,
    fps: Optional[int] = None,
) -> Iterable[Tuple[int, float, List[FlyDetection], List[FlyDetection]]]:
    """Replay cached model boxes through the same pair-only identity path as live capture."""
    from .tracking import PairBoxTracker

    pair_box_tracker = None
    if config.PAIR_ONLY:
        pair_box_tracker = PairBoxTracker(
            fly_length_px=fly_length_px,
            match_distance_fl=config.PAIR_TRACK_MATCH_FL,
            coast_frames=int(config.PAIR_TRACK_COAST_SECONDS * max(1, int(fps or config.DEFAULT_CAMERA_FPS))),
        )
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fly_dets = [
                det for det in (_fly_from_record(r) for r in rec.get("fly_tracks", []))
                if det.confidence >= config.MIN_DETECTION_CONFIDENCE
            ]
            pair_all = list(_fly_from_record(r) for r in rec.get("pair_boxes", []))
            pair_dets = [d for d in pair_all if d.confidence >= config.MATING_PAIR_CONF]
            sustain_dets = [d for d in pair_all if d.confidence >= config.MATING_PAIR_SUSTAIN_CONF]
            frame_index = int(rec["frame"])
            if pair_box_tracker is not None:
                pair_box_tracker.assign(pair_dets, frame_index)
                fly_dets = synthetic_pair_from_boxes(pair_dets)
            yield frame_index, float(rec.get("t", 0.0)), fly_dets, pair_dets, sustain_dets


def frames_from_video(
    video_path: Path, fly_model: str, mating_model: str, fps: int,
    max_frames: Optional[int] = None, start_frame: int = 0, fly_length_px: float = 32.0,
    trace_floor: Optional[float] = None,
) -> Iterable[Tuple[int, float, List[FlyDetection], List[FlyDetection]]]:
    """Open a clip and run both YOLO models per frame. Loads weights via the
    config-driven detectors -- a friendly error is raised if they are missing.
    start_frame seeks first (for testing a sub-window); the yielded indices/times
    stay 0-based so the sub-window is scored as its own clean timeline."""
    import cv2  # local import: not needed for --report or --help
    from .detection import YOLODetector
    from .tracking import PairBoxTracker

    pair_detector = YOLODetector(mating_model, kind="mating-pair")
    pair_detector.load()
    fly_detector = None
    pair_box_tracker = None
    if config.PAIR_ONLY:
        # Give plain pair boxes the same motion-following IDs used by live
        # pair-only processing before synthesizing monitor inputs.
        pair_box_tracker = PairBoxTracker(
            fly_length_px=fly_length_px, match_distance_fl=config.PAIR_TRACK_MATCH_FL,
            coast_frames=int(config.PAIR_TRACK_COAST_SECONDS * fps),
        )
    else:
        # The legacy two-model path also loads the individual-fly detector.
        fly_detector = YOLODetector(fly_model, kind="fly")
        fly_detector.load()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if config.PAIR_ONLY:
                # Run inference once at the lower threshold. Strong boxes feed
                # confirmation; sustain-only boxes may only support an active event.
                detect_floor = min(config.MATING_PAIR_CONF, config.MATING_PAIR_SUSTAIN_CONF)
                if trace_floor is not None:
                    detect_floor = min(detect_floor, float(trace_floor))   # detect weaker boxes for the trace
                pair_all = pair_detector.detect(frame, conf=detect_floor)
                sustain_dets = [d for d in pair_all if d.confidence >= config.MATING_PAIR_SUSTAIN_CONF]
                pair_dets = [d for d in pair_all if d.confidence >= config.MATING_PAIR_CONF]
                pair_box_tracker.assign(pair_dets, i)              # stable, motion-following box id
                fly_dets = synthetic_pair_from_boxes(pair_dets)    # box carries the mating
                # trace_boxes keeps every box down to trace_floor so the conf trace can show a box the
                # monitor rejected as too weak; the monitor still only ever sees pair_dets/sustain_dets.
                trace_boxes = pair_all if trace_floor is not None else None
            else:
                pair_dets = pair_detector.detect(frame)            # plain predict, loose conf
                pair_dets = [d for d in pair_dets if d.confidence >= config.MATING_PAIR_CONF]
                sustain_dets = pair_dets                           # two-model: end check uses strong
                if fly_detector is not None:
                    fly_dets = [
                        d for d in fly_detector.track(frame)   # ByteTrack ids
                        if d.confidence >= config.MIN_DETECTION_CONFIDENCE
                    ]
                else:
                    fly_dets = []
                trace_boxes = pair_dets if trace_floor is not None else None
            yield i, i / float(fps), fly_dets, pair_dets, sustain_dets, trace_boxes
            i += 1
            if max_frames is not None and i >= max_frames:
                break
    finally:
        cap.release()


def _edge_windows(summary: dict, fps: int, edge_min: float) -> List[Tuple[int, int]]:
    """Frame windows +/- edge_min minutes around each confirmed mating's onset and end, merged
    where they overlap. Empty if there are no confirmed matings. Frames are 0-based (the run's
    own timeline), matching the per-frame records the renderer keys on."""
    margin = int(round(edge_min * 60.0 * fps))
    raw: List[Tuple[int, int]] = []
    for m in list(summary.get("matings", [])) + list(summary.get("discarded_matings", [])):
        start = m.get("start_time_s")
        if start is None:
            continue
        of = int(round(float(start) * fps))
        raw.append((max(0, of - margin), of + margin))
        end = m.get("end_time_s")
        if end is not None:
            ef = int(round(float(end) * fps))
            raw.append((max(0, ef - margin), ef + margin))
    if not raw:
        return []
    raw.sort()
    merged = [list(raw[0])]
    for a, b in raw[1:]:
        if a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _detect_video_fps(video_path: Path) -> int:
    """Real frame rate of the clip, so the seconds->frames persistence math matches reality.
    Falls back to the config default if the container doesn't report a usable value."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    raw = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    fps = int(round(raw)) if raw and raw > 0 else int(config.DEFAULT_CAMERA_FPS)
    return max(1, fps)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the video/replay CLI without reading files or loading models."""
    p = argparse.ArgumentParser(
        prog="mating_detector_v7.offline_runner",
        description="Offline validation harness for mating_detector_v7 "
                    "(run a clip, or re-score a prior per-frame JSONL).",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("video", nargs="?", help="Path to a recorded clip (.mp4/.avi).")
    src.add_argument("--report", type=Path, metavar="JSONL",
                     help="Re-score a prior per-frame JSONL (no YOLO needed).")
    p.add_argument("--fly-model", default=str(config.DEFAULT_FLY_MODEL_PATH),
                   help="Fly model weights (default: config DEFAULT_FLY_MODEL_PATH).")
    p.add_argument("--mating-model", default=str(config.DEFAULT_MATING_MODEL_PATH),
                   help="Mating-pair model weights (default: config DEFAULT_MATING_MODEL_PATH).")
    p.add_argument("--fly-length-px", type=float, default=32.0,
                   help="Fly length in pixels (from calibration; default 32).")
    p.add_argument("--pixels-per-mm", type=float, default=0.0,
                   help="Scale for movement-in-mm (0 = uncalibrated).")
    p.add_argument("--fps", type=int, default=None,
                   help="Clip frame rate (drives the seconds->frames persistence math). "
                        "Default: auto-detect from the video so counts aren't skewed by a wrong "
                        "value; falls back to the config default if it can't be read.")
    p.add_argument("--out", type=Path, default=None, help="Write per-frame JSONL here.")
    p.add_argument("--summary", type=Path, default=None, help="Write the event summary JSON here.")
    p.add_argument("--save-video", type=Path, default=None, metavar="OUT.mp4",
                   help="Write an annotated review video: pair-box fires, each event's state and "
                        "the confirm/end accumulator, and a running mating count overlaid on the "
                        "clip, so you can watch for flicker and check accuracy. Needs the video.")
    p.add_argument("--video-edge-min", type=float, default=1.0,
                   help="With --save-video, save only +/- this many minutes around each confirmed "
                        "mating's onset and end (default 1.0) instead of the whole clip -- so you see "
                        "how each mating begins and ends without the long middle. 0 = full clip.")
    p.add_argument("--punish-at", type=float, nargs="*", default=None, metavar="MIN",
                   help="Deterministic stimulus gate: fire a buzz this many minutes into each mating "
                        "(e.g. --punish-at 3.0), arming the post-stimulus rejoin path. Works with "
                        "--report too, so you can A/B the fix on cached detections. Omit = no stimulus.")
    p.add_argument("--punish-at-frame", type=int, nargs="*", default=None, metavar="FRAME",
                   help="Fire a buzz at these absolute frame numbers (read from the m41 logs), on "
                        "whatever mating is active then -- faithful to when the vibration really fired "
                        "live. Logs a skip if no mating is active at that frame.")
    p.add_argument("--observed-stimulus-at-frame", type=int, nargs="*", default=None,
                   metavar="FRAME",
                   help="Reproduce physical Jetson vibrations already present in a recording. Arms "
                        "the same hard lock and post-stimulus continuity at these absolute frames, "
                        "without counting them as outputs predicted by this offline run.")
    p.add_argument("--stimulus-dropout-frames", type=int, default=0, metavar="N",
                   help="After each delivered buzz, blank the pair box for N frames to reproduce the "
                        "FP16 post-buzz dropout that split matings live. Pair with FLY_MATING_STIMULUS_"
                        "HARD_LOCK=0/1 to see the split appear and disappear.")
    p.add_argument("--conf-trace", type=Path, default=None, metavar="CSV",
                   help="Write a per-frame CSV (frame,t,n_boxes,best_conf,present_at_confirm,active_app_id,"
                        "ended_app_id). Detects down to --conf-trace-floor so a box the monitor rejected as "
                        "too weak still shows up -- so a mating end reads clearly as the model (no/low box) "
                        "or the program (box present, ended anyway). The counting logic is left unchanged.")
    p.add_argument("--conf-trace-floor", type=float, default=0.05, metavar="CONF",
                   help="Detection floor used only to fill --conf-trace (default 0.05). Does not change what "
                        "the monitor counts.")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    p.add_argument("--start-frame", type=int, default=0,
                   help="Seek to this frame before processing, to test just a sub-window of a clip "
                        "(combine with --max-frames). The window is scored as its own 0-based clip.")
    p.add_argument("--no-verify", action="store_true",
                   help="Disable the vibration test (pure-vision scoring).")
    p.add_argument("--pair-conf", type=float, default=None,
                   help="Override MATING_PAIR_CONF for this run/replay.")
    p.add_argument("--fly-conf", type=float, default=None,
                   help="Override MIN_DETECTION_CONFIDENCE for this run/replay.")
    p.add_argument("--harvest", type=Path, default=None, metavar="OUT_DIR",
                   help="After scoring, harvest active-learning frames into OUT_DIR: the lowest-"
                        "confidence frames INSIDE the program's own confirmed matings + the highest-"
                        "confidence pair-box fires OUTSIDE them. Re-reads the clip at a low model "
                        "floor. Needs the video (not --report). Folder layout matches the retrain "
                        "ingest (lowconf_in_mating/ + false_positive/).")
    p.add_argument("--harvest-n-lowconf", type=int, default=75,
                   help="Lowest-confidence in-mating frames to harvest (default 75).")
    p.add_argument("--harvest-n-fp", type=int, default=25,
                   help="Highest-confidence false-positive frames to harvest (default 25).")
    p.add_argument("--harvest-min-gap", type=float, default=15.0,
                   help="Minimum seconds between harvested frames (default 15).")
    p.add_argument("--harvest-detect-thresh", type=float, default=0.05,
                   help="Low model floor for the harvest scan, so sub-firing boxes are visible (default 0.05).")
    exit_mode = p.add_mutually_exclusive_group()
    exit_mode.add_argument("--strict-dismount-exit", dest="strict_dismount_exit",
                           action="store_true", default=None,
                           help="Enable opt-in strict dismount/end logic for this offline run.")
    exit_mode.add_argument("--legacy-dismount-exit", dest="strict_dismount_exit",
                           action="store_false",
                           help="Force shipped legacy end logic, ignoring FLY_MATING_STRICT_DISMOUNT_EXIT.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Run inference or replay, write requested artifacts, and restore overrides."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    previous_pair_conf = config.MATING_PAIR_CONF
    previous_fly_conf = config.MIN_DETECTION_CONFIDENCE
    if args.pair_conf is not None:
        config.MATING_PAIR_CONF = args.pair_conf
    if args.fly_conf is not None:
        config.MIN_DETECTION_CONFIDENCE = args.fly_conf
    try:
        verify_enabled = config.VERIFY_ENABLED and not args.no_verify

        if args.report:
            fps = args.fps if args.fps is not None else int(config.DEFAULT_CAMERA_FPS)
            frames = frames_from_jsonl(
                args.report,
                fly_length_px=args.fly_length_px,
                fps=fps,
            )
            out_jsonl = args.out  # usually None when re-scoring
        else:
            fps = args.fps if args.fps is not None else _detect_video_fps(Path(args.video))
            logger.info("fps=%d (%s)", fps, "from --fps" if args.fps is not None else "auto-detected")
            frames = frames_from_video(
                Path(args.video), args.fly_model, args.mating_model, fps, args.max_frames,
                start_frame=args.start_frame, fly_length_px=args.fly_length_px,
                trace_floor=(args.conf_trace_floor if args.conf_trace else None),
            )
            out_jsonl = args.out

        per_frame, summary = run_monitor_over_frames(
            frames,
            fly_length_px=args.fly_length_px,
            pixels_per_mm=args.pixels_per_mm,
            fps=fps,
            verify_enabled=verify_enabled,
            out_jsonl=out_jsonl,
            strict_dismount_exit=args.strict_dismount_exit,
            punishment_timepoints_minutes=args.punish_at,
            punish_at_frames=args.punish_at_frame,
            observed_stimulus_frames=args.observed_stimulus_at_frame,
            stimulus_dropout_frames=args.stimulus_dropout_frames,
            conf_trace=args.conf_trace,
        )

        text = json.dumps(summary, indent=2)
        if args.summary:
            args.summary.write_text(text + "\n", encoding="utf-8")
        print(text)
        logger.info("Offline run complete: %d confirmed mating(s).", summary["n_confirmed_matings"])

        if args.harvest:
            if args.report:
                logger.warning("--harvest needs the video (low-confidence boxes below the firing "
                               "threshold aren't in the JSONL); skipping harvest on --report.")
            else:
                from .harvester import harvest_from_windows, windows_from_summary
                windows = windows_from_summary(summary)
                logger.info("Harvesting active-learning frames from %d confirmed mating window(s) ...",
                            len(windows))
                harvest_from_windows(
                    video_path=Path(args.video),
                    pair_model=args.mating_model,
                    windows=windows,
                    out_dir=str(args.harvest),
                    n_lowconf=args.harvest_n_lowconf,
                    n_fp=args.harvest_n_fp,
                    min_gap_sec=args.harvest_min_gap,
                    detect_thresh=args.harvest_detect_thresh,
                    fire_thresh=config.MATING_PAIR_CONF,
                    device=(config.YOLO_DEVICE or None),
                    logger=logger,
                )

        if args.save_video:
            if args.report:
                logger.warning("--save-video needs the video (not --report); skipping.")
            elif args.video_edge_min and args.video_edge_min > 0:
                keep = _edge_windows(summary, fps, args.video_edge_min)
                if not keep:
                    logger.warning("--save-video (edges): no confirmed matings to clip around; no "
                                   "video written. Use --video-edge-min 0 for the whole clip.")
                else:
                    from .visualize import render_annotated_video
                    logger.info("Rendering +/-%.1f min around each mating's onset/end (%d window(s)) "
                                "-> %s ...", args.video_edge_min, len(keep), args.save_video)
                    render_annotated_video(Path(args.video), per_frame, args.save_video, fps=fps,
                                           start_frame=args.start_frame, keep_windows=keep, logger=logger)
            else:
                from .visualize import render_annotated_video
                logger.info("Rendering annotated review video (full clip) -> %s ...", args.save_video)
                render_annotated_video(Path(args.video), per_frame, args.save_video, fps=fps,
                                       start_frame=args.start_frame, logger=logger)
        return 0
    finally:
        config.MATING_PAIR_CONF = previous_pair_conf
        config.MIN_DETECTION_CONFIDENCE = previous_fly_conf


if __name__ == "__main__":
    raise SystemExit(main())
