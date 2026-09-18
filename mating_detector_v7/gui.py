"""Run the live Tkinter application and coordinate one experiment session.

The GUI owns operator input, model selection, camera and Arduino connection,
calibration, recording, status displays, and orderly shutdown. The frame loop
passes processed detections to ``V7MatingMonitor`` and then handles the monitor's
decisions: scheduled vibrations, post-mating vibrations, optogenetic transitions,
count-based stopping, and artifact checkpoints.

Pure helper functions at the top of this file parse GUI fields and build summary
metadata. They are kept separate from Tk widgets so schedule, counting, and status
logic can be tested without opening a window.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw

from .config import *  # noqa: F401,F403 -- GUI fields use configuration constants directly
from .config import DEFAULT_FLY_MODEL_PATH, DEFAULT_MATING_MODEL_PATH
from . import config
from .detection import FlyDetection, YOLODetector, load_model_file
from .experiment import (
    ExcelDataLogger,
    MatingEvent,
    MatingState,
    PostPunishmentMovement,
    RecordingError,
    RecordingInitError,
    ScheduledPunishment,
    VideoRecorder,
    effective_min_valid_duration_seconds,
    mating_validity_failure,
    pair_evidence_fraction,
)
from .hardware import (
    CameraHandler,
    OptogeneticBlock,
    OptogeneticController,
    PunishmentController,
    ThreadedFrameProcessor,
    benchmark_processing_fps,
    find_arduino_port,
)
from .monitor import V7MatingMonitor

logger = logging.getLogger(__name__)

MODEL_FILETYPES = (
    ("Supported models", "*.pt *.engine"),
    ("PyTorch models", "*.pt"),
    ("TensorRT engines", "*.engine"),
    ("All files", "*.*"),
)

CONTROL_TRIAL_VIBRATION_SKIP_REASON = "Vibrations disabled in GUI (control trial)"
UNSELECTED_MATING_VIBRATION_SKIP_REASON = "Valid mating number not selected for vibration"
UNSELECTED_POST_MATING_VIBRATION_SKIP_REASON = (
    "Valid mating number not selected for post-mating vibration"
)
UNSELECTED_MATING_OPTOGENETIC_SKIP_REASON = (
    "Valid mating number not selected for optogenetic light"
)


@dataclass(frozen=True)
class RepeatingMatingSelection:
    """Select every Nth valid mating, or every valid mating except those multiples."""

    period: int
    include_multiples: bool = True

    def __post_init__(self):
        if self.period < 1:
            raise ValueError("Repeating mating period must be at least 1")


MatingSelection = frozenset[int] | RepeatingMatingSelection | None


@dataclass(frozen=True)
class VibrationBoutSettings:
    """Fixed relay timing selected for each scheduled vibration bout."""

    pulse_count: int
    pulse_duration_ms: int
    pauses_enabled: bool
    pause_duration_ms: int

    @property
    def planned_duration_seconds(self) -> float:
        """Return total relay-bout time, including gaps between pulses."""
        gap_count = max(0, self.pulse_count - 1)
        return (
            self.pulse_count * self.pulse_duration_ms
            + gap_count * self.pause_duration_ms
        ) / 1000.0


def parse_fps_setting(raw: str) -> tuple[bool, int]:
    """Return (auto_enabled, fixed_or_capture_fps) for the live FPS control."""
    text = raw.strip()
    if text.casefold() in {"auto", "autodetect", "auto-detect"}:
        return True, AUTO_FPS_FALLBACK_CAPTURE_FPS
    try:
        fps = int(text)
    except ValueError as exc:
        raise ValueError("FPS must be Auto or an integer from 1 to 30") from exc
    if not 1 <= fps <= 30:
        raise ValueError("FPS must be Auto or an integer from 1 to 30")
    return False, fps


def select_auto_experiment_fps(
    max_capacity_fps: float,
    headroom_fps: float = AUTO_FPS_HEADROOM,
    minimum_experiment_fps: int = AUTO_FPS_MIN_EXPERIMENT_FPS,
) -> int:
    """Choose a fixed rate below capacity without collapsing a low-rate camera to 1 FPS."""
    if not math.isfinite(max_capacity_fps) or max_capacity_fps <= 0:
        raise ValueError("Auto-FPS capacity must be a positive finite number")
    if not math.isfinite(headroom_fps) or headroom_fps < 0:
        raise ValueError("Auto-FPS headroom must be a non-negative finite number")
    if minimum_experiment_fps < 1:
        raise ValueError("Auto-FPS minimum experiment rate must be at least 1")

    reserved_target = int(math.floor(max_capacity_fps - headroom_fps))
    if reserved_target >= minimum_experiment_fps:
        return reserved_target

    measured_rate = max(1, int(round(max_capacity_fps)))
    return min(measured_rate, minimum_experiment_fps)


def parse_count_stop_settings(stop_after_raw: str, trailing_raw: str) -> tuple[int, float]:
    """Validate the count-controlled stop fields. Blank/zero disables count mode."""
    target_text = stop_after_raw.strip()
    try:
        target = int(target_text) if target_text else 0
    except ValueError as exc:
        raise ValueError("Stop after must be a whole number") from exc
    if target < 0:
        raise ValueError("Stop after cannot be negative")

    try:
        trailing = float(trailing_raw.strip())
    except ValueError as exc:
        raise ValueError("Trailing record time must be a number") from exc
    if not math.isfinite(trailing) or trailing < 0:
        raise ValueError("Trailing record time must be zero or greater")
    return target, trailing


def parse_vibrations_setting(raw: str) -> bool:
    """Return whether a GUI Yes/No vibration selection permits relay output."""
    value = raw.strip().casefold()
    if value in {"yes", "y"}:
        return True
    if value in {"no", "n"}:
        return False
    raise ValueError("Vibrations must be Yes or No")


def parse_vibration_bout_settings(
    pulse_count_raw: str,
    pulse_duration_ms_raw: str,
    pauses_enabled_raw: str,
    pause_duration_ms_raw: str,
) -> VibrationBoutSettings:
    """Validate the GUI's pulse count, pulse length, and between-pulse gap."""
    try:
        pulse_count = int(pulse_count_raw.strip())
    except ValueError as exc:
        raise ValueError("Pulses must be a whole number of 1 or greater") from exc
    if pulse_count < 1:
        raise ValueError("Pulses must be a whole number of 1 or greater")

    try:
        pulse_duration_ms = int(pulse_duration_ms_raw.strip())
    except ValueError as exc:
        raise ValueError(
            "Pulse length must be a whole number of milliseconds (1 or greater)"
        ) from exc
    if pulse_duration_ms < 1:
        raise ValueError(
            "Pulse length must be a whole number of milliseconds (1 or greater)"
        )

    pauses_text = pauses_enabled_raw.strip().casefold()
    if pauses_text in {"yes", "y"}:
        pauses_enabled = True
    elif pauses_text in {"no", "n"}:
        pauses_enabled = False
    else:
        raise ValueError("Pause between pulses must be Yes or No")

    if pauses_enabled:
        try:
            pause_duration_ms = int(pause_duration_ms_raw.strip())
        except ValueError as exc:
            raise ValueError(
                "Pause length must be a whole number of milliseconds (1 or greater)"
            ) from exc
        if pause_duration_ms < 1:
            raise ValueError(
                "Pause length must be a whole number of milliseconds (1 or greater)"
            )
    else:
        # Ignore the disabled entry. A zero gap tells the controller to keep the
        # relay on continuously across logical pulse boundaries.
        pause_duration_ms = 0

    return VibrationBoutSettings(
        pulse_count=pulse_count,
        pulse_duration_ms=pulse_duration_ms,
        pauses_enabled=pauses_enabled,
        pause_duration_ms=pause_duration_ms,
    )


def format_vibration_bout(settings: VibrationBoutSettings) -> str:
    """Describe one configured bout in the same units shown in the GUI."""
    pulse_text = (
        f"{settings.pulse_count} x {settings.pulse_duration_ms} ms pulse"
        f"{'s' if settings.pulse_count != 1 else ''}"
    )
    gap_count = max(0, settings.pulse_count - 1)
    if gap_count and settings.pauses_enabled:
        gap_text = (
            f" + {gap_count} x {settings.pause_duration_ms} ms gap"
            f"{'s' if gap_count != 1 else ''}"
        )
        continuity_text = ""
    elif gap_count:
        gap_text = " + no gaps"
        continuity_text = " continuous"
    else:
        gap_text = ""
        continuity_text = " continuous"
    return (
        f"{pulse_text}{gap_text} = {settings.planned_duration_seconds:g} s"
        f"{continuity_text}"
    )


def parse_optogenetics_setting(raw: str) -> bool:
    """Return whether a GUI Yes/No selection enables optogenetic output."""
    value = raw.strip().casefold()
    if value in {"yes", "y"}:
        return True
    if value in {"no", "n"}:
        return False
    raise ValueError("Optogenetics must be Yes or No")


def parse_run_until_stopped_setting(raw: str) -> bool:
    """Return whether this session has no automatic duration or mating-count stop."""
    value = raw.strip().casefold()
    if value in {"yes", "y"}:
        return True
    if value in {"no", "n"}:
        return False
    raise ValueError("Run until stopped must be Yes or No")


def normalize_optogenetic_blocks(
    blocks: List[OptogeneticBlock],
) -> List[OptogeneticBlock]:
    """Validate and sort light-state transitions without retaining runtime flags."""
    normalized = []
    seen_times = set()
    for block in blocks:
        time_seconds = float(block.time_seconds)
        if not math.isfinite(time_seconds) or time_seconds < 0:
            raise ValueError("Optogenetic transition times must be zero or greater")
        time_key = round(time_seconds, 9)
        if time_key in seen_times:
            raise ValueError(
                f"Optogenetic schedule has more than one transition at "
                f"{time_seconds / 60:g} min"
            )
        seen_times.add(time_key)
        normalized.append(OptogeneticBlock(time_seconds, bool(block.light_on)))
    normalized.sort(key=lambda block: block.time_seconds)
    return normalized


def parse_optogenetic_schedule(raw: str) -> List[OptogeneticBlock]:
    """Parse an unlimited minute/state schedule such as ``8:on,28:off``."""
    text = raw.strip()
    if not text:
        return []
    blocks = []
    for token in re.split(r"[,;\n]+", text):
        item = token.strip()
        if not item:
            continue
        match = re.fullmatch(
            r"([+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?::|=|\s)\s*(on|off)",
            item,
            flags=re.IGNORECASE,
        )
        if match is None:
            raise ValueError(
                "Optogenetic schedule must use minute/state transitions such as "
                "8:on,28:off"
            )
        minutes = float(match.group(1))
        blocks.append(
            OptogeneticBlock(
                time_seconds=minutes * 60.0,
                light_on=match.group(2).casefold() == "on",
            )
        )
    return normalize_optogenetic_blocks(blocks)


def format_optogenetic_schedule(blocks: List[OptogeneticBlock]) -> str:
    """Return a compact minute-based schedule for the GUI and log."""
    normalized = normalize_optogenetic_blocks(blocks)
    if not normalized:
        return "no transitions"
    return ", ".join(
        f"{block.time_seconds / 60:g} min {'ON' if block.light_on else 'OFF'}"
        for block in normalized
    )


def parse_vibration_mating_selection(
    raw: str,
    field_label: str = "Vibrate on mating(s)",
) -> MatingSelection:
    """Parse fixed mating numbers or an unlimited repeating valid-order rule."""
    text = raw.strip()
    if text.casefold() == "all" or text == "*":
        return None
    if not text:
        raise ValueError(
            f"{field_label} must be All, Every 6, All except every 6, "
            "or numbers such as 1,3,5"
        )

    repeating = re.fullmatch(
        r"(?:(all)\s+)?(?:(except)\s+)?every\s+"
        r"([+]?\d+)(?:st|nd|rd|th)?",
        text,
        flags=re.IGNORECASE,
    )
    if repeating is not None:
        has_all = repeating.group(1) is not None
        excludes_multiples = repeating.group(2) is not None
        if has_all and not excludes_multiples:
            raise ValueError(
                f"{field_label} must use Every 6 or All except every 6"
            )
        period = int(repeating.group(3))
        if period < 1:
            raise ValueError("Repeating mating period must be at least 1")
        return RepeatingMatingSelection(
            period=period,
            include_multiples=not excludes_multiples,
        )

    selected = set()
    try:
        for item in text.split(","):
            token = item.strip()
            if not token:
                raise ValueError
            if "-" in token:
                bounds = [part.strip() for part in token.split("-")]
                if len(bounds) != 2:
                    raise ValueError
                first, last = (int(part) for part in bounds)
                if first < 1 or last < first:
                    raise ValueError
                selected.update(range(first, last + 1))
            else:
                mating_number = int(token)
                if mating_number < 1:
                    raise ValueError
                selected.add(mating_number)
    except ValueError as exc:
        raise ValueError(
            f"{field_label} must be All, Every 6, All except every 6, "
            "or positive numbers/ranges such as 1,3,5 or 2-4"
        ) from exc
    return frozenset(selected)


def parse_post_mating_delay(raw: str) -> float:
    """Parse the delay anchored to a finalized valid mating's observed end."""
    try:
        delay = float(raw.strip())
    except ValueError as exc:
        raise ValueError("After-mating delay must be a number of seconds") from exc
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("After-mating delay must be zero or greater")
    return delay


def vibration_mating_selected(selection: MatingSelection,
                              mating_number: int) -> bool:
    """Return whether scheduled relay output is allowed for this valid mating number."""
    if mating_number < 1:
        return False
    if selection is None:
        return True
    if isinstance(selection, RepeatingMatingSelection):
        is_multiple = mating_number % selection.period == 0
        return is_multiple if selection.include_multiples else not is_multiple
    return mating_number in selection


def format_ordinal(number: int) -> str:
    """Format a positive number as 1st, 2nd, 3rd, 4th, and so on."""
    remainder_100 = number % 100
    if 10 <= remainder_100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def format_mating_selection(selection: MatingSelection) -> str:
    """Return a plain-language description for the GUI log."""
    if selection is None:
        return "all valid matings"
    if isinstance(selection, RepeatingMatingSelection):
        ordinal = format_ordinal(selection.period)
        if selection.include_multiples:
            return f"every {ordinal} valid mating"
        return f"all valid matings except every {ordinal}"
    numbers = ", ".join(str(number) for number in sorted(selection))
    return f"valid mating number(s) {numbers}"


def mating_selection_metadata(selection: MatingSelection):
    """Convert a fixed or repeating selection into a JSON-safe value."""
    if selection is None:
        return "all"
    if isinstance(selection, RepeatingMatingSelection):
        return {
            "mode": (
                "every_nth"
                if selection.include_multiples
                else "all_except_every_nth"
            ),
            "period": selection.period,
            "description": format_mating_selection(selection),
        }
    return sorted(selection)


def punishment_bout_may_continue(mating_active: bool,
                                 post_mating_bout_active: bool) -> bool:
    """Post-end bouts finish their pulses even though no mating remains active."""
    return bool(mating_active) or bool(post_mating_bout_active)


def validate_vibration_mating_selection(
    selection: MatingSelection,
    stop_after_matings: int,
    selection_label: str = "Valid vibration mating",
) -> None:
    """Reject selected mating numbers that a count-limited session can never reach."""
    if selection is None or stop_after_matings <= 0:
        return
    if isinstance(selection, RepeatingMatingSelection):
        if (
            selection.include_multiples
            and selection.period > stop_after_matings
        ):
            raise ValueError(
                f"First selected {selection_label.lower()} "
                f"{selection.period} exceeds Stop after = {stop_after_matings}"
            )
        return
    unreachable = sorted(number for number in selection if number > stop_after_matings)
    if not unreachable:
        return
    label = "number" if len(unreachable) == 1 else "numbers"
    values = ", ".join(str(number) for number in unreachable)
    raise ValueError(
        f"{selection_label} {label} {values} exceed Stop after = {stop_after_matings}"
    )


def verification_enabled_for_session(configured_enabled: bool,
                                     vibrations_enabled: bool) -> bool:
    """Disable vibration-based verification when a session is a no-vibration control."""
    return bool(configured_enabled) and bool(vibrations_enabled)


def vibration_session_metadata(
    vibrations_enabled: bool,
    mating_selection: MatingSelection = None,
    post_mating_enabled: bool = False,
    post_mating_delay_seconds: float = 0.0,
    post_mating_selection: MatingSelection = None,
    bout_settings: Optional[VibrationBoutSettings] = None,
) -> dict:
    """Return the JSON-safe record of the session's relay-vibration choice."""
    enabled = bool(vibrations_enabled)
    if bout_settings is None:
        bout_settings = VibrationBoutSettings(
            pulse_count=DEFAULT_PULSES_PER_PUNISHMENT,
            pulse_duration_ms=PULSE_DURATION_MAX_MS,
            pauses_enabled=PAUSE_DURATION_MAX_MS > 0,
            pause_duration_ms=PAUSE_DURATION_MAX_MS,
        )
    return {
        "enabled": enabled,
        "control_trial": not enabled,
        "skip_reason": None if enabled else CONTROL_TRIAL_VIBRATION_SKIP_REASON,
        "mating_selection": mating_selection_metadata(mating_selection),
        "mating_selection_basis": "valid_mating_order",
        "bout": {
            "pulse_count": bout_settings.pulse_count,
            "pulse_duration_ms": bout_settings.pulse_duration_ms,
            "pauses_between_pulses": bout_settings.pauses_enabled,
            "pause_duration_ms": bout_settings.pause_duration_ms,
            "planned_duration_s": bout_settings.planned_duration_seconds,
        },
        "post_mating": {
            "configured_enabled": bool(post_mating_enabled),
            "enabled": enabled and bool(post_mating_enabled),
            "delay_after_valid_end_s": float(post_mating_delay_seconds),
            "mating_selection": mating_selection_metadata(post_mating_selection),
            "mating_selection_basis": "finalized_valid_mating_order",
            "validity_gate": "minimum_duration_and_pair_evidence_after_rejoin",
        },
    }


def optogenetic_session_metadata(
    enabled: bool,
    mating_selection: MatingSelection,
    blocks: List[OptogeneticBlock],
    events: Optional[List[dict]] = None,
    light_active: bool = False,
) -> dict:
    """Return a JSON-safe audit of the configured and executed light protocol."""
    return {
        "enabled": bool(enabled),
        "mating_selection": mating_selection_metadata(mating_selection),
        "mating_selection_basis": "valid_mating_order",
        "end_behavior": "force_off_at_observed_mating_end",
        "schedule": [
            {
                "time_into_mating_s": float(block.time_seconds),
                "time_into_mating_min": float(block.time_seconds) / 60.0,
                "light_on": bool(block.light_on),
            }
            for block in normalize_optogenetic_blocks(blocks)
        ],
        "light_active": bool(light_active),
        "events": list(events or []),
    }


def format_session_timestamp(seconds: float) -> str:
    """Format a session-relative timestamp while retaining one-frame precision."""
    if not math.isfinite(seconds):
        return "--"
    seconds = max(0.0, seconds)
    hours, remainder = divmod(seconds, 3600.0)
    minutes, remainder = divmod(remainder, 60.0)
    if hours >= 1:
        return f"{int(hours)}:{int(minutes):02d}:{remainder:04.1f}"
    return f"{int(minutes)}:{remainder:04.1f}"


def display_mating_state(state: MatingState) -> str:
    """Return a plain-language description of the live detector state."""
    return {
        MatingState.BASELINE: "Waiting for pair",
        MatingState.MATING_CANDIDATE: "Checking pair",
        MatingState.MATING_TESTING: "Testing pair",
        MatingState.MATING_CONFIRMED: "Mating confirmed",
        MatingState.MATING_ENDED: "Mating ended",
    }.get(state, "Waiting for pair")


def confirmation_requirement_seconds(monitor) -> float:
    """Return the real persistence minimum used by this monitor, in seconds."""
    frames = getattr(monitor, "_persist_min_frames", None)
    fps = getattr(monitor, "camera_fps", None)
    if frames is not None and fps:
        try:
            return max(0.0, float(frames) / max(1.0, float(fps)))
        except (TypeError, ValueError):
            pass
    return max(0.0, float(config.PERSIST_MIN_SECONDS))


def confirmation_display(elapsed_s: float, requirement_s: float,
                         evidence_fraction: float | None,
                         required_fraction: float) -> tuple[str, str, str]:
    """Build GUI-only text for the real persistence gate, never the legacy 30 s timer."""
    elapsed = max(0.0, float(elapsed_s))
    requirement = max(0.0, float(requirement_s))
    required_evidence = min(1.0, max(0.0, float(required_fraction)))
    evidence = None if evidence_fraction is None else min(1.0, max(0.0, float(evidence_fraction)))
    evidence_text = "--" if evidence is None else f"{evidence:.0%}"
    if elapsed < requirement:
        remaining = requirement - elapsed
        return (
            f"Checking pair: {remaining:.1f}s left | pair evidence {evidence_text}",
            f"Check: {remaining:.1f}s left",
            "dark orange",
        )
    if evidence is not None and evidence < required_evidence:
        return (
            f"Checking pair: waiting for {required_evidence:.0%} pair evidence (now {evidence:.0%})",
            f"Check: evidence {evidence:.0%}",
            "dark orange",
        )
    return ("Checking pair: confirmation pending", "Check: confirming", "dark orange")


def mating_timeline_rows(monitor) -> list[tuple[str, str, str, str]]:
    """Return GUI timeline rows without modifying monitor or recording state."""
    if monitor is None:
        return []

    rows = []
    seen = set()

    def add_row(mating, end_time_s, status):
        """Append one mating once, using session-relative start and end text."""
        if mating is None or id(mating) in seen:
            return
        seen.add(id(mating))
        start_time_s = getattr(mating, "start_time_session", None)
        start_text = (
            format_session_timestamp(float(start_time_s))
            if start_time_s is not None else "--"
        )
        end_text = (
            format_session_timestamp(float(end_time_s))
            if end_time_s is not None else "--"
        )
        rows.append((
            int(getattr(mating, "event_id", 0) or 0),
            start_text,
            end_text,
            status,
            float(start_time_s) if start_time_s is not None else math.inf,
        ))

    def ended_status(mating):
        """Describe whether an ended event counted and whether it received a pulse."""
        failure = mating_validity_failure(
            mating,
            config.MIN_VALID_DURATION_SECONDS,
            config.MIN_VALID_PAIR_EVIDENCE_FRACTION,
        )
        if failure is None:
            status = "Ended"
        else:
            status = "Ended, not counted"
        punishments = list(getattr(mating, "scheduled_punishments", []) or [])
        if any(getattr(punishment, "delivered", False) for punishment in punishments):
            return f"{status} | pulse"
        if any(getattr(punishment, "skipped_reason", None) for punishment in punishments):
            return f"{status} | no pulse"
        return status

    for mating in getattr(monitor, "completed_matings", []):
        add_row(mating, getattr(mating, "end_time_session", None), ended_status(mating))
    for mating in getattr(monitor, "discarded_short_matings", []):
        add_row(mating, getattr(mating, "end_time_session", None), ended_status(mating))
    for record in getattr(monitor, "_pending_end", {}).values():
        add_row(record.get("mating"), record.get("ended_at"), "Checking rejoin")
    for mating in getattr(monitor, "_event_map", {}).values():
        add_row(mating, None, "Mating now")

    rows.sort(key=lambda row: (row[4], row[0]))
    return [(str(event_id), start, end, status) for event_id, start, end, status, _ in rows]


def completed_mating_count(monitor, min_duration_s: float) -> int:
    """Count finalized matings that satisfy the same live validity rules as export."""
    count = 0
    for mating in getattr(monitor, "completed_matings", []):
        if mating_validity_failure(
            mating,
            min_duration_s,
            config.MIN_VALID_PAIR_EVIDENCE_FRACTION,
        ) is None:
            count += 1
    return count


def valid_completed_matings_in_order(monitor, min_duration_s: float):
    """Return finalized valid matings in the order used by live count progression."""
    valid = []
    for mating in getattr(monitor, "completed_matings", []):
        if mating_validity_failure(
            mating,
            min_duration_s,
            config.MIN_VALID_PAIR_EVIDENCE_FRACTION,
        ) is None:
            valid.append((len(valid) + 1, mating))
    return valid


def confirmed_mating_count(monitor) -> int:
    """Count mating events confirmed by the detector, independently of relay outputs."""
    return max(0, int(getattr(monitor, "mating_counter", 0)))


def ended_mating_count(monitor, min_duration_s: float) -> int:
    """Count valid completed or pending-rejoin ends for the stop-after control."""
    completed = list(getattr(monitor, "completed_matings", []))
    count = completed_mating_count(monitor, min_duration_s)
    seen = {id(mating) for mating in completed}
    for rec in getattr(monitor, "_pending_end", {}).values():
        mating = rec.get("mating")
        if mating is None or id(mating) in seen:
            continue
        ended_at = rec.get("ended_at")
        if (ended_at is not None and mating_validity_failure(
                mating,
                min_duration_s,
                config.MIN_VALID_PAIR_EVIDENCE_FRACTION,
                end_time_session=ended_at,
        ) is None):
            count += 1
    return count


def current_valid_mating_number(monitor, min_duration_s: float) -> Optional[int]:
    """Return the current mating's protocol order, ignoring discarded detector events."""
    if getattr(monitor, "current_mating", None) is None:
        return None
    return ended_mating_count(monitor, min_duration_s) + 1


def monitor_mating_is_active(monitor, mating) -> bool:
    """Verify that the monitor's current mating still has an active tracker event."""
    if monitor is None or mating is None:
        return False
    tracker = getattr(monitor, "tracker", None)
    if tracker is None:
        return getattr(monitor, "current_mating", None) is mating
    event_map = getattr(monitor, "_event_map", {})
    return any(
        event_map.get(event_id) is mating
        for event_id in getattr(tracker, "active_events", {})
    )


def mating_count_progress(monitor, min_duration_s: float) -> tuple[int, int]:
    """Return immediate confirmations and valid ended matings for the stop target."""
    return confirmed_mating_count(monitor), ended_mating_count(monitor, min_duration_s)


def live_valid_mating_count_text(monitor, min_duration_s: float) -> str:
    """Describe protocol count without exposing the raw detector-event serial number."""
    valid_ended = ended_mating_count(monitor, min_duration_s)
    current_number = current_valid_mating_number(monitor, min_duration_s)
    if current_number is not None:
        return f"{valid_ended} ended | current #{current_number}"
    return f"{valid_ended} ended"


def advance_count_stop(deadline: Optional[float], ended_count: int, target: int,
                       trailing_s: float, now: float) -> tuple[Optional[float], bool, bool]:
    """Arm after the target ends; cancel if a pending end rejoins before the tail expires."""
    if target <= 0 or ended_count < target:
        return None, False, False
    if deadline is not None:
        return deadline, False, now >= deadline
    deadline = now + trailing_s
    return deadline, True, now >= deadline


def duration_limit_reached(
    elapsed_s: float,
    duration_limit_s: float,
    mating_target: int,
    run_until_stopped: bool = False,
) -> bool:
    """The duration limit applies only to duration-controlled sessions."""
    return (
        not run_until_stopped
        and mating_target <= 0
        and elapsed_s >= duration_limit_s
    )


def preview_model_detections(frame, fly_detector, mating_detector):
    """Run the model set appropriate for the current preview mode."""
    if config.PAIR_ONLY:
        return [], mating_detector.detect(frame) if mating_detector else []
    fly_detections = fly_detector.detect(frame) if fly_detector else []
    mating_detections = mating_detector.detect(frame) if mating_detector else []
    return fly_detections, mating_detections


def preview_fly_detections(detections, mating_monitor=None):
    """Return real fly-model detections suitable for the green preview overlay."""
    if config.PAIR_ONLY:
        return []
    if mating_monitor:
        return mating_monitor.filter_detections(detections)
    filtered = [d for d in detections if d.confidence >= MIN_DETECTION_CONFIDENCE]
    filtered.sort(key=lambda detection: detection.confidence, reverse=True)
    return filtered[:MAX_DETECTIONS]


class FlyCalibrationFrame(tk.Toplevel):
    """Modal window that measures one fly's length in image pixels."""

    def __init__(self, parent, frame: np.ndarray, detections: List[FlyDetection], callback):
        """Display a frozen frame and return the accepted two-click measurement."""
        super().__init__(parent)
        self.title("Calibrate Fly Length")
        self.callback = callback
        self.frame = frame
        self.detections = detections
        
        # State
        self.points: List[Tuple[int, int]] = []
        
        # Calculate display size
        self.display_size = 600
        self.scale = self.display_size / frame.shape[0]
        
        self._setup_ui()
        
        # Make modal
        self.transient(parent)
        self.grab_set()
    
    def _setup_ui(self):
        """Create the instruction label, image canvas, status, and buttons."""
        # Instructions
        instructions = (
            "Click on the HEAD and ABDOMEN of one fly to measure its length.\n"
            "This measurement will be used to detect mating behavior."
        )
        ttk.Label(self, text=instructions, wraplength=500).pack(pady=10, padx=10)
        
        # Canvas for image
        self.canvas = tk.Canvas(self, width=self.display_size, height=self.display_size, 
                               cursor="crosshair")
        self.canvas.pack(padx=10, pady=5)
        
        # Convert and display image
        display_frame = cv2.resize(self.frame, (self.display_size, self.display_size))
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        # Draw detection boxes
        for det in self.detections:
            x1, y1, x2, y2 = [int(c * self.scale) for c in det.bbox]
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(display_frame))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # Bind click event
        self.canvas.bind("<Button-1>", self._on_click)
        
        # Status label
        self.status_label = ttk.Label(self, text="Click on fly head...")
        self.status_label.pack(pady=5)
        
        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="Reset", command=self._reset).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(side=tk.LEFT, padx=5)
    
    def _on_click(self, event):
        """Collect head and abdomen clicks, then ask the operator to accept."""
        x, y = event.x, event.y
        
        # Draw point
        r = 5
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='red', outline='white', width=2)
        
        self.points.append((x, y))
        
        if len(self.points) == 1:
            self.status_label.config(text="Now click on fly abdomen...")
        
        elif len(self.points) == 2:
            # Draw line
            x1, y1 = self.points[0]
            x2, y2 = self.points[1]
            self.canvas.create_line(x1, y1, x2, y2, fill='yellow', width=2)
            
            # Calculate length in original pixels
            length_display = math.sqrt((x2-x1)**2 + (y2-y1)**2)
            length_original = length_display / self.scale
            
            self.status_label.config(text=f"Fly length: {length_original:.1f} pixels")
            
            # Ask to confirm
            if messagebox.askyesno("Confirm", 
                f"Fly length measured: {length_original:.1f} pixels\n\nUse this measurement?"):
                self.callback(length_original)
                self.destroy()
            else:
                self._reset()
    
    def _reset(self):
        """Clear selected points and redraw the untouched calibration frame."""
        self.points = []
        self.status_label.config(text="Click on fly head...")
        
        # Redraw image
        display_frame = cv2.resize(self.frame, (self.display_size, self.display_size))
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        for det in self.detections:
            x1, y1, x2, y2 = [int(c * self.scale) for c in det.bbox]
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(display_frame))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)


class RulerCalibrationFrame(tk.Toplevel):
    """Modal window that converts a known chamber distance to pixels per mm."""
    
    def __init__(self, parent, frame: np.ndarray, known_distance_mm: float, callback):
        """Display a frozen frame and return an accepted pixels-per-mm value."""
        super().__init__(parent)
        self.title("Calibrate Scale (Ruler)")
        self.callback = callback
        self.frame = frame
        self.known_distance_mm = known_distance_mm
        
        # State
        self.points: List[Tuple[int, int]] = []
        
        # Calculate display size
        self.display_size = 600
        self.scale = self.display_size / frame.shape[0]
        
        self._setup_ui()
        
        # Make modal
        self.transient(parent)
        self.grab_set()
    
    def _setup_ui(self):
        """Create the two-point ruler instructions, canvas, status, and buttons."""
        # Instructions
        instructions = (
            f"Click on TWO POINTS that are exactly {self.known_distance_mm:.1f} mm apart.\n"
            f"(e.g., opposite edges of the {self.known_distance_mm:.0f}mm chamber diameter)\n\n"
            "This will calibrate the pixel-to-mm scale for movement tracking."
        )
        ttk.Label(self, text=instructions, wraplength=550).pack(pady=10, padx=10)
        
        # Canvas for image
        self.canvas = tk.Canvas(self, width=self.display_size, height=self.display_size, 
                               cursor="crosshair")
        self.canvas.pack(padx=10, pady=5)
        
        # Convert and display image
        display_frame = cv2.resize(self.frame, (self.display_size, self.display_size))
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(display_frame))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # Bind click event
        self.canvas.bind("<Button-1>", self._on_click)
        
        # Status label
        self.status_label = ttk.Label(self, text="Click on first point...")
        self.status_label.pack(pady=5)
        
        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="Reset", command=self._reset).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(side=tk.LEFT, padx=5)
    
    def _on_click(self, event):
        """Measure the two selected points and ask the operator to accept."""
        x, y = event.x, event.y
        
        # Draw point
        r = 5
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='blue', outline='white', width=2)
        
        self.points.append((x, y))
        
        if len(self.points) == 1:
            self.status_label.config(text="Now click on second point...")
        
        elif len(self.points) == 2:
            # Draw line
            x1, y1 = self.points[0]
            x2, y2 = self.points[1]
            self.canvas.create_line(x1, y1, x2, y2, fill='cyan', width=2)
            
            # Calculate length in original pixels
            length_display = math.sqrt((x2-x1)**2 + (y2-y1)**2)
            length_original = length_display / self.scale
            
            # Calculate pixels per mm
            pixels_per_mm = length_original / self.known_distance_mm
            
            self.status_label.config(
                text=f"Distance: {length_original:.1f} px = {self.known_distance_mm:.1f} mm "
                     f"→ {pixels_per_mm:.2f} px/mm"
            )
            
            # Ask to confirm
            if messagebox.askyesno("Confirm", 
                f"Measured: {length_original:.1f} pixels = {self.known_distance_mm:.1f} mm\n"
                f"Scale: {pixels_per_mm:.2f} pixels/mm\n\n"
                f"Use this calibration?"):
                self.callback(pixels_per_mm)
                self.destroy()
            else:
                self._reset()
    
    def _reset(self):
        """Clear selected points and redraw the original ruler frame."""
        self.points = []
        self.status_label.config(text="Click on first point...")
        
        # Redraw image
        display_frame = cv2.resize(self.frame, (self.display_size, self.display_size))
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(display_frame))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)


# Optogenetic schedule editor.

class OptogeneticConfigPopup(tk.Toplevel):
    """Popup window for an arbitrary minute-based light-transition schedule."""
    
    def __init__(self, parent, existing_blocks: List[OptogeneticBlock]):
        """Open a modal editor initialized from the current transition list."""
        super().__init__(parent)
        self.title("Configure Optogenetic Light")
        self.geometry("660x570")
        self.minsize(620, 480)
        self.blocks = normalize_optogenetic_blocks(existing_blocks)
        self.result = None
        self.rows = []
        self._build_ui()
        self.transient(parent)
        self.grab_set()
    
    def _build_ui(self):
        """Build the minute/state transition editor."""
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(main_frame, text="Optogenetic Light Schedule",
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        ttk.Label(main_frame, text="Each row changes the continuous light state at that minute of a mating.",
                 font=('Arial', 9)).pack(anchor=tk.W)
        ttk.Label(
            main_frame,
            text=(
                "Example: 8 min ON, then 28 min OFF = light from minute 8 through "
                "minute 28, or until that mating ends."
            ),
                 font=('Arial', 9), foreground='blue').pack(anchor=tk.W, pady=(0, 10))

        blocks_frame = ttk.LabelFrame(main_frame, text="State transitions", padding=8)
        blocks_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.rows_canvas = tk.Canvas(blocks_frame, height=245, highlightthickness=0)
        rows_scroll = ttk.Scrollbar(
            blocks_frame, orient=tk.VERTICAL, command=self.rows_canvas.yview
        )
        self.rows_frame = ttk.Frame(self.rows_canvas)
        self.rows_window = self.rows_canvas.create_window(
            (0, 0), window=self.rows_frame, anchor=tk.NW
        )
        self.rows_canvas.configure(yscrollcommand=rows_scroll.set)
        self.rows_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        rows_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.rows_frame.bind(
            "<Configure>",
            lambda _event: self.rows_canvas.configure(
                scrollregion=self.rows_canvas.bbox("all")
            ),
        )
        self.rows_canvas.bind(
            "<Configure>",
            lambda event: self.rows_canvas.itemconfigure(
                self.rows_window, width=event.width
            ),
        )

        initial_blocks = self.blocks or [
            OptogeneticBlock(8 * 60.0, True),
            OptogeneticBlock(28 * 60.0, False),
        ]
        for block in initial_blocks:
            self._add_transition(block.time_seconds / 60.0, block.light_on)

        ttk.Button(
            main_frame,
            text="+ Add another transition",
            command=self._add_transition,
        ).pack(anchor=tk.W, pady=(4, 2))

        preview_frame = ttk.Frame(main_frame)
        preview_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(preview_frame, text="Preview:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
        self.preview_label = ttk.Label(
            preview_frame,
            text="",
            font=('Arial', 8),
            foreground='gray',
            wraplength=470,
        )
        self.preview_label.pack(side=tk.LEFT, padx=10)
        self._update_preview()

        button_frame = ttk.Frame(self, padding=10)
        button_frame.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Button(button_frame, text="OK", command=self._on_ok, width=15).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self._on_cancel, width=15).pack(side=tk.RIGHT)

    def _add_transition(self, minutes=None, light_on=False):
        """Append an editable transition row."""
        row_frame = ttk.Frame(self.rows_frame)
        row_frame.pack(fill=tk.X, pady=3)
        ttk.Label(row_frame, text="At").pack(side=tk.LEFT, padx=(4, 2))
        time_entry = ttk.Entry(row_frame, width=9)
        time_entry.pack(side=tk.LEFT, padx=2)
        if minutes is not None:
            time_entry.insert(0, f"{float(minutes):g}")
        ttk.Label(row_frame, text="minutes:").pack(side=tk.LEFT, padx=(2, 8))
        light_var = tk.BooleanVar(value=bool(light_on))
        ttk.Radiobutton(
            row_frame, text="Light ON", variable=light_var, value=True
        ).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(
            row_frame, text="Light OFF", variable=light_var, value=False
        ).pack(side=tk.LEFT, padx=4)
        row = {
            "frame": row_frame,
            "entry": time_entry,
            "light_var": light_var,
        }
        ttk.Button(
            row_frame,
            text="Remove",
            command=lambda current=row: self._remove_transition(current),
            width=8,
        ).pack(side=tk.RIGHT, padx=4)
        self.rows.append(row)
        time_entry.bind("<KeyRelease>", lambda _event: self._update_preview())
        light_var.trace_add("write", lambda *_args: self._update_preview())
        self._update_preview()
        self.after_idle(
            lambda: self.rows_canvas.yview_moveto(1.0)
            if hasattr(self, "rows_canvas") else None
        )

    def _remove_transition(self, row):
        """Remove one transition without imposing a schedule-size limit."""
        if row not in self.rows:
            return
        self.rows.remove(row)
        row["frame"].destroy()
        self._update_preview()

    def _read_blocks(self, strict: bool) -> List[OptogeneticBlock]:
        """Parse editor rows into sorted transitions.

        In strict mode an incomplete or invalid row raises ``ValueError``. Preview
        mode ignores incomplete rows while the operator is still typing.
        """
        blocks = []
        for index, row in enumerate(self.rows, start=1):
            raw = row["entry"].get().strip()
            if not raw:
                if strict:
                    raise ValueError(f"Transition {index} needs a time in minutes")
                continue
            try:
                minutes = float(raw)
            except ValueError as exc:
                if strict:
                    raise ValueError(
                        f"Transition {index} has an invalid minute value"
                    ) from exc
                continue
            if not math.isfinite(minutes) or minutes < 0:
                if strict:
                    raise ValueError(
                        f"Transition {index} time must be zero or greater"
                    )
                continue
            blocks.append(
                OptogeneticBlock(minutes * 60.0, row["light_var"].get())
            )
        return normalize_optogenetic_blocks(blocks)

    def _update_preview(self):
        """Update preview of light schedule."""
        try:
            blocks = self._read_blocks(strict=False)
        except ValueError:
            blocks = []
        if not blocks:
            if hasattr(self, "preview_label"):
                self.preview_label.config(text="No valid transitions")
            return
        preview = []
        for index, block in enumerate(blocks):
            start_min = block.time_seconds / 60.0
            if index + 1 < len(blocks):
                next_min = blocks[index + 1].time_seconds / 60.0
                preview.append(
                    f"{start_min:g}-{next_min:g} min: "
                    f"{'ON' if block.light_on else 'OFF'}"
                )
            else:
                preview.append(
                    f"{start_min:g} min onward: "
                    f"{'ON' if block.light_on else 'OFF'}"
                )
        if hasattr(self, "preview_label"):
            self.preview_label.config(text=" | ".join(preview))
    
    def _on_ok(self):
        """OK button clicked."""
        try:
            self.result = self._read_blocks(strict=True)
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return
        self.destroy()
    
    def _on_cancel(self):
        """Cancel button clicked."""
        self.result = None
        self.destroy()


# Main application window.

class MainApplication(tk.Tk):
    """Own the live session, widgets, hardware objects, and frame loop."""
    
    def __init__(self):
        """Build application state and widgets without starting camera capture."""
        super().__init__()
        
        self.title("Fly Mating Detector")
        self.geometry("1000x700")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        
        # Long-lived hardware and processing objects. They are created lazily so the
        # window can still open when a camera, model, or Arduino is unavailable.
        self.camera: Optional[CameraHandler] = None
        self.detector: Optional[YOLODetector] = None
        self.mating_detector: Optional[YOLODetector] = None
        self.punishment: Optional[PunishmentController] = None
        self.optogenetic: Optional[OptogeneticController] = None
        self.mating_monitor: Optional[MatingMonitor] = None
        self.video_recorder: Optional[VideoRecorder] = None
        self.data_logger: Optional[ExcelDataLogger] = None
        self.threaded_processor: Optional[ThreadedFrameProcessor] = None
        self.last_processor_stats = {}
        
        # Camera and session state shared by button handlers and the frame loop.
        self.is_streaming = False
        self.is_live_mode = False
        self.fly_length_pixels: Optional[float] = None
        self.pixels_per_mm: float = 0.0
        self.session_start_time: Optional[float] = None
        self.camera_fps: int = CAMERA_FPS_DEFAULT
        self.camera_capture_fps: int = (
            AUTO_FPS_FALLBACK_CAPTURE_FPS if AUTO_FPS else CAMERA_FPS_DEFAULT
        )
        self.camera_driver_fps: Optional[float] = None
        self.auto_fps_enabled: bool = bool(AUTO_FPS)
        self.auto_fps_measured: Optional[float] = None
        
        try:
            self.optogenetic_blocks = parse_optogenetic_schedule(
                config.DEFAULT_OPTOGENETIC_SCHEDULE
            )
        except ValueError as exc:
            logger.warning(
                "Invalid FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE; using 8:on,28:off: %s",
                exc,
            )
            self.optogenetic_blocks = parse_optogenetic_schedule("8:on,28:off")
        
        # Keep the unannotated frame so snapshots never contain GUI overlays.
        self.current_raw_frame: Optional[np.ndarray] = None
        self.snapshot_counter = 0
        self.snapshot_folder = os.path.expanduser("~/snapshots")
        
        # Duration mode is used only when the operator leaves the mating target blank.
        self.total_experiment_duration_sec: float = DEFAULT_EXPERIMENT_DURATION_MIN * 60

        # In count mode, the stop tail starts after the requested number of valid
        # matings has ended. A rejoin cancels that deadline until the end is final.
        self.stop_after_matings: int = config.STOP_AFTER_MATINGS
        self.stop_trailing_sec: float = config.STOP_TRAILING_SECONDS
        self.session_run_until_stopped: bool = bool(
            config.DEFAULT_RUN_UNTIL_STOPPED
        )
        self.session_video_segment_seconds: float = float(
            config.VIDEO_SEGMENT_SECONDS
        )
        self.target_stop_time: Optional[float] = None
        self.session_vibrations_enabled: bool = True
        self.session_vibration_mating_numbers: MatingSelection = None
        self.session_vibration_bout_settings = VibrationBoutSettings(
            pulse_count=DEFAULT_PULSES_PER_PUNISHMENT,
            pulse_duration_ms=PULSE_DURATION_MAX_MS,
            pauses_enabled=PAUSE_DURATION_MAX_MS > 0,
            pause_duration_ms=PAUSE_DURATION_MAX_MS,
        )
        self.session_post_mating_vibrations_enabled: bool = False
        self.session_post_mating_delay_seconds: float = 0.0
        self.session_post_mating_vibration_numbers: MatingSelection = None
        self.session_optogenetics_enabled: bool = False
        self.session_optogenetic_mating_numbers: MatingSelection = None
        self.session_optogenetic_events = []
        self._optogenetic_transition_states = {}
        self._optogenetic_interrupted_mating_ids = set()
        self._optogenetic_active_mating_identity = None
        self._optogenetic_active_valid_number = None
        self._post_mating_processed_ids = set()
        self._post_mating_deferred_record_ids = set()
        self._post_mating_bout_active = False
        self._count_stop_post_hold_logged = False

        # Every session artifact shares this prefix. The temporary log handler is
        # installed only while a session is active and is removed during cleanup.
        self.logger = logging.getLogger("mating_detector_v7.gui")
        self.session_output_prefix: Optional[str] = None
        self.session_log_handler: Optional[logging.Handler] = None
        self.session_log_previous_root_level: Optional[int] = None
        self.session_summary_path: Optional[str] = None
        self.session_started_at_real: Optional[datetime] = None
        self.session_status: str = "idle"
        self.session_stop_reason: Optional[str] = None
        self.session_video_ok: Optional[bool] = None
        self.session_excel_ok: Optional[bool] = None
        self.session_artifact_errors = []
        self.session_elapsed_at_stop: Optional[float] = None
        self._last_summary_write_monotonic: float = 0.0
        self._last_summary_signature = None
        self._mating_timeline_signature = None

        # Build the window before attempting optional hardware connections.
        self._build_ui()
        
        # Try the Arduino at startup. The GUI reports its state when an experiment
        # actually requires vibration or optogenetic output.
        self.punishment = PunishmentController()
        self.punishment.connect()
        
        # Both output modes share the same serial connection and firmware.
        self.optogenetic = OptogeneticController(self.punishment.serial_port)
        
        # The Tk callback keeps preview, live processing, and status displays moving.
        self._update_frame()
    
    def _build_ui(self):
        """Build the user interface."""
        # Main container
        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - video display
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.video_label = ttk.Label(left_frame)
        self.video_label.pack(pady=5)
        
        # Create placeholder image
        placeholder = Image.new('RGB', (OUTPUT_SIZE, OUTPUT_SIZE), color='gray')
        self.placeholder_photo = ImageTk.PhotoImage(placeholder)
        self.video_label.configure(image=self.placeholder_photo)
        
        # Status labels
        status_frame = ttk.Frame(left_frame)
        status_frame.pack(fill=tk.X, pady=5)
        
        preview_status = "Pair boxes: --" if config.PAIR_ONLY else "Flies detected: --"
        self.flies_label = ttk.Label(status_frame, text=preview_status)
        self.flies_label.pack(side=tk.LEFT, padx=10)
        
        self.state_label = ttk.Label(status_frame, text="State: --")
        self.state_label.pack(side=tk.LEFT, padx=10)
        
        self.candidate_timer_label = ttk.Label(status_frame, text="")
        self.candidate_timer_label.pack(side=tk.LEFT, padx=10)
        
        # Capture FPS and processed FPS are shown separately during a live run.
        self.fps_label = ttk.Label(status_frame, text="FPS: --")
        self.fps_label.pack(side=tk.RIGHT, padx=10)
        
        # Mating info
        mating_frame = ttk.Frame(left_frame)
        mating_frame.pack(fill=tk.X, pady=5)
        
        self.mating_duration_label = ttk.Label(mating_frame, text="Mating onset / duration: --")
        self.mating_duration_label.pack(side=tk.LEFT, padx=10)
        
        self.movement_label = ttk.Label(mating_frame, text="Movement: --")
        self.movement_label.pack(side=tk.LEFT, padx=10)
        
        self.post_punishment_label = ttk.Label(mating_frame, text="")
        self.post_punishment_label.pack(side=tk.LEFT, padx=10)
        
        # Control buttons on left side
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=5, padx=10)
        
        self.stream_btn = ttk.Button(btn_frame, text="Start Stream", command=self._toggle_streaming)
        self.stream_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,5))
        
        self.live_btn = ttk.Button(btn_frame, text="Start Experiment", 
                                   command=self._toggle_live_mode, state=tk.DISABLED)
        self.live_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5,0))
        
        # Stop & Save stays visually distinct because it is the safe manual exit.
        btn_frame2 = ttk.Frame(left_frame)
        btn_frame2.pack(fill=tk.X, pady=(0,5), padx=10)
        
        self.stop_save_btn = tk.Button(btn_frame2, text="Stop & Save", 
                                        command=self._stop_and_save,
                                        state=tk.DISABLED,
                                        bg='#cc4444', fg='white',
                                        activebackground='#aa3333', activeforeground='white',
                                        font=('Arial', 10, 'bold'))
        self.stop_save_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,5))
        
        # Snapshots save the current raw frame for later model training.
        self.snapshot_btn = tk.Button(btn_frame2, text="[S] Snapshot", 
                                       command=self._take_snapshot,
                                       state=tk.DISABLED,
                                       bg='#4488cc', fg='white',
                                       activebackground='#3366aa', activeforeground='white',
                                       font=('Arial', 10, 'bold'))
        self.snapshot_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5,0))
        
        # Right panel - controls (narrower)
        right_frame = ttk.Frame(main_frame, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        right_frame.pack_propagate(False)
        
        # Model and camera-rate controls.
        setup_frame = ttk.LabelFrame(right_frame, text="Models")
        setup_frame.pack(fill=tk.X, pady=2)
        
        if config.PAIR_ONLY:
            ttk.Label(
                setup_frame,
                text="Pair-only mode: only the pair model is used",
                foreground="gray",
            ).pack(anchor=tk.W, padx=3, pady=2)
        else:
            fly_model_row = ttk.Frame(setup_frame)
            fly_model_row.pack(fill=tk.X, padx=3, pady=2)
            ttk.Label(fly_model_row, text="Fly:", width=6).pack(side=tk.LEFT)
            self.model_path_var = tk.StringVar(value=str(DEFAULT_FLY_MODEL_PATH))
            ttk.Entry(
                fly_model_row, textvariable=self.model_path_var, width=14
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)
            ttk.Button(
                fly_model_row, text="...", command=self._browse_model, width=2
            ).pack(side=tk.LEFT, padx=1)
        
        # The mating-model field accepts PyTorch, TensorRT, and ONNX weights.
        mating_model_row = ttk.Frame(setup_frame)
        mating_model_row.pack(fill=tk.X, padx=3, pady=2)
        ttk.Label(mating_model_row, text="Mating:", width=6).pack(side=tk.LEFT)
        self.mating_model_path_var = tk.StringVar(value=str(DEFAULT_MATING_MODEL_PATH))
        ttk.Entry(mating_model_row, textvariable=self.mating_model_path_var, width=14).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(mating_model_row, text="...", command=self._browse_mating_model, width=2).pack(side=tk.LEFT, padx=1)
        ttk.Button(
            mating_model_row,
            text="Load" if config.PAIR_ONLY else "Load both",
            command=self._load_models,
            width=7,
        ).pack(side=tk.LEFT)
        
        # Auto benchmarks the real processing path; fixed values bypass that step.
        fps_row = ttk.Frame(setup_frame)
        fps_row.pack(fill=tk.X, padx=3, pady=2)
        ttk.Label(fps_row, text="FPS:", width=6).pack(side=tk.LEFT)
        self.camera_fps_var = tk.StringVar(
            value="Auto" if AUTO_FPS else str(CAMERA_FPS_DEFAULT)
        )
        self.camera_fps_input = ttk.Combobox(
            fps_row,
            textvariable=self.camera_fps_var,
            values=("Auto", "5", "10", "15", "20", "30"),
            width=5,
        )
        self.camera_fps_input.pack(side=tk.LEFT)
        ttk.Label(fps_row, text="(Auto or 1-30)").pack(side=tk.LEFT, padx=3)
        self.model_status_label = ttk.Label(fps_row, text="[No models]", foreground="gray")
        self.model_status_label.pack(side=tk.RIGHT)
        
        # Calibration section - compact
        calib_frame = ttk.LabelFrame(right_frame, text="Calibration")
        calib_frame.pack(fill=tk.X, pady=2)
        
        calib_row1 = ttk.Frame(calib_frame)
        calib_row1.pack(fill=tk.X, padx=3, pady=1)
        ttk.Button(calib_row1, text="Fly Length", command=self._start_fly_calibration, width=10).pack(side=tk.LEFT)
        self.fly_length_label = ttk.Label(calib_row1, text="-- px")
        self.fly_length_label.pack(side=tk.LEFT, padx=5)
        
        calib_row2 = ttk.Frame(calib_frame)
        calib_row2.pack(fill=tk.X, padx=3, pady=1)
        ttk.Button(calib_row2, text="Scale", command=self._start_ruler_calibration, width=10).pack(side=tk.LEFT)
        self.ruler_length_var = tk.StringVar(value="40")
        ttk.Entry(calib_row2, textvariable=self.ruler_length_var, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Label(calib_row2, text="mm").pack(side=tk.LEFT)
        self.pixels_per_mm_label = ttk.Label(calib_row2, text="-- px/mm")
        self.pixels_per_mm_label.pack(side=tk.LEFT, padx=5)
        
        # Experiment section - combined timing + settings
        exp_frame = ttk.LabelFrame(right_frame, text="Experiment")
        exp_frame.pack(fill=tk.X, pady=2)
        
        # Name row
        name_row = ttk.Frame(exp_frame)
        name_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(name_row, text="Name:").pack(side=tk.LEFT)
        self.exp_name_var = tk.StringVar(value=f"mating_{datetime.now().strftime('%Y%m%d_%H%M')}")
        ttk.Entry(name_row, textvariable=self.exp_name_var, width=22).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        # Duration + Pulses row
        timing_row = ttk.Frame(exp_frame)
        timing_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(timing_row, text="Dur:").pack(side=tk.LEFT)
        self.total_duration_var = tk.StringVar(value=str(DEFAULT_EXPERIMENT_DURATION_MIN))
        self.total_duration_entry = ttk.Entry(
            timing_row, textvariable=self.total_duration_var, width=4
        )
        self.total_duration_entry.pack(side=tk.LEFT)
        ttk.Label(timing_row, text="min  Pulses:").pack(side=tk.LEFT)
        self.pulses_per_punishment_var = tk.StringVar(value=str(DEFAULT_PULSES_PER_PUNISHMENT))
        self.pulses_per_punishment_input = ttk.Entry(
            timing_row,
            textvariable=self.pulses_per_punishment_var,
            width=3,
        )
        self.pulses_per_punishment_input.pack(side=tk.LEFT)

        vibration_timing_row = ttk.Frame(exp_frame)
        vibration_timing_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(vibration_timing_row, text="Pulse (ms):").pack(side=tk.LEFT)
        self.vibration_pulse_ms_var = tk.StringVar(
            value=str(PULSE_DURATION_MAX_MS)
        )
        self.vibration_pulse_ms_input = ttk.Entry(
            vibration_timing_row,
            textvariable=self.vibration_pulse_ms_var,
            width=4,
        )
        self.vibration_pulse_ms_input.pack(side=tk.LEFT, padx=(2, 0))
        ttk.Label(vibration_timing_row, text="  Gaps:").pack(side=tk.LEFT)
        self.vibration_pauses_var = tk.StringVar(
            value=("Yes" if PAUSE_DURATION_MAX_MS > 0 else "No")
        )
        self.vibration_pauses_input = ttk.Combobox(
            vibration_timing_row,
            textvariable=self.vibration_pauses_var,
            values=("Yes", "No"),
            state="readonly",
            width=3,
        )
        self.vibration_pauses_input.pack(side=tk.LEFT, padx=2)

        vibration_gap_row = ttk.Frame(exp_frame)
        vibration_gap_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(vibration_gap_row, text="Gap between pulses (ms):").pack(
            side=tk.LEFT
        )
        self.vibration_pause_ms_var = tk.StringVar(
            value=str(PAUSE_DURATION_MAX_MS)
        )
        self.vibration_pause_ms_input = ttk.Entry(
            vibration_gap_row,
            textvariable=self.vibration_pause_ms_var,
            width=4,
        )
        self.vibration_pause_ms_input.pack(side=tk.LEFT, padx=2)

        self.vibration_bout_preview_label = ttk.Label(
            exp_frame,
            text="",
            foreground="gray",
            wraplength=285,
        )
        self.vibration_bout_preview_label.pack(fill=tk.X, padx=5, pady=(0, 1))
        self.pulses_per_punishment_var.trace_add(
            "write", self._sync_vibration_bout_controls
        )
        self.vibration_pulse_ms_var.trace_add(
            "write", self._sync_vibration_bout_controls
        )
        self.vibration_pauses_var.trace_add(
            "write", self._sync_vibration_bout_controls
        )
        self.vibration_pause_ms_var.trace_add(
            "write", self._sync_vibration_bout_controls
        )
        self._sync_vibration_bout_controls()

        manual_row = ttk.Frame(exp_frame)
        manual_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(manual_row, text="Run until stopped:").pack(side=tk.LEFT)
        self.run_until_stopped_var = tk.StringVar(
            value=("Yes" if config.DEFAULT_RUN_UNTIL_STOPPED else "No")
        )
        self.run_until_stopped_input = ttk.Combobox(
            manual_row,
            textvariable=self.run_until_stopped_var,
            values=("Yes", "No"),
            state="readonly",
            width=5,
        )
        self.run_until_stopped_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(
            manual_row,
            text="Yes = only Stop & Save ends the session",
            foreground="gray",
        ).pack(side=tk.LEFT, padx=3)

        # A blank target selects duration mode. Any positive whole number selects
        # count mode and makes the trailing recording interval editable here.
        stop_row = ttk.Frame(exp_frame)
        stop_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(stop_row, text="Stop after:").pack(side=tk.LEFT)
        self.stop_after_var = tk.StringVar(value=(str(config.STOP_AFTER_MATINGS)
                                                  if config.STOP_AFTER_MATINGS > 0 else ""))
        self.stop_after_input = ttk.Entry(
            stop_row,
            textvariable=self.stop_after_var,
            width=7,
        )
        self.stop_after_input.pack(side=tk.LEFT)
        ttk.Label(stop_row, text="matings, then record").pack(side=tk.LEFT)
        self.stop_trailing_var = tk.StringVar(value=str(int(config.STOP_TRAILING_SECONDS)))
        self.stop_trailing_input = ttk.Entry(
            stop_row,
            textvariable=self.stop_trailing_var,
            width=4,
        )
        self.stop_trailing_input.pack(side=tk.LEFT)
        ttk.Label(stop_row, text="s").pack(side=tk.LEFT)
        self.stop_after_var.trace_add("write", self._sync_stop_control_state)
        self.run_until_stopped_var.trace_add("write", self._sync_stop_control_state)
        self._sync_stop_control_state()

        # Punishment timepoints row
        punish_row = ttk.Frame(exp_frame)
        punish_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(punish_row, text="During mating at (min):").pack(side=tk.LEFT)
        self.punishment_times_var = tk.StringVar(
            value=config.DEFAULT_DURING_VIBRATION_TIMEPOINTS_MIN
        )
        ttk.Entry(punish_row, textvariable=self.punishment_times_var, width=15).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)

        vibration_row = ttk.Frame(exp_frame)
        vibration_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(vibration_row, text="Vibrations:").pack(side=tk.LEFT)
        self.vibrations_enabled_var = tk.StringVar(
            value=("Yes" if config.DEFAULT_VIBRATIONS_ENABLED else "No")
        )
        self.vibrations_enabled_input = ttk.Combobox(
            vibration_row,
            textvariable=self.vibrations_enabled_var,
            values=("Yes", "No"),
            state="readonly",
            width=5,
        )
        self.vibrations_enabled_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(vibration_row, text="No = control trial (relay stays off)", foreground="gray").pack(
            side=tk.LEFT, padx=3
        )

        vibration_matings_row = ttk.Frame(exp_frame)
        vibration_matings_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(vibration_matings_row, text="During pulse on valid mating(s):").pack(side=tk.LEFT)
        self.vibration_matings_var = tk.StringVar(
            value=config.DEFAULT_DURING_VIBRATION_MATINGS
        )
        self.vibration_matings_input = ttk.Entry(
            vibration_matings_row,
            textvariable=self.vibration_matings_var,
            width=18,
        )
        self.vibration_matings_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(
            vibration_matings_row,
            text="All, Every 6, or 1,3,5",
            foreground="gray",
        ).pack(side=tk.LEFT, padx=3)

        post_mating_row = ttk.Frame(exp_frame)
        post_mating_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(post_mating_row, text="After valid mating ends:").pack(side=tk.LEFT)
        self.post_mating_vibrations_var = tk.StringVar(
            value=("Yes" if config.DEFAULT_POST_MATING_VIBRATIONS_ENABLED else "No")
        )
        self.post_mating_vibrations_input = ttk.Combobox(
            post_mating_row,
            textvariable=self.post_mating_vibrations_var,
            values=("Yes", "No"),
            state="readonly",
            width=4,
        )
        self.post_mating_vibrations_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(post_mating_row, text="wait").pack(side=tk.LEFT)
        self.post_mating_delay_var = tk.StringVar(
            value=f"{config.DEFAULT_POST_MATING_DELAY_SECONDS:g}"
        )
        self.post_mating_delay_input = ttk.Entry(
            post_mating_row,
            textvariable=self.post_mating_delay_var,
            width=5,
        )
        self.post_mating_delay_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(post_mating_row, text="s; on valid:").pack(side=tk.LEFT)
        self.post_mating_vibrations_matings_var = tk.StringVar(
            value=config.DEFAULT_POST_MATING_VIBRATION_MATINGS
        )
        self.post_mating_vibrations_matings_input = ttk.Entry(
            post_mating_row,
            textvariable=self.post_mating_vibrations_matings_var,
            width=18,
        )
        self.post_mating_vibrations_matings_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(post_mating_row, text="e.g. All except every 6", foreground="gray").pack(
            side=tk.LEFT, padx=2
        )
        
        opto_row = ttk.Frame(exp_frame)
        opto_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(opto_row, text="Optogenetics:").pack(side=tk.LEFT)
        self.optogenetics_enabled_var = tk.StringVar(
            value=("Yes" if config.DEFAULT_OPTOGENETICS_ENABLED else "No")
        )
        self.optogenetics_enabled_input = ttk.Combobox(
            opto_row,
            textvariable=self.optogenetics_enabled_var,
            values=("Yes", "No"),
            state="readonly",
            width=4,
        )
        self.optogenetics_enabled_input.pack(side=tk.LEFT, padx=2)
        ttk.Label(opto_row, text="on valid:").pack(side=tk.LEFT)
        self.optogenetic_matings_var = tk.StringVar(
            value=config.DEFAULT_OPTOGENETIC_MATINGS
        )
        self.optogenetic_matings_input = ttk.Entry(
            opto_row,
            textvariable=self.optogenetic_matings_var,
            width=8,
        )
        self.optogenetic_matings_input.pack(side=tk.LEFT, padx=2)
        self.opto_config_button = ttk.Button(
            opto_row,
            text="Schedule…",
            command=self._configure_optogenetic,
        )
        self.opto_config_button.pack(side=tk.LEFT, padx=2)
        self.opto_status_label = ttk.Label(
            opto_row,
            text=f"({format_optogenetic_schedule(self.optogenetic_blocks)})",
            foreground='gray',
        )
        self.opto_status_label.pack(side=tk.LEFT, padx=5)
        
        # Output directory row
        out_row = ttk.Frame(exp_frame)
        out_row.pack(fill=tk.X, padx=3, pady=1)
        ttk.Label(out_row, text="Output:").pack(side=tk.LEFT)
        self.output_dir_var = tk.StringVar(value=os.path.expanduser("~/mating_experiments"))
        ttk.Entry(out_row, textvariable=self.output_dir_var, width=18).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(out_row, text="...", command=self._browse_output_dir, width=2).pack(side=tk.LEFT)
        
        # Session status row
        status_row = ttk.Frame(exp_frame)
        status_row.pack(fill=tk.X, padx=3, pady=2)
        self.session_time_label = ttk.Label(status_row, text="--:-- / --:--")
        self.session_time_label.pack(side=tk.LEFT)
        self.punishment_status_label = ttk.Label(status_row, text="")
        self.punishment_status_label.pack(side=tk.RIGHT)
        
        # Compact live status. The full decision trail still goes to the session log.
        status_frame = ttk.LabelFrame(right_frame, text="Live Status")
        status_frame.pack(fill=tk.X, pady=2)
        
        # State row
        state_row = ttk.Frame(status_frame)
        state_row.pack(fill=tk.X, padx=5, pady=3)
        ttk.Label(state_row, text="Detector:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT)
        self.live_state_label = ttk.Label(state_row, text="--", font=('Arial', 10))
        self.live_state_label.pack(side=tk.LEFT, padx=5)
        
        # Countdown row
        countdown_row = ttk.Frame(status_frame)
        countdown_row.pack(fill=tk.X, padx=5, pady=3)
        ttk.Label(countdown_row, text="Pair check:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT)
        self.live_countdown_label = ttk.Label(countdown_row, text="--", font=('Arial', 12, 'bold'), foreground='blue')
        self.live_countdown_label.pack(side=tk.LEFT, padx=5)
        
        # Detection row
        det_row = ttk.Frame(status_frame)
        det_row.pack(fill=tk.X, padx=5, pady=3)
        detection_source = "Pair model:" if config.PAIR_ONLY else "Fly model:"
        detection_state = "Box:" if config.PAIR_ONLY else "Mating:"
        ttk.Label(det_row, text=detection_source, font=('Arial', 9)).pack(side=tk.LEFT)
        self.live_fly_count_label = ttk.Label(det_row, text="--", font=('Arial', 9))
        self.live_fly_count_label.pack(side=tk.LEFT, padx=3)
        ttk.Label(det_row, text=f"| {detection_state}", font=('Arial', 9)).pack(side=tk.LEFT)
        self.live_mating_label = ttk.Label(det_row, text="--", font=('Arial', 9))
        self.live_mating_label.pack(side=tk.LEFT, padx=3)
        
        # Mating info row
        mating_row = ttk.Frame(status_frame)
        mating_row.pack(fill=tk.X, padx=5, pady=3)
        ttk.Label(mating_row, text="Valid matings:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
        self.live_mating_count_label = ttk.Label(
            mating_row,
            text="0 ended",
            font=('Arial', 9),
        )
        self.live_mating_count_label.pack(side=tk.LEFT, padx=3)
        ttk.Label(mating_row, text="| Stop target:", font=('Arial', 9)).pack(side=tk.LEFT)
        self.live_target_progress_label = ttk.Label(mating_row, text="off", font=('Arial', 9))
        self.live_target_progress_label.pack(side=tk.LEFT, padx=3)
        ttk.Label(mating_row, text="| Active:", font=('Arial', 9)).pack(side=tk.LEFT)
        self.live_mating_duration_label = ttk.Label(mating_row, text="--", font=('Arial', 9))
        self.live_mating_duration_label.pack(side=tk.LEFT, padx=3)

        timeline_frame = ttk.LabelFrame(right_frame, text="Mating Timeline (session time)")
        timeline_frame.pack(fill=tk.BOTH, expand=True, pady=2)
        ttk.Label(
            timeline_frame,
            text=(
                "Valid count is shown above. Event IDs below are diagnostics and "
                "may skip numbers."
            ),
            foreground="gray",
            wraplength=270,
        ).pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(0, 3))
        timeline_table_frame = ttk.Frame(timeline_frame)
        timeline_table_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        timeline_columns = ("mating", "start", "end", "status")
        self.mating_timeline = ttk.Treeview(
            timeline_table_frame,
            columns=timeline_columns,
            show="headings",
            height=7,
        )
        for column, heading, width in (
            ("mating", "Event ID", 58),
            ("start", "Start", 62),
            ("end", "End", 62),
            ("status", "Status", 118),
        ):
            self.mating_timeline.heading(column, text=heading)
            self.mating_timeline.column(column, width=width, minwidth=width, stretch=column == "status")
        timeline_scrollbar = ttk.Scrollbar(
            timeline_table_frame,
            orient=tk.VERTICAL,
            command=self.mating_timeline.yview,
        )
        self.mating_timeline.configure(yscrollcommand=timeline_scrollbar.set)
        self.mating_timeline.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=4)
        timeline_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 4), pady=4)
        
        # Status bar at bottom
        self.status_bar = ttk.Label(self, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _clear_mating_timeline(self):
        """Clear only the on-screen timeline before a new session starts."""
        self._mating_timeline_signature = None
        if not hasattr(self, "mating_timeline"):
            return
        for item_id in self.mating_timeline.get_children():
            self.mating_timeline.delete(item_id)

    def _refresh_mating_timeline(self):
        """Reflect monitor events in the GUI without touching recorded video frames."""
        if not hasattr(self, "mating_timeline"):
            return
        rows = mating_timeline_rows(self.mating_monitor)
        signature = tuple(rows)
        if signature == self._mating_timeline_signature:
            return
        for item_id in self.mating_timeline.get_children():
            self.mating_timeline.delete(item_id)
        for row in rows:
            self.mating_timeline.insert("", tk.END, values=row)
        self._mating_timeline_signature = signature

    def _sync_stop_control_state(self, *_):
        """Show which automatic stop fields apply to the selected end mode."""
        manual = (
            self.run_until_stopped_var.get().strip().casefold() == "yes"
            if hasattr(self, "run_until_stopped_var") else False
        )
        try:
            target = int(self.stop_after_var.get().strip() or "0")
        except ValueError:
            target = 0
        self.stop_after_input.config(state=tk.DISABLED if manual else tk.NORMAL)
        self.stop_trailing_input.config(
            state=tk.NORMAL if not manual and target > 0 else tk.DISABLED
        )
        self.total_duration_entry.config(
            state=tk.NORMAL if not manual and target <= 0 else tk.DISABLED
        )

    def _sync_vibration_bout_controls(self, *_):
        """Enable the gap field when used and preview the complete relay bout."""
        running = bool(getattr(self, "is_live_mode", False))
        self.pulses_per_punishment_input.config(
            state=tk.DISABLED if running else tk.NORMAL
        )
        self.vibration_pulse_ms_input.config(
            state=tk.DISABLED if running else tk.NORMAL
        )
        self.vibration_pauses_input.config(
            state=tk.DISABLED if running else "readonly"
        )
        pauses_enabled = (
            self.vibration_pauses_var.get().strip().casefold() == "yes"
        )
        self.vibration_pause_ms_input.config(
            state=(
                tk.NORMAL
                if pauses_enabled and not running
                else tk.DISABLED
            )
        )

        try:
            settings = parse_vibration_bout_settings(
                self.pulses_per_punishment_var.get(),
                self.vibration_pulse_ms_var.get(),
                self.vibration_pauses_var.get(),
                self.vibration_pause_ms_var.get(),
            )
            preview = f"Bout total: {format_vibration_bout(settings)}"
        except ValueError:
            preview = "Bout total: check pulse and gap values"
        self.vibration_bout_preview_label.config(text=preview)

    def _browse_model(self):
        """Browse for a fly-model weight file."""
        if self.is_live_mode:
            messagebox.showwarning("Experiment running", "Stop the experiment before changing models.")
            return
        filepath = filedialog.askopenfilename(
            title="Select Fly Model",
            filetypes=MODEL_FILETYPES,
        )
        if filepath:
            self.model_path_var.set(filepath)
    
    def _browse_mating_model(self):
        """Browse for and immediately load any compatible mating-model weight file."""
        if self.is_live_mode:
            messagebox.showwarning("Experiment running", "Stop the experiment before changing models.")
            return
        filepath = filedialog.askopenfilename(
            title="Select Mating Model (.pt or .engine)",
            filetypes=MODEL_FILETYPES,
        )
        if filepath:
            self.mating_model_path_var.set(filepath)
            self._load_models()
    
    def _browse_output_dir(self):
        """Browse for output directory."""
        dirpath = filedialog.askdirectory(title="Select Output Directory")
        if dirpath:
            self.output_dir_var.set(dirpath)
    
    def _configure_optogenetic(self):
        """Open the minute-based optogenetic schedule editor."""
        popup = OptogeneticConfigPopup(self, self.optogenetic_blocks)
        self.wait_window(popup)
        
        if popup.result is not None:
            self.optogenetic_blocks = popup.result
            schedule = format_optogenetic_schedule(self.optogenetic_blocks)
            self.opto_status_label.config(
                text=f"({schedule})",
                foreground='green' if self.optogenetic_blocks else 'gray'
            )
            self._log(f"Optogenetic schedule configured: {schedule}")
    
    def _load_models(self):
        """Load the model or models required by the selected runtime mode."""
        if self.is_live_mode:
            messagebox.showwarning("Experiment running", "Stop the experiment before changing models.")
            return

        mating_model_path = self.mating_model_path_var.get().strip()
        loaded_models = []
        
        # Load fly model. In pair-only (single-model) mode it is NOT loaded at all -- that is the
        # Jetson memory/heat win. Otherwise it is required.
        if config.PAIR_ONLY:
            self.detector = None
            self._log("Pair-only mode: fly model not loaded (single-model)")
        else:
            fly_model_path = self.model_path_var.get().strip()
            previous_fly_detector = self.detector
            fly_detector, resolved_fly_path, fly_error = load_model_file(fly_model_path, kind="fly")
            if fly_error:
                self.detector = previous_fly_detector
                if previous_fly_detector is not None:
                    self.model_path_var.set(previous_fly_detector.model_path)
                self._log(f"Fly model load failed: {fly_error}")
                messagebox.showerror("Fly model load failed", fly_error)
                return
            self.detector = fly_detector
            self.model_path_var.set(resolved_fly_path)
            loaded_models.append("Fly")
            self._log(f"Fly model loaded: {resolved_fly_path}")
        
        # Pair-only sessions require this model; the legacy two-model path may omit it.
        previous_mating_detector = self.mating_detector
        mating_detector, resolved_mating_path, mating_error = load_model_file(
            mating_model_path, kind="mating-pair"
        )
        if mating_error:
            self.mating_detector = previous_mating_detector
            if previous_mating_detector is not None:
                self.mating_model_path_var.set(previous_mating_detector.model_path)
            self._log(f"Pair model load failed: {mating_error}")
            if config.PAIR_ONLY or previous_mating_detector is None:
                messagebox.showerror("Pair model load failed", mating_error)
                return
            self._log("Keeping the previously loaded pair model.")
        else:
            self.mating_detector = mating_detector
            self.mating_model_path_var.set(resolved_mating_path)
            loaded_models.append("Pair" if config.PAIR_ONLY else "Mating")
            self._log(f"Pair model loaded: {resolved_mating_path}")
        
        # Update status
        status_text = f"[{'+'.join(loaded_models)}]"
        if config.PAIR_ONLY:
            self.model_status_label.config(text=status_text, foreground="green")
            messagebox.showinfo(
                "Model loaded",
                "Pair-only mode: selected pair model loaded (single model).",
            )
            return
        self.model_status_label.config(text=status_text, foreground="green" if len(loaded_models) == 2 else "orange")
        
        if len(loaded_models) == 2:
            messagebox.showinfo("Success", "Both models loaded!\n\nFly model: detect individual flies\nMating model: track mating position")
        else:
            messagebox.showinfo("Partial", "Fly model loaded.\n\nMating model not found - position tracking will use fly model.")
    
    def _start_fly_calibration(self):
        """Open fly length calibration window."""
        if not self.is_streaming:
            messagebox.showwarning("Warning", "Start camera first")
            return
        
        if not self.camera:
            messagebox.showwarning("Warning", "Camera not available")
            return
        
        # Get current frame
        frame = self.camera.read_frame()
        if frame is None:
            messagebox.showwarning("Warning", "Could not get frame from camera")
            return
        
        # Get detections if model is loaded
        detections = []
        if self.detector:
            detections = self.detector.detect(frame)
        
        # Open calibration window
        FlyCalibrationFrame(self, frame, detections, self._on_fly_calibration_complete)
    
    def _on_fly_calibration_complete(self, fly_length: float):
        """Callback when fly calibration is complete."""
        self.fly_length_pixels = fly_length
        self.fly_length_label.config(text=f"{fly_length:.1f} px")
        self._log(f"Fly length: {fly_length:.1f} px")
        self.live_btn.config(state=tk.NORMAL)
    
    def _start_ruler_calibration(self):
        """Open ruler/scale calibration window."""
        if not self.is_streaming:
            messagebox.showwarning("Warning", "Start camera first")
            return
        
        if not self.camera:
            messagebox.showwarning("Warning", "Camera not available")
            return
        
        # Get ruler length
        try:
            ruler_length_mm = float(self.ruler_length_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid chamber diameter value")
            return
        
        # Get current frame
        frame = self.camera.read_frame()
        if frame is None:
            messagebox.showwarning("Warning", "Could not get frame from camera")
            return
        
        # Open calibration window
        RulerCalibrationFrame(self, frame, ruler_length_mm, self._on_ruler_calibration_complete)
    
    def _on_ruler_calibration_complete(self, pixels_per_mm: float):
        """Callback when ruler calibration is complete."""
        self.pixels_per_mm = pixels_per_mm
        self.pixels_per_mm_label.config(text=f"{pixels_per_mm:.2f} px/mm")
        self._log(f"Scale: {pixels_per_mm:.2f} px/mm")
    
    def _toggle_streaming(self):
        """Toggle camera streaming."""
        if not self.is_streaming:
            try:
                self.auto_fps_enabled, selected_fps = parse_fps_setting(
                    self.camera_fps_var.get()
                )
            except ValueError as exc:
                messagebox.showerror("Error", str(exc))
                return

            # Auto asks CameraHandler for the camera's maximum rate at this resolution. Opening at
            # a fixed 10 or 30 FPS would make the benchmark physically incapable of measuring more.
            self.camera_capture_fps = selected_fps
            self.camera_fps = selected_fps
            self.camera = CameraHandler(
                camera_index=config.DEFAULT_CAMERA_INDEX,
                fps=self.camera_capture_fps,
                auto_fps=self.auto_fps_enabled,
            )
            
            if self.camera.open():
                self.camera_capture_fps = self.camera.fps
                self.camera_driver_fps = getattr(self.camera, "driver_fps", None)
                self.is_streaming = True
                self.camera_fps_input.config(state=tk.DISABLED)
                self.stream_btn.config(text="Stop Stream")
                self.snapshot_btn.config(state=tk.NORMAL)  # Enable snapshot button
                mode = "Auto" if self.auto_fps_enabled else f"fixed {self.camera_fps} FPS"
                driver_rate = (
                    f", V4L2 reports {self.camera_driver_fps:.1f} FPS"
                    if self.camera_driver_fps is not None else ""
                )
                self._log(
                    f"Camera started: {self.camera.pipeline_type.value} "
                    f"({mode}, capture request {self.camera_capture_fps} FPS{driver_rate})"
                )
                self.fps_label.config(
                    text=(f"FPS: Auto (capture {self.camera_capture_fps})"
                          if self.auto_fps_enabled else f"FPS: {self.camera_fps} fixed")
                )
                self.status_bar.config(text="Camera streaming...")
            else:
                self.camera = None
                messagebox.showerror("Error", 
                    "Failed to start camera!\n\n"
                    "Check:\n"
                    "- Is the camera connected?\n"
                    "- Is another application using it?\n"
                    "- Do you have permission? (sudo usermod -a -G video $USER)")
        else:
            if self.is_live_mode:
                self._toggle_live_mode(stop_reason="stream_stopped")
            
            # Stop threaded processor if running
            if self.threaded_processor:
                self.threaded_processor.stop()
                self.threaded_processor = None
            
            self.camera.close()
            self.camera = None
            self.is_streaming = False
            self.current_raw_frame = None  # Clear raw frame
            self.camera_fps_input.config(state=tk.NORMAL)
            self.stream_btn.config(text="Start Stream")
            self.snapshot_btn.config(state=tk.DISABLED)  # Disable snapshot button
            self.video_label.configure(image=self.placeholder_photo)
            self.fps_label.config(text="FPS: --")
            self.status_bar.config(text="Camera stopped")
    
    def _toggle_live_mode(self, stop_reason: str = "operator"):
        """Toggle live experiment mode."""
        if not self.is_live_mode:
            if not self.fly_length_pixels:
                messagebox.showwarning("Warning", "Calibrate fly length first")
                return
            
            if config.PAIR_ONLY:
                if not self.mating_detector or not getattr(self.mating_detector, "model", None):
                    messagebox.showwarning("Warning", "Load the mating model first (pair-only)")
                    return
            elif not self.detector:
                messagebox.showwarning("Warning", "Load YOLO model first")
                return
            
            # Parse punishment timepoints
            try:
                times_str = self.punishment_times_var.get()
                punishment_times = [float(t.strip()) for t in times_str.split(',') if t.strip()]
                if any(not math.isfinite(value) or value < 0 for value in punishment_times):
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Error",
                    "During-mating timepoints must be non-negative minutes separated by commas",
                )
                return
            
            try:
                self.session_run_until_stopped = parse_run_until_stopped_setting(
                    self.run_until_stopped_var.get()
                )
            except ValueError as exc:
                messagebox.showerror("Error", str(exc))
                return

            # Manual mode deliberately ignores both automatic stop fields. Otherwise a
            # positive mating target owns stopping and disables the duration cutoff.
            if self.session_run_until_stopped:
                self.stop_after_matings = 0
                self.stop_trailing_sec = 0.0
            else:
                try:
                    self.stop_after_matings, self.stop_trailing_sec = (
                        parse_count_stop_settings(
                            self.stop_after_var.get(),
                            self.stop_trailing_var.get(),
                        )
                    )
                except ValueError as exc:
                    messagebox.showerror("Error", str(exc))
                    return
            self.target_stop_time = None

            if not self.session_run_until_stopped and self.stop_after_matings == 0:
                try:
                    duration_min = float(self.total_duration_var.get())
                    if not math.isfinite(duration_min) or duration_min <= 0:
                        raise ValueError
                    self.total_experiment_duration_sec = duration_min * 60
                except ValueError:
                    messagebox.showerror("Error", "Duration must be a positive number of minutes")
                    return

            # One fixed pulse/gap pattern applies to every scheduled relay bout
            # in this session, including after-mating bouts.
            try:
                self.session_vibration_bout_settings = (
                    parse_vibration_bout_settings(
                        self.pulses_per_punishment_var.get(),
                        self.vibration_pulse_ms_var.get(),
                        self.vibration_pauses_var.get(),
                        self.vibration_pause_ms_var.get(),
                    )
                )
            except ValueError as exc:
                messagebox.showerror("Invalid vibration bout", str(exc))
                return

            try:
                self.session_vibrations_enabled = parse_vibrations_setting(
                    self.vibrations_enabled_var.get()
                )
                self.session_vibration_mating_numbers = parse_vibration_mating_selection(
                    self.vibration_matings_var.get(),
                    field_label="During pulse on valid mating(s)",
                )
                validate_vibration_mating_selection(
                    self.session_vibration_mating_numbers,
                    self.stop_after_matings,
                )
                self.session_post_mating_vibrations_enabled = parse_vibrations_setting(
                    self.post_mating_vibrations_var.get()
                )
                self.session_post_mating_delay_seconds = parse_post_mating_delay(
                    self.post_mating_delay_var.get()
                )
                self.session_post_mating_vibration_numbers = (
                    parse_vibration_mating_selection(
                        self.post_mating_vibrations_matings_var.get(),
                        field_label="After pulse on valid mating(s)",
                    )
                )
                validate_vibration_mating_selection(
                    self.session_post_mating_vibration_numbers,
                    self.stop_after_matings,
                )
                self.session_optogenetics_enabled = parse_optogenetics_setting(
                    self.optogenetics_enabled_var.get()
                )
                self.session_optogenetic_mating_numbers = (
                    parse_vibration_mating_selection(
                        self.optogenetic_matings_var.get(),
                        field_label="Optogenetics on valid mating(s)",
                    )
                )
                validate_vibration_mating_selection(
                    self.session_optogenetic_mating_numbers,
                    self.stop_after_matings,
                    selection_label="Valid optogenetic mating",
                )
                self.optogenetic_blocks = normalize_optogenetic_blocks(
                    self.optogenetic_blocks
                )
                if self.session_optogenetics_enabled and not self.optogenetic_blocks:
                    raise ValueError(
                        "Optogenetics is Yes, but its light schedule has no transitions"
                    )
                if (self.session_optogenetics_enabled
                        and not config.PUNISHMENT_OUTPUTS_ENABLED):
                    raise ValueError(
                        "Optogenetics is Yes, but hardware outputs are disabled by "
                        "the launch profile"
                    )
                serial_port = getattr(self.punishment, "serial_port", None)
                if (self.session_optogenetics_enabled
                        and (not getattr(self.punishment, "connected", False)
                             or serial_port is None
                             or not getattr(serial_port, "is_open", False))):
                    raise ValueError(
                        "Optogenetics is Yes, but the Arduino is not connected"
                    )
            except ValueError as exc:
                messagebox.showerror("Error", str(exc))
                return
            
            try:
                auto_requested, selected_fps = parse_fps_setting(self.camera_fps_var.get())
            except ValueError as exc:
                messagebox.showerror("Error", str(exc))
                return
            if auto_requested != self.auto_fps_enabled:
                messagebox.showerror("Error", "Stop and restart the camera after changing FPS mode")
                return
            self.camera_fps = selected_fps

            excel_dependency_error = ExcelDataLogger.dependency_error()
            if excel_dependency_error:
                self.logger.error("Experiment not started: %s", excel_dependency_error)
                messagebox.showerror(
                    "Excel export unavailable",
                    f"{excel_dependency_error}\n\n"
                    "Install it in the Python environment used to launch the program:\n"
                    "python3 -m pip install --user openpyxl",
                )
                return

            output_dir = self.output_dir_var.get()
            try:
                os.makedirs(output_dir, exist_ok=True)
            except OSError as exc:
                messagebox.showerror("Output folder error", str(exc))
                return

            exp_name = self.exp_name_var.get()
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.session_output_prefix = os.path.join(output_dir, f"{exp_name}_{timestamp}")
            self.session_video_segment_seconds = float(
                config.VIDEO_SEGMENT_SECONDS
            )
            if not self._start_session_log(self.session_output_prefix + ".log"):
                messagebox.showerror(
                    "Session log error",
                    "The reasoning log could not be created. The experiment was not started.",
                )
                return

            # Auto capture is opened at the camera's advertised maximum. Benchmark that complete
            # capture + inference feed immediately before the session, then pace processing at a
            # fixed rate 10 FPS below capacity whenever the camera can leave that much headroom.
            self.auto_fps_measured = None
            if self.auto_fps_enabled and self.camera is not None:
                self._log(f"Auto-FPS: benchmarking pipeline (~{AUTO_FPS_MEASURE_S:.0f}s, GUI pauses)...")
                try:
                    measured = benchmark_processing_fps(
                        self.camera, self.detector, self.mating_detector,
                        pair_every_n=MATING_PAIR_EVERY_N,
                        measure_seconds=AUTO_FPS_MEASURE_S,
                        logger=self.logger,
                    )
                except Exception as exc:
                    self.logger.exception("Auto-FPS benchmark failed")
                    self._log(f"ERROR: Auto-FPS benchmark failed; session not started: {exc}")
                    messagebox.showerror(
                        "Auto-FPS failed",
                        "The processing benchmark failed. Restart the camera or select a fixed FPS.",
                    )
                    self._stop_session_log()
                    return
                if measured > 0:
                    try:
                        tuned = select_auto_experiment_fps(measured)
                    except ValueError as exc:
                        self._log(f"ERROR: Auto-FPS benchmark was invalid; session not started: {exc}")
                        messagebox.showerror("Auto-FPS failed", str(exc))
                        self._stop_session_log()
                        return
                    self.auto_fps_measured = measured
                    if measured - tuned >= AUTO_FPS_HEADROOM:
                        self._log(
                            f"Auto-FPS: {measured:.1f} fps maximum capacity -> fixed {tuned} FPS "
                            f"({AUTO_FPS_HEADROOM:g} FPS below capacity)"
                        )
                    else:
                        self._log(
                            f"Auto-FPS: {measured:.1f} FPS capacity is too low to reserve "
                            f"{AUTO_FPS_HEADROOM:g} FPS; using fixed {tuned} FPS instead of 1 FPS"
                        )
                    self.camera_fps = tuned
                    self.fps_label.config(text=f"FPS: Auto -> {tuned}")
                else:
                    self._log("ERROR: Auto-FPS benchmark read no frames; session not started")
                    messagebox.showerror(
                        "Auto-FPS failed",
                        "No frames were measured. Restart the camera or select a fixed FPS.",
                    )
                    self._stop_session_log()
                    return

            serial_port = getattr(self.punishment, "serial_port", None)
            if self.optogenetic:
                self.optogenetic.set_serial_port(serial_port)
                if (serial_port is not None and getattr(serial_port, "is_open", False)
                        and not self.optogenetic.stop_light(force=True)):
                    self._log(
                        "ERROR: could not prove optogenetic light OFF; session not started"
                    )
                    messagebox.showerror(
                        "Optogenetic safety check failed",
                        "The Arduino did not accept the optogenetic OFF command. "
                        "Reconnect it before starting.",
                    )
                    self._stop_session_log()
                    return

            self.mating_monitor = V7MatingMonitor(
                fly_length_pixels=self.fly_length_pixels,
                pixels_per_mm=self.pixels_per_mm,
                punishment_timepoints_minutes=punishment_times,
                optogenetic_blocks=self.optogenetic_blocks,
                camera_fps=self.camera_fps,
                verify_enabled=verification_enabled_for_session(
                    config.VERIFY_ENABLED,
                    self.session_vibrations_enabled,
                ),
            )
            self.mating_monitor.reset()
            self._clear_mating_timeline()
            self._post_mating_processed_ids = set()
            self._post_mating_deferred_record_ids = set()
            self._post_mating_bout_active = False
            self._count_stop_post_hold_logged = False
            self.session_optogenetic_events = []
            self._optogenetic_transition_states = {}
            self._optogenetic_interrupted_mating_ids = set()
            self._optogenetic_active_mating_identity = None
            self._optogenetic_active_valid_number = None

            self.session_summary_path = self.session_output_prefix + "_summary.json"
            self.session_started_at_real = None
            self.session_start_time = None
            self.session_status = "starting"
            self.session_stop_reason = None
            self.session_video_ok = None
            self.session_excel_ok = None
            self.session_artifact_errors = []
            self.session_elapsed_at_stop = None
            self.last_processor_stats = {}
            self.video_recorder = None
            self.data_logger = None
            self._last_summary_write_monotonic = 0.0
            self._last_summary_signature = None
            try:
                # Create the JSON before hardware recording begins. Long runs therefore have an
                # artifact from the outset rather than only after an orderly GUI shutdown.
                self._write_session_summary(self.session_summary_path)
            except Exception as exc:
                self.logger.exception("Could not create session summary")
                self._log(f"ERROR: summary JSON could not be created; session not started: {exc}")
                messagebox.showerror(
                    "Summary file error",
                    "The JSON summary could not be created. The experiment was not started.",
                )
                self._stop_session_log()
                return

            self.data_logger = ExcelDataLogger(
                filepath=self.session_output_prefix + ".xlsx",
                experiment_name=exp_name,
                punishment_timepoints=[t * 60 for t in punishment_times]
            )
            
            self.video_recorder = VideoRecorder(
                filepath=self.session_output_prefix + ".mp4",
                fps=self.camera_fps,
                segment_seconds=self.session_video_segment_seconds,
                min_free_space_gb=config.VIDEO_MIN_FREE_SPACE_GB,
                disk_check_interval_seconds=(
                    config.VIDEO_DISK_CHECK_INTERVAL_SECONDS
                ),
            )
            try:
                self.video_recorder.start()
            except RecordingInitError as e:
                # The video writer did not open, so this session would record nothing.
                # Refuse to start and surface it on every channel. The operator is
                # present now to fix the codec; an unattended run with no footage is
                # exactly the failure we are preventing. VideoRecorder already logged
                # the details to the console.
                self.logger.error(f"Aborting session start: {e}")
                self._log(f"ERROR: video recording failed to start; session NOT started. {e}")
                messagebox.showerror(
                    "Recording failed to start",
                    "Video recording could not initialize, so the session was NOT "
                    "started.\n\n"
                    f"{e}\n\n"
                    "Fix the video codec/backend (or the output path), then start again."
                )
                self.video_recorder = None
                self.session_status = "aborted"
                self.session_stop_reason = "video_recording_failed"
                try:
                    self._write_session_summary(self.session_summary_path)
                except Exception:
                    self.logger.exception("Could not update aborted session summary")
                self._stop_session_log()
                return
            
            # One clock for the GUI, monitor, JSON, and video processing. Set it before the worker
            # can produce its first frame so a retroactive mating onset is on the same timeline as
            # the live session display and summary.
            self.session_start_time = time.time()
            self.session_started_at_real = datetime.now()
            self.mating_monitor.session_start_time = self.session_start_time

            # Capture and inference run off the Tk thread so the window stays responsive.
            self.threaded_processor = ThreadedFrameProcessor(
                self.camera, self.detector, self.mating_detector,
                camera_fps=self.camera_fps, fly_length_px=self.fly_length_pixels)
            self.threaded_processor.start()
            
            # Clear any prior bout state before applying this session's pulse pattern.
            if self.punishment:
                self.punishment.reset()
                self.punishment.set_max_pulses(
                    self.session_vibration_bout_settings.pulse_count
                )
                self.punishment.set_timing(
                    self.session_vibration_bout_settings.pulse_duration_ms,
                    self.session_vibration_bout_settings.pause_duration_ms,
                )
            
            self.target_stop_time = None  # re-arm the count-based auto-stop for this session
            self.session_status = "running"
            self.is_live_mode = True
            self._sync_vibration_bout_controls()
            self.live_btn.config(text="Stop Experiment")
            self.stop_save_btn.config(state=tk.NORMAL)  # Enable Stop & Save button
            self.run_until_stopped_input.config(state=tk.DISABLED)
            self.stop_after_input.config(state=tk.DISABLED)
            self.stop_trailing_input.config(state=tk.DISABLED)
            self.total_duration_entry.config(state=tk.DISABLED)
            self.vibrations_enabled_input.config(state=tk.DISABLED)
            self.vibration_matings_input.config(state=tk.DISABLED)
            self.post_mating_vibrations_input.config(state=tk.DISABLED)
            self.post_mating_delay_input.config(state=tk.DISABLED)
            self.post_mating_vibrations_matings_input.config(state=tk.DISABLED)
            self.optogenetics_enabled_input.config(state=tk.DISABLED)
            self.optogenetic_matings_input.config(state=tk.DISABLED)
            self.opto_config_button.config(state=tk.DISABLED)
            self.opto_status_label.config(
                text=(
                    "Light OFF | waiting for selected mating"
                    if self.session_optogenetics_enabled
                    else "Light OFF | disabled"
                ),
                foreground="gray",
            )
            self.status_bar.config(text="Experiment running...")
            self._log(f"Experiment started: {exp_name}")
            self._log(f"During-mating vibration timepoints: {punishment_times} min")
            self._log(
                "Vibration bout: "
                f"{format_vibration_bout(self.session_vibration_bout_settings)}"
            )
            if self.session_vibrations_enabled:
                self._log(
                    "During-mating vibrations: "
                    f"{format_mating_selection(self.session_vibration_mating_numbers)}"
                )
                if self.session_post_mating_vibrations_enabled:
                    self._log(
                        "After-mating vibrations: "
                        f"{self.session_post_mating_delay_seconds:g}s after the "
                        "finalized valid end for "
                        f"{format_mating_selection(self.session_post_mating_vibration_numbers)}"
                    )
                else:
                    self._log("After-mating vibrations: disabled")
            else:
                self._log(
                    "CONTROL TRIAL: vibrations disabled in GUI; no relay pulses will be sent"
                )
            if self.session_optogenetics_enabled:
                self._log(
                    "Optogenetics: enabled for "
                    f"{format_mating_selection(self.session_optogenetic_mating_numbers)}; "
                    f"schedule {format_optogenetic_schedule(self.optogenetic_blocks)}; "
                    "light will force OFF when the mating ends"
                )
            else:
                self._log("Optogenetics: disabled; light forced OFF")
            if self.session_run_until_stopped:
                self._log(
                    "Auto-stop disabled: this session continues until Stop & Save"
                )
            elif self.stop_after_matings > 0:
                self._log(
                    f"Auto-stop: after {self.stop_after_matings} valid mating ends "
                    f"+ {self.stop_trailing_sec:.0f}s (duration cutoff disabled; relay pulses do not count)"
                )
            else:
                self._log(f"Auto-stop: duration limit "
                          f"{self.total_experiment_duration_sec/60:.0f} min")
            if self.session_video_segment_seconds > 0:
                self._log(
                    "Video rotation: "
                    f"{self.session_video_segment_seconds / 3600:g}h segments "
                    "named _v1, _v2, ...; mating and stimulus state continue "
                    "across segment boundaries"
                )
                if config.VIDEO_MIN_FREE_SPACE_GB > 0:
                    self._log(
                        "Disk safety: stop and finalize recording below "
                        f"{config.VIDEO_MIN_FREE_SPACE_GB:g} GiB free"
                    )
            else:
                self._log("Video rotation: disabled (single MP4)")
            self._checkpoint_session_summary(force=True)
        
        else:
            # Stop experiment
            self.session_status = "stopping"
            self.session_stop_reason = stop_reason
            self.session_elapsed_at_stop = (
                max(0.0, time.time() - self.session_start_time)
                if self.session_start_time is not None else 0.0
            )
            artifact_error_messages = []
            if self.optogenetic:
                active_optogenetic_mating = self._resolve_illuminated_mating()
                self._force_optogenetic_off(
                    session_time=self.session_elapsed_at_stop,
                    reason=f"Session stopping ({stop_reason})",
                    mating=active_optogenetic_mating,
                    valid_mating_number=(
                        self._optogenetic_active_valid_number
                        if self._optogenetic_active_valid_number is not None
                        else (
                            current_valid_mating_number(
                                self.mating_monitor,
                                config.MIN_VALID_DURATION_SECONDS,
                            )
                            if active_optogenetic_mating is not None else None
                        )
                    ),
                    force=True,
                )

            # Stop capture and inference before closing recorders or hardware.
            if self.threaded_processor:
                processor = self.threaded_processor
                processor.stop()
                self.last_processor_stats = processor.get_stats()
                self.threaded_processor = None
            
            # A manual or automatic stop always terminates an active relay bout.
            if self.punishment:
                self.punishment.force_stop()
            self._post_mating_bout_active = False
            
            if self.video_recorder:
                self.session_video_ok = self.video_recorder.stop(
                    self.session_elapsed_at_stop
                )
                if not self.session_video_ok:
                    self.session_artifact_errors.append("video_recording_invalid")
                    # End-of-session integrity check failed: the .mp4 is missing or
                    # zero bytes, so this session's footage was not saved. Surface it
                    # loudly; VideoRecorder already logged the path to the console.
                    self.logger.error("Video recording invalid at session end (missing or zero bytes).")
                    self._log("ERROR: video recording invalid at session end; footage may be lost.")
                    artifact_error_messages.append(
                        "The session video file is missing or empty, so the footage may not have "
                        "been saved. Check the log for the file path."
                    )
            
            if self.mating_monitor:
                session_time = self.session_elapsed_at_stop
                # This is the monitor's authoritative export path: it finalizes every active and
                # pending event, coalesces duplicates, and applies the minimum-duration count filter.
                self.mating_monitor.finalize_all_active_matings(
                    session_time=session_time,
                    reason=f"session stopped ({stop_reason})",
                )
                self._refresh_mating_timeline()

            if self.data_logger and self.mating_monitor:
                self.session_excel_ok = self.data_logger.save(
                    self.mating_monitor.completed_matings,
                    self.pixels_per_mm
                )
                if self.session_excel_ok:
                    self._log(f"Data saved to {self.data_logger.filepath}")
                else:
                    self.session_artifact_errors.append("excel_save_failed")
                    self._log(f"ERROR: Excel data was not saved to {self.data_logger.filepath}")
                    artifact_error_messages.append(
                        "The session Excel file could not be saved. Check the log and output drive."
                    )

            self.is_live_mode = False
            self.session_status = (
                "completed_with_artifact_errors"
                if self.session_artifact_errors else "completed"
            )
            self.target_stop_time = None
            self._log(f"Experiment stopped ({stop_reason})")
            if self._checkpoint_session_summary(force=True):
                self._log(f"Summary saved to {self.session_summary_path}")
            self._stop_session_log()

            self.live_btn.config(text="Start Experiment")
            self.stop_save_btn.config(state=tk.DISABLED)  # Disable Stop & Save button
            self.run_until_stopped_input.config(state="readonly")
            self._sync_stop_control_state()
            self._sync_vibration_bout_controls()
            self.vibrations_enabled_input.config(state="readonly")
            self.vibration_matings_input.config(state=tk.NORMAL)
            self.post_mating_vibrations_input.config(state="readonly")
            self.post_mating_delay_input.config(state=tk.NORMAL)
            self.post_mating_vibrations_matings_input.config(state=tk.NORMAL)
            self.optogenetics_enabled_input.config(state="readonly")
            self.optogenetic_matings_input.config(state=tk.NORMAL)
            self.opto_config_button.config(state=tk.NORMAL)
            self.status_bar.config(
                text=("Experiment stopped - check output errors"
                      if self.session_artifact_errors else "Experiment stopped - Data saved")
            )
            self.session_time_label.config(text="Session: --:-- / --:--")
            self.punishment_status_label.config(text="Vibrations: choose Yes/No")
            self.live_target_progress_label.config(text="--")
            
            if self.optogenetic and self.optogenetic.is_active:
                self.opto_status_label.config(
                    text="LIGHT OFF FAILED - disconnect hardware",
                    foreground="red",
                )
            else:
                self.opto_status_label.config(
                    text=f"({format_optogenetic_schedule(self.optogenetic_blocks)})",
                    foreground='gray',
                )

            if artifact_error_messages:
                messagebox.showerror(
                    "Session artifact error",
                    "\n\n".join(artifact_error_messages),
                )
    
    def _stop_and_save(self):
        """Stop the experiment and finalize every session artifact."""
        if self.is_live_mode:
            if messagebox.askyesno("Stop & Save",
                                   "Stop the experiment and save all data?\n\n"
                                   "• Video will be saved\n"
                                   "• Excel data + summary JSON will be saved\n"
                                   "• Reasoning log will be saved\n"
                                   "• Current mating (if any) will be recorded"):
                self._toggle_live_mode(stop_reason="operator_stop_save")

    # ------------------------------------------------------------------ session output
    def _start_session_log(self, path: str) -> bool:
        """Attach a file handler to the root logger so this session's reasoning -- the monitor's
        confirm/end/rejoin/punishment lines and the GUI's own _log() -- lands in a readable .log."""
        handler = None
        try:
            self._stop_session_log()
            handler = logging.FileHandler(path, mode="w", encoding="utf-8")
            handler.setLevel(logging.INFO)
            handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
            root = logging.getLogger()
            self.session_log_previous_root_level = None
            if root.getEffectiveLevel() > logging.INFO:
                self.session_log_previous_root_level = root.level
                root.setLevel(logging.INFO)
            root.addHandler(handler)
            self.session_log_handler = handler
            self._log(f"Session log -> {path}")
            return True
        except Exception as exc:
            if handler is not None:
                try:
                    logging.getLogger().removeHandler(handler)
                except ValueError:
                    pass
                handler.close()
            if self.session_log_previous_root_level is not None:
                logging.getLogger().setLevel(self.session_log_previous_root_level)
                self.session_log_previous_root_level = None
            self.logger.error("Could not open session log %s: %s", path, exc)
            self.session_log_handler = None
            return False

    def _stop_session_log(self):
        """Detach and close the session's log handler (safe to call if none is open)."""
        if self.session_log_handler is not None:
            try:
                root = logging.getLogger()
                root.removeHandler(self.session_log_handler)
                self.session_log_handler.close()
                if self.session_log_previous_root_level is not None:
                    root.setLevel(self.session_log_previous_root_level)
            except Exception as exc:
                self.logger.error("Could not close session log: %s", exc)
            finally:
                self.session_log_handler = None
                self.session_log_previous_root_level = None

    def _write_session_summary(self, path: str):
        """Atomically write live decisions in an offline-summary-compatible JSON shape."""
        mon = self.mating_monitor
        fps = float(getattr(self, "camera_fps", 0) or 0)

        def _iso(dt):
            """Convert stored datetimes to JSON text and leave missing values null."""
            return dt.isoformat() if isinstance(dt, datetime) else None

        def _var_value(name):
            """Read a Tk variable by attribute name without assuming it exists."""
            var = self.__dict__.get(name)
            return var.get() if var is not None else None

        def _mating_row(m, status):
            """Convert one live, pending, discarded, or completed mating to JSON."""
            start_s = getattr(m, "start_time_session", None)
            end_s = getattr(m, "end_time_session", None)
            event_summary = getattr(m, "v_summary", {}) or {}
            start_frame = event_summary.get("mating_start_frame")
            if start_frame is None and start_s is not None and fps:
                start_frame = int(round(start_s * fps))
            confirm_frame = event_summary.get("confirm_frame")
            confirm_time_s = event_summary.get("confirm_time_s")
            if confirm_time_s is None and confirm_frame is not None and fps:
                confirm_time_s = float(confirm_frame) / fps
            punishments = [{
                "time_into_mating_s": getattr(sp, "time_into_mating_seconds", None),
                "valid_mating_number": getattr(sp, "valid_mating_number", None),
                "delivered": getattr(sp, "delivered", False),
                "delivery_session_time_s": getattr(sp, "delivery_session_time", None),
                "stimulus_duration_s": getattr(sp, "stimulus_duration_seconds", None),
                "hard_lock_until_session_time_s": getattr(
                    sp, "hard_lock_until_session_time", None
                ),
                "schedule_basis": getattr(sp, "schedule_basis", "mating_start"),
                "delay_after_end_s": getattr(sp, "delay_after_end_seconds", None),
                "due_session_time_s": getattr(sp, "due_session_time", None),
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
            } for sp in getattr(m, "scheduled_punishments", [])]
            return {
                "event_id": getattr(m, "event_id", None),
                "tracker_event_id": getattr(m, "v_event_id", None),
                "lineage_id": getattr(m, "lineage_id", None),
                "tracker_event_history": list(getattr(m, "tracker_event_history", []) or []),
                "status": status,
                "members": [event_summary.get("fly_a_id"), event_summary.get("fly_b_id")],
                "start_time_s": start_s,
                "end_time_s": end_s,
                "duration_s": getattr(m, "duration_seconds", None),
                "effective_min_valid_duration_s": (
                    effective_min_valid_duration_seconds(
                        m,
                        config.MIN_VALID_DURATION_SECONDS,
                    )
                ),
                "start_frame": start_frame,
                "onset_source": event_summary.get("onset_source"),
                "confirm_frame": confirm_frame,
                "confirm_time_s": confirm_time_s,
                "end_frame": None if (end_s is None or not fps) else int(round(end_s * fps)),
                "onset_at_real": _iso(getattr(m, "start_time_real", None)),
                "confirmed_at_real": _iso(
                    getattr(m, "confirmation_time_real", None)
                    or getattr(m, "start_time_real", None)
                ),
                "end_time_real": _iso(getattr(m, "end_time_real", None)),
                "end_method": getattr(m, "end_method", ""),
                "transition_from_app_id": getattr(m, "transition_from_app_id", None),
                "transition_successor_app_id": getattr(
                    m, "transition_successor_app_id", None
                ),
                "low_confidence_end": getattr(m, "low_confidence_end", False),
                "below_min_duration": getattr(m, "below_min_duration", False),
                "below_min_pair_evidence": getattr(m, "below_min_pair_evidence", False),
                "pair_evidence_frames": getattr(m, "pair_evidence_frames", 0),
                "pair_evidence_present_frames": getattr(m, "pair_evidence_present_frames", 0),
                "pair_evidence_fraction": pair_evidence_fraction(m),
                "stimulus_hard_lock_until_s": getattr(
                    mon, "_stimulus_hard_lock_until", {}
                ).get(getattr(m, "event_id", None)),
                "total_movement_mm": getattr(m, "total_movement_mm", None),
                "punishments": punishments,
            }

        completed_objects = list(getattr(mon, "completed_matings", []))
        discarded_objects = list(getattr(mon, "discarded_short_matings", []))
        pending_objects = [
            rec["mating"] for rec in getattr(mon, "_pending_end", {}).values()
            if rec.get("mating") is not None
        ]
        classified = {id(m) for m in completed_objects + discarded_objects + pending_objects}
        tracker = getattr(mon, "tracker", None)
        active_event_ids = (
            set(getattr(tracker, "active_events", {}))
            if tracker is not None else set(getattr(mon, "_event_map", {}))
        )
        active_objects = []
        for event_id, mating in getattr(mon, "_event_map", {}).items():
            if (event_id in active_event_ids and id(mating) not in classified
                    and all(id(mating) != id(x) for x in active_objects)):
                active_objects.append(mating)

        matings = [_mating_row(m, "completed") for m in completed_objects]
        active_matings = [_mating_row(m, "active") for m in active_objects]
        pending_matings = [_mating_row(m, "pending_rejoin") for m in pending_objects]
        discarded_matings = [_mating_row(m, "discarded_invalid") for m in discarded_objects]

        processor_stats = (
            self.threaded_processor.get_stats()
            if self.__dict__.get("threaded_processor") is not None
            else getattr(self, "last_processor_stats", {})
        )
        recorder = self.__dict__.get("video_recorder")
        video_segments = (
            recorder.segment_manifest()
            if recorder is not None else []
        )
        base_video_path = (
            self.session_output_prefix + ".mp4"
            if getattr(self, "session_output_prefix", None) else None
        )
        if recorder is not None:
            primary_video_path = recorder.first_output_filepath()
        elif base_video_path and getattr(
            self,
            "session_video_segment_seconds",
            0.0,
        ) > 0:
            primary_video_path = VideoRecorder.numbered_filepath(
                base_video_path,
                1,
            )
        else:
            primary_video_path = base_video_path
        valid_completed = completed_mating_count(mon, config.MIN_VALID_DURATION_SECONDS)
        confirmed_count, valid_ended = mating_count_progress(
            mon, config.MIN_VALID_DURATION_SECONDS
        )
        elapsed_s = getattr(self, "session_elapsed_at_stop", None)
        if elapsed_s is None:
            elapsed_s = (
                max(0.0, time.time() - self.session_start_time)
                if getattr(self, "session_start_time", None) is not None else 0.0
            )

        summary = {
            "summary_version": 2,
            "experiment_name": self.exp_name_var.get(),
            "written_at": datetime.now().isoformat(),
            "session_started_at": _iso(getattr(self, "session_started_at_real", None)),
            "session_status": getattr(self, "session_status", "unknown"),
            "stop_reason": getattr(self, "session_stop_reason", None),
            "session_elapsed_s": elapsed_s,
            "fps": fps,
            "fps_mode": "auto" if getattr(self, "auto_fps_enabled", False) else "fixed",
            "auto_fps_benchmark": getattr(self, "auto_fps_measured", None),
            "capture_fps_requested": getattr(self, "camera_capture_fps", None),
            "capture_fps_driver_reported": self.__dict__.get("camera_driver_fps"),
            "processor_stats": processor_stats,
            "video_frames_written": getattr(recorder, "frame_count", None),
            "video_segment_seconds": getattr(
                self,
                "session_video_segment_seconds",
                0.0,
            ),
            "video_segments": video_segments,
            "fly_length_px": getattr(self, "fly_length_pixels", None),
            "pixels_per_mm": getattr(self, "pixels_per_mm", None),
            "n_confirmed_matings": len(matings),
            "n_created_matings": confirmed_count,
            "n_valid_completed_matings": valid_completed,
            "n_valid_ended_matings": valid_ended,
            "n_active_matings": len(active_matings),
            "n_pending_rejoin": len(pending_matings),
            "n_discarded_short_matings": len(discarded_matings),
            "n_discarded_invalid_matings": len(discarded_matings),
            "n_discarded_low_pair_evidence_matings": sum(
                bool(getattr(mating, "below_min_pair_evidence", False))
                for mating in discarded_objects
            ),
            "stop_after_matings": self.stop_after_matings,
            "stop_trailing_s": self.stop_trailing_sec,
            "stop_mode": (
                "manual"
                if getattr(self, "session_run_until_stopped", False)
                else (
                    "mating_count"
                    if self.stop_after_matings > 0 else "duration"
                )
            ),
            "run_until_stopped": bool(
                getattr(self, "session_run_until_stopped", False)
            ),
            "mating_target_progress": valid_ended,
            "mating_counts": {
                "confirmed_live": confirmed_count,
                "completed_exported": len(matings),
                "valid_completed": valid_completed,
                "valid_ended_toward_target": valid_ended,
                "target": self.stop_after_matings,
            },
            "duration_limit_min": (
                None
                if (
                    getattr(self, "session_run_until_stopped", False)
                    or self.stop_after_matings > 0
                )
                else self.total_experiment_duration_sec / 60.0
            ),
            "pair_only": bool(getattr(config, "PAIR_ONLY", False)),
            "vibrations": vibration_session_metadata(
                getattr(self, "session_vibrations_enabled", True),
                getattr(self, "session_vibration_mating_numbers", None),
                getattr(self, "session_post_mating_vibrations_enabled", False),
                getattr(self, "session_post_mating_delay_seconds", 0.0),
                getattr(self, "session_post_mating_vibration_numbers", None),
                getattr(self, "session_vibration_bout_settings", None),
            ),
            "optogenetics": optogenetic_session_metadata(
                getattr(self, "session_optogenetics_enabled", False),
                getattr(self, "session_optogenetic_mating_numbers", None),
                getattr(self, "optogenetic_blocks", []),
                getattr(self, "session_optogenetic_events", []),
                getattr(self.__dict__.get("optogenetic"), "is_active", False),
            ),
            "models": {
                "fly": (None if config.PAIR_ONLY else _var_value("model_path_var")),
                "mating_pair": _var_value("mating_model_path_var"),
            },
            "artifacts": {
                "video": primary_video_path,
                "videos": video_segments,
                "excel": (self.session_output_prefix + ".xlsx"
                          if getattr(self, "session_output_prefix", None) else None),
                "log": (self.session_output_prefix + ".log"
                        if getattr(self, "session_output_prefix", None) else None),
                "summary": path,
                "integrity": {
                    "video_ok": getattr(self, "session_video_ok", None),
                    "excel_ok": getattr(self, "session_excel_ok", None),
                    "errors": list(getattr(self, "session_artifact_errors", [])),
                },
            },
            "config": {
                "pair_conf": getattr(config, "MATING_PAIR_CONF", None),
                "pair_sustain_conf": getattr(config, "MATING_PAIR_SUSTAIN_CONF", None),
                "rejoin_s": getattr(config, "REJOIN_SECONDS", None),
                "end_grace_s": getattr(config, "END_GRACE_SECONDS", None),
                "post_stimulus_continuity_s": getattr(
                    config, "POST_STIMULUS_CONTINUITY_SECONDS", None
                ),
                "post_stimulus_hard_lock_padding_s": getattr(
                    config, "POST_STIMULUS_HARD_LOCK_PADDING_SECONDS", None
                ),
                "post_stimulus_reacquire_fl": getattr(
                    config, "POST_STIMULUS_REACQUIRE_FL", None
                ),
                "min_valid_duration_s": getattr(config, "MIN_VALID_DURATION_SECONDS", None),
                "stimulated_min_valid_duration_s": getattr(
                    config, "STIMULATED_MIN_VALID_DURATION_SECONDS", None
                ),
                "min_valid_pair_evidence_fraction": getattr(
                    config, "MIN_VALID_PAIR_EVIDENCE_FRACTION", None
                ),
                "persist_fraction": getattr(config, "PERSIST_FRACTION", None),
                "persist_window_s": getattr(config, "PERSIST_WINDOW_SECONDS", None),
                "persist_min_s": getattr(config, "PERSIST_MIN_SECONDS", None),
                "persist_gap_s": getattr(config, "PERSIST_GAP_SECONDS", None),
                "reacquire_fl": getattr(config, "SAME_MATING_REACQUIRE_FL", None),
                "verify_enabled": getattr(mon, "verify_enabled", config.VERIFY_ENABLED),
                "punishment_outputs_enabled": getattr(config, "PUNISHMENT_OUTPUTS_ENABLED", None),
                "require_live_pair_evidence_for_stimulus": getattr(
                    config, "REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS", None
                ),
                "stimulus_evidence_window_s": getattr(
                    config, "STIMULUS_EVIDENCE_WINDOW_SECONDS", None
                ),
                "stimulus_evidence_min_fraction": getattr(
                    config, "STIMULUS_EVIDENCE_MIN_FRACTION", None
                ),
                "pair_coverage_end": getattr(config, "PAIR_COVERAGE_END", None),
                "pair_end_window_s": getattr(config, "PAIR_END_WINDOW_SECONDS", None),
                "pair_end_fraction": getattr(config, "PAIR_END_FRACTION", None),
                "pair_only_active_reacquire_fl": getattr(
                    config, "PAIR_ONLY_ACTIVE_REACQUIRE_FL", None
                ),
                "pair_only_exclusive_confirmation": getattr(
                    config, "PAIR_ONLY_EXCLUSIVE_CONFIRMATION", None
                ),
                "pair_only_transition_handoff": getattr(
                    config, "PAIR_ONLY_TRANSITION_HANDOFF", None
                ),
                "pair_only_transition_min_host_s": getattr(
                    config, "PAIR_ONLY_TRANSITION_MIN_HOST_SECONDS", None
                ),
                "pair_only_transition_host_absence_s": getattr(
                    config, "PAIR_ONLY_TRANSITION_HOST_ABSENCE_SECONDS", None
                ),
                "pair_only_transition_min_distance_fl": getattr(
                    config, "PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL", None
                ),
                "video_segment_s": getattr(
                    self,
                    "session_video_segment_seconds",
                    0.0,
                ),
                "video_min_free_space_gb": getattr(
                    config,
                    "VIDEO_MIN_FREE_SPACE_GB",
                    0.0,
                ),
            },
            "matings": matings,
            "active_matings": active_matings,
            "pending_matings": pending_matings,
            "discarded_matings": discarded_matings,
        }

        temp_path = f"{path}.tmp-{os.getpid()}"
        try:
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _checkpoint_session_summary(self, force: bool = False) -> bool:
        """Refresh the JSON after decisions change and periodically during quiet stretches."""
        if not getattr(self, "session_summary_path", None) or self.mating_monitor is None:
            return False

        mon = self.mating_monitor
        punishment_state = []
        punishment_matings = list(getattr(mon, "_event_map", {}).values())
        punishment_matings.extend(getattr(mon, "completed_matings", []))
        punishment_matings.extend(
            rec.get("mating") for rec in getattr(mon, "_pending_end", {}).values()
        )
        seen_matings = set()
        for mating in punishment_matings:
            if mating is None or id(mating) in seen_matings:
                continue
            seen_matings.add(id(mating))
            punishment_state.append((
                getattr(mating, "event_id", None),
                tuple((
                    getattr(sp, "schedule_basis", "mating_start"),
                    getattr(sp, "delivered", False),
                    getattr(sp, "delivery_session_time", None),
                    getattr(sp, "skipped_reason", None),
                ) for sp in getattr(mating, "scheduled_punishments", [])),
            ))
        signature = (
            getattr(mon, "mating_counter", 0),
            len(getattr(mon, "completed_matings", [])),
            len(getattr(mon, "_pending_end", {})),
            len(getattr(mon, "discarded_short_matings", [])),
            tuple(punishment_state),
            tuple(
                (
                    event.get("event_id"),
                    event.get("transition_index"),
                    event.get("requested_light_on"),
                    event.get("result"),
                    event.get("reason"),
                )
                for event in getattr(self, "session_optogenetic_events", [])
            ),
            bool(getattr(self.__dict__.get("optogenetic"), "is_active", False)),
            tuple(
                (
                    segment.get("segment"),
                    segment.get("path"),
                    segment.get("status"),
                    segment.get("ok"),
                )
                for segment in (
                    self.video_recorder.segment_manifest()
                    if self.__dict__.get("video_recorder") is not None else []
                )
            ),
            getattr(self, "session_status", None),
            getattr(self, "session_stop_reason", None),
        )
        now = time.monotonic()
        due = (
            force
            or signature != self._last_summary_signature
            or now - self._last_summary_write_monotonic >= config.SESSION_SUMMARY_INTERVAL_SECONDS
        )
        if not due:
            return True

        self._last_summary_write_monotonic = now
        try:
            self._write_session_summary(self.session_summary_path)
            self._last_summary_signature = signature
            return True
        except Exception as exc:
            self.logger.exception("Failed to checkpoint session summary")
            self._log(f"WARNING: could not update summary JSON - {exc}")
            return False


    def _take_snapshot(self):
        """Save the current raw frame for later model review or retraining."""
        if self.current_raw_frame is None:
            return
        
        # Create snapshot folder if it doesn't exist
        os.makedirs(self.snapshot_folder, exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]  # Include milliseconds
        self.snapshot_counter += 1
        filename = f"snapshot_{timestamp}_{self.snapshot_counter:04d}.jpg"
        filepath = os.path.join(self.snapshot_folder, filename)
        
        # Save raw frame (no detection rectangles)
        cv2.imwrite(filepath, self.current_raw_frame)
        
        # Visual feedback - briefly flash the status bar
        self._log(f"Snapshot saved: {filename}")
        self.status_bar.config(text=f"Snapshot saved! ({self.snapshot_counter} total)")
        
        # Reset status bar after 1 second
        self.after(1000, lambda: self.status_bar.config(
            text="Experiment running..." if self.is_live_mode else "Camera streaming..."))
    
    def _log(self, message: str):
        """Write an operator message to the console and active session log."""
        timestamp = datetime.now().strftime('%H:%M:%S')
        logger.info(f"[{timestamp}] {message}")

    def _handle_test_vibration(self):
        """Dispatch a verification vibration only when this session allows relay output."""
        if (self.mating_monitor is None
                or not self.mating_monitor.should_trigger_test_punishment()):
            return
        if not self.session_vibrations_enabled:
            self._log("TEST vibration suppressed: control trial")
            return
        if self.punishment and self.punishment.connected:
            if self.punishment.trigger_punishment(
                    override_max_pulses=TEST_PUNISHMENT_PULSES,
                    fixed_pulse_ms=TEST_PUNISHMENT_PULSE_MS,
                    fixed_pause_ms=TEST_PUNISHMENT_GAP_MS):
                self._log(
                    f"TEST punishment triggered ({TEST_PUNISHMENT_PULSES} x "
                    f"{TEST_PUNISHMENT_PULSE_MS}ms, {TEST_PUNISHMENT_GAP_MS}ms gap) "
                    "- verifying mating"
                )
            else:
                self._log("TEST punishment skipped (cooldown)")
            return
        self._log("TEST punishment due (Arduino not connected)")

    def _record_optogenetic_event(
        self,
        *,
        session_time: float,
        mating,
        valid_mating_number: Optional[int],
        transition_index: Optional[int],
        requested_light_on: bool,
        result: str,
        reason: str,
        time_into_mating_s: Optional[float] = None,
    ) -> None:
        """Append one JSON-safe light decision and mirror it to the session log.

        Consecutive copies of the same failed command are one continuing hardware
        incident, not new biological events. Coalescing them keeps the live summary
        bounded while retaining the first attempt, latest attempt, and retry count.
        """
        event = {
            "session_time_s": float(session_time),
            "event_id": getattr(mating, "event_id", None),
            "lineage_id": getattr(mating, "lineage_id", None),
            "valid_mating_number": valid_mating_number,
            "transition_index": transition_index,
            "time_into_mating_s": time_into_mating_s,
            "requested_light_on": bool(requested_light_on),
            "result": result,
            "reason": reason,
        }
        events = self.session_optogenetic_events
        if result == "failed" and events:
            previous = events[-1]
            identity_fields = (
                "event_id",
                "lineage_id",
                "valid_mating_number",
                "transition_index",
                "time_into_mating_s",
                "requested_light_on",
                "result",
                "reason",
            )
            if all(previous.get(field) == event.get(field) for field in identity_fields):
                previous.setdefault(
                    "first_session_time_s",
                    previous.get("session_time_s"),
                )
                previous["latest_session_time_s"] = float(session_time)
                previous["repeat_count"] = int(previous.get("repeat_count", 1)) + 1
                return
        if result == "failed":
            event["first_session_time_s"] = float(session_time)
            event["latest_session_time_s"] = float(session_time)
            event["repeat_count"] = 1
        events.append(event)
        identity = (
            f"valid mating #{valid_mating_number} "
            f"(internal event #{event['event_id']})"
            if valid_mating_number is not None
            else f"internal event #{event['event_id']}"
        )
        state = "ON" if requested_light_on else "OFF"
        self._log(f"Optogenetic {state} {result} for {identity}: {reason}")

    def _resolve_illuminated_mating(self):
        """Find the application mating whose identity was stored when light turned on."""
        identity = getattr(self, "_optogenetic_active_mating_identity", None)
        monitor = getattr(self, "mating_monitor", None)
        if identity is None or monitor is None:
            return None

        candidates = [getattr(monitor, "current_mating", None)]
        candidates.extend(getattr(monitor, "_event_map", {}).values())
        candidates.extend(
            record.get("mating")
            for record in getattr(monitor, "_pending_end", {}).values()
        )
        candidates.extend(getattr(monitor, "completed_matings", []))
        candidates.extend(getattr(monitor, "discarded_short_matings", []))
        for mating in candidates:
            if mating is not None and id(mating) == identity:
                return mating
        return None

    def _force_optogenetic_off(
        self,
        *,
        session_time: float,
        reason: str,
        mating=None,
        valid_mating_number: Optional[int] = None,
        mark_interrupted: bool = False,
        force: bool = False,
        record_event: bool = True,
        transition_index: Optional[int] = None,
        time_into_mating_s: Optional[float] = None,
    ) -> bool:
        """Send OFF before clearing local identity, optionally marking a resumable rejoin."""
        controller = getattr(self, "optogenetic", None)
        if controller is None:
            return False
        if mating is None:
            mating = self._resolve_illuminated_mating()
        was_active = bool(controller.is_active)
        mating_identity = (
            id(mating)
            if mating is not None
            else getattr(self, "_optogenetic_active_mating_identity", None)
        )
        if not was_active and not force:
            return True
        stopped = controller.stop_light(force=force)
        if record_event and (was_active or transition_index is not None):
            self._record_optogenetic_event(
                session_time=session_time,
                mating=mating,
                valid_mating_number=(
                    valid_mating_number
                    if valid_mating_number is not None
                    else getattr(self, "_optogenetic_active_valid_number", None)
                ),
                transition_index=transition_index,
                requested_light_on=False,
                result="applied" if stopped else "failed",
                reason=reason,
                time_into_mating_s=time_into_mating_s,
            )
        if stopped:
            if mark_interrupted and mating_identity is not None:
                self._optogenetic_interrupted_mating_ids.add(mating_identity)
            self._optogenetic_active_mating_identity = None
            self._optogenetic_active_valid_number = None
        self.opto_status_label.config(
            text=("Light OFF" if stopped else "LIGHT OFF FAILED"),
            foreground=("gray" if stopped else "red"),
        )
        return stopped

    def _optogenetic_evidence_failure(self) -> Optional[str]:
        """Return why light-on is unsafe now, or ``None`` when evidence passes."""
        monitor = getattr(self, "mating_monitor", None)
        if not config.REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS:
            return None
        evidence_check = getattr(
            monitor,
            "_current_mating_stimulus_evidence_failure",
            None,
        )
        if evidence_check is None:
            return None
        return evidence_check()

    def _apply_optogenetic_on(
        self,
        *,
        block: OptogeneticBlock,
        mating,
        valid_mating_number: int,
        session_time: float,
        transition_index: Optional[int],
        reason: str,
    ) -> str:
        """Apply one ON decision and return ``applied``, ``skipped``, or ``failed``."""
        evidence_failure = self._optogenetic_evidence_failure()
        if evidence_failure is not None:
            if transition_index is not None:
                self._record_optogenetic_event(
                    session_time=session_time,
                    mating=mating,
                    valid_mating_number=valid_mating_number,
                    transition_index=transition_index,
                    requested_light_on=True,
                    result="skipped",
                    reason=evidence_failure,
                    time_into_mating_s=block.time_seconds,
                )
            return "skipped"
        controller = getattr(self, "optogenetic", None)
        applied = bool(controller and controller.start_light(block))
        if transition_index is not None or applied:
            self._record_optogenetic_event(
                session_time=session_time,
                mating=mating,
                valid_mating_number=valid_mating_number,
                transition_index=transition_index,
                requested_light_on=True,
                result="applied" if applied else "failed",
                reason=reason if applied else "Arduino did not accept light ON command",
                time_into_mating_s=block.time_seconds,
            )
        if not applied:
            return "failed"
        self._optogenetic_active_mating_identity = id(mating)
        self._optogenetic_active_valid_number = valid_mating_number
        self._optogenetic_interrupted_mating_ids.discard(id(mating))
        arm_rejoin = getattr(
            getattr(self, "mating_monitor", None),
            "_arm_post_stimulus_rejoin_protection",
            None,
        )
        if arm_rejoin is not None:
            try:
                arm_rejoin(mating, session_time, source="optogenetic light")
            except Exception:
                scheduler_logger = getattr(
                    self,
                    "logger",
                    logging.getLogger(__name__),
                )
                scheduler_logger.exception(
                    "Could not arm mating continuity after optogenetic light-on"
                )
                self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Light-on safety follow-up failed; fail-safe OFF",
                    mating=mating,
                    valid_mating_number=valid_mating_number,
                    force=True,
                )
                return "failed"
        self.opto_status_label.config(
            text=f"Light ON | valid mating #{valid_mating_number}",
            foreground="green",
        )
        return "applied"

    def _process_inactive_optogenetic_mating(
        self,
        mating,
        valid_mating_number: int,
        session_time: float,
    ) -> None:
        """Resolve transitions that become due while the mating has no active pair."""
        if not vibration_mating_selected(
            self.session_optogenetic_mating_numbers,
            valid_mating_number,
        ):
            return
        start_time = getattr(mating, "start_time_session", None)
        if start_time is None:
            return
        time_into_mating = max(0.0, session_time - float(start_time))
        for index, block in enumerate(self.optogenetic_blocks):
            key = (id(mating), index)
            transition_state = self._optogenetic_transition_states.get(key)
            retry_failed_off = transition_state == "failed" and not block.light_on
            if transition_state is not None and not retry_failed_off:
                continue
            if time_into_mating < block.time_seconds:
                continue
            if block.light_on:
                self._optogenetic_transition_states[key] = "skipped"
                self._record_optogenetic_event(
                    session_time=session_time,
                    mating=mating,
                    valid_mating_number=valid_mating_number,
                    transition_index=index,
                    requested_light_on=True,
                    result="skipped",
                    reason="No confirmed mating was active at the scheduled time",
                    time_into_mating_s=block.time_seconds,
                )
            else:
                stopped = self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Scheduled light-off while mating was inactive",
                    mating=mating,
                    valid_mating_number=valid_mating_number,
                    force=True,
                    transition_index=index,
                    time_into_mating_s=block.time_seconds,
                )
                self._optogenetic_transition_states[key] = (
                    "applied" if stopped else "failed"
                )

    def _handle_optogenetic_schedule(self, session_time: float) -> None:
        """Execute the selected valid mating's continuous light-state schedule."""
        controller = getattr(self, "optogenetic", None)
        monitor = getattr(self, "mating_monitor", None)
        if controller is None or monitor is None:
            return
        if (not getattr(self, "session_optogenetics_enabled", False)
                or not config.PUNISHMENT_OUTPUTS_ENABLED):
            if controller.is_active:
                self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Optogenetics disabled for this session",
                    force=True,
                )
            return

        current_mating = getattr(monitor, "current_mating", None)
        current_is_active = monitor_mating_is_active(monitor, current_mating)
        if not current_is_active:
            if controller.is_active:
                active_mating = self._resolve_illuminated_mating()
                stopped = self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Mating ended; fail-safe light shutoff",
                    mating=active_mating,
                    valid_mating_number=self._optogenetic_active_valid_number,
                    mark_interrupted=True,
                    force=True,
                )
                if not stopped:
                    return
            pending = []
            for record in getattr(monitor, "_pending_end", {}).values():
                mating = record.get("mating")
                if mating is not None and all(id(mating) != id(item) for item in pending):
                    pending.append(mating)
            if current_mating is not None and all(
                id(current_mating) != id(item) for item in pending
            ):
                pending.append(current_mating)
            completed_before = completed_mating_count(
                monitor,
                config.MIN_VALID_DURATION_SECONDS,
            )
            pending.sort(
                key=lambda mating: (
                    float(mating.start_time_session)
                    if getattr(mating, "start_time_session", None) is not None
                    else math.inf
                )
            )
            for offset, mating in enumerate(pending, start=1):
                self._process_inactive_optogenetic_mating(
                    mating,
                    completed_before + offset,
                    session_time,
                )
            if not controller.is_active:
                self.opto_status_label.config(
                    text="Light OFF | waiting for selected mating",
                    foreground="gray",
                )
            return

        valid_mating_number = current_valid_mating_number(
            monitor,
            config.MIN_VALID_DURATION_SECONDS,
        )
        if valid_mating_number is None:
            return
        selected = vibration_mating_selected(
            self.session_optogenetic_mating_numbers,
            valid_mating_number,
        )
        mating_identity = id(current_mating)
        if (controller.is_active
                and self._optogenetic_active_mating_identity != mating_identity):
            illuminated_mating = self._resolve_illuminated_mating()
            illuminated_is_active = monitor_mating_is_active(
                monitor,
                illuminated_mating,
            )
            if not self._force_optogenetic_off(
                session_time=session_time,
                reason="Active mating identity changed",
                mating=illuminated_mating,
                valid_mating_number=self._optogenetic_active_valid_number,
                mark_interrupted=not illuminated_is_active,
                force=True,
            ):
                return

        if not selected:
            if controller.is_active:
                self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Current valid mating is not selected for optogenetics",
                    mating=current_mating,
                    valid_mating_number=valid_mating_number,
                    force=True,
                )
            start_time = getattr(current_mating, "start_time_session", None)
            if start_time is not None:
                time_into_mating = max(0.0, session_time - float(start_time))
                for index, block in enumerate(self.optogenetic_blocks):
                    key = (mating_identity, index)
                    if (key in self._optogenetic_transition_states
                            or time_into_mating < block.time_seconds):
                        continue
                    self._optogenetic_transition_states[key] = "skipped"
                    self._record_optogenetic_event(
                        session_time=session_time,
                        mating=current_mating,
                        valid_mating_number=valid_mating_number,
                        transition_index=index,
                        requested_light_on=block.light_on,
                        result="skipped",
                        reason=UNSELECTED_MATING_OPTOGENETIC_SKIP_REASON,
                        time_into_mating_s=block.time_seconds,
                    )
            self.opto_status_label.config(
                text=f"Light OFF | valid mating #{valid_mating_number} not selected",
                foreground="gray",
            )
            return

        start_time = getattr(current_mating, "start_time_session", None)
        if start_time is None:
            return
        time_into_mating = max(0.0, session_time - float(start_time))
        due_indices = [
            index
            for index, block in enumerate(self.optogenetic_blocks)
            if time_into_mating >= block.time_seconds
        ]
        if not due_indices:
            self.opto_status_label.config(
                text=f"Light OFF | valid mating #{valid_mating_number}",
                foreground="gray",
            )
            return

        latest_due = due_indices[-1]
        for index in due_indices[:-1]:
            key = (mating_identity, index)
            if key in self._optogenetic_transition_states:
                continue
            self._optogenetic_transition_states[key] = "superseded"
            block = self.optogenetic_blocks[index]
            self._record_optogenetic_event(
                session_time=session_time,
                mating=current_mating,
                valid_mating_number=valid_mating_number,
                transition_index=index,
                requested_light_on=block.light_on,
                result="superseded",
                reason="A later light transition was already due on this processed frame",
                time_into_mating_s=block.time_seconds,
            )

        block = self.optogenetic_blocks[latest_due]
        key = (mating_identity, latest_due)
        transition_state = self._optogenetic_transition_states.get(key)
        if transition_state is None:
            if block.light_on:
                verdict = self._apply_optogenetic_on(
                    block=block,
                    mating=current_mating,
                    valid_mating_number=valid_mating_number,
                    session_time=session_time,
                    transition_index=latest_due,
                    reason="Scheduled light-on transition",
                )
                self._optogenetic_transition_states[key] = verdict
            else:
                stopped = self._force_optogenetic_off(
                    session_time=session_time,
                    reason="Scheduled light-off transition",
                    mating=current_mating,
                    valid_mating_number=valid_mating_number,
                    force=True,
                    transition_index=latest_due,
                    time_into_mating_s=block.time_seconds,
                )
                self._optogenetic_transition_states[key] = (
                    "applied" if stopped else "failed"
                )
            return

        if not block.light_on and transition_state == "failed":
            stopped = self._force_optogenetic_off(
                session_time=session_time,
                reason="Scheduled light-off transition",
                mating=current_mating,
                valid_mating_number=valid_mating_number,
                force=True,
                transition_index=latest_due,
                time_into_mating_s=block.time_seconds,
            )
            self._optogenetic_transition_states[key] = (
                "applied" if stopped else "failed"
            )
            return

        if (block.light_on
                and transition_state == "failed"
                and controller.is_active):
            self._force_optogenetic_off(
                session_time=session_time,
                reason="Light-on safety follow-up failed; fail-safe OFF",
                mating=current_mating,
                valid_mating_number=valid_mating_number,
                force=True,
            )
            return

        if (block.light_on
                and transition_state == "applied"
                and mating_identity in self._optogenetic_interrupted_mating_ids
                and not controller.is_active):
            self._apply_optogenetic_on(
                block=block,
                mating=current_mating,
                valid_mating_number=valid_mating_number,
                session_time=session_time,
                transition_index=None,
                reason="Same mating rejoined during its ON interval",
            )

    def _post_mating_records(self):
        """Return post-end vibration records attached to finalized valid matings."""
        records = []
        monitor = getattr(self, "mating_monitor", None)
        if monitor is None:
            return records
        for mating in getattr(monitor, "completed_matings", []):
            for scheduled in getattr(mating, "scheduled_punishments", []):
                if getattr(scheduled, "schedule_basis", "mating_start") == "mating_end":
                    records.append((mating, scheduled))
        return records

    def _register_post_mating_vibrations(self) -> int:
        """Create one auditable post-end record for each newly finalized valid mating."""
        monitor = getattr(self, "mating_monitor", None)
        if (monitor is None
                or not getattr(self, "session_post_mating_vibrations_enabled", False)):
            return 0

        processed = getattr(self, "_post_mating_processed_ids", None)
        if processed is None:
            processed = set()
            self._post_mating_processed_ids = processed
        valid_by_identity = {
            id(mating): (valid_number, mating)
            for valid_number, mating in valid_completed_matings_in_order(
                monitor,
                config.MIN_VALID_DURATION_SECONDS,
            )
        }
        created = 0
        for mating in getattr(monitor, "completed_matings", []):
            identity = id(mating)
            if identity in processed:
                continue
            processed.add(identity)
            valid_entry = valid_by_identity.get(identity)
            if valid_entry is None:
                continue

            valid_number, mating = valid_entry
            end_time = getattr(mating, "end_time_session", None)
            start_time = getattr(mating, "start_time_session", None)
            if end_time is None or start_time is None:
                continue
            delay = max(
                0.0,
                float(getattr(self, "session_post_mating_delay_seconds", 0.0)),
            )
            due_time = float(end_time) + delay
            scheduled = ScheduledPunishment(
                time_into_mating_seconds=max(0.0, due_time - float(start_time)),
                valid_mating_number=valid_number,
                schedule_basis="mating_end",
                delay_after_end_seconds=delay,
                due_session_time=due_time,
            )
            selection = getattr(
                self,
                "session_post_mating_vibration_numbers",
                None,
            )
            if not vibration_mating_selected(selection, valid_number):
                scheduled.skipped_reason = (
                    UNSELECTED_POST_MATING_VIBRATION_SKIP_REASON
                )
            elif not getattr(self, "session_vibrations_enabled", True):
                scheduled.skipped_reason = CONTROL_TRIAL_VIBRATION_SKIP_REASON
            mating.scheduled_punishments.append(scheduled)
            created += 1

            internal_event_id = getattr(mating, "event_id", None)
            if scheduled.skipped_reason is None:
                self._log(
                    "After-mating vibration scheduled for valid mating "
                    f"#{valid_number} (internal event #{internal_event_id}): "
                    f"observed end {end_time:.1f}s + {delay:g}s -> due {due_time:.1f}s"
                )
            else:
                self._log(
                    "After-mating vibration not scheduled for valid mating "
                    f"#{valid_number} (internal event #{internal_event_id}): "
                    f"{scheduled.skipped_reason}"
                )
        return created

    def _handle_post_mating_vibration(self, session_time: float) -> None:
        """Start the oldest due post-end pulse, retrying after relay cooldown."""
        self._register_post_mating_vibrations()
        if (not getattr(self, "session_vibrations_enabled", True)
                or not getattr(self, "session_post_mating_vibrations_enabled", False)
                or getattr(self, "_post_mating_bout_active", False)):
            return

        punishment = getattr(self, "punishment", None)
        if punishment is not None and punishment.is_punishing:
            return
        pending = [
            (mating, scheduled)
            for mating, scheduled in self._post_mating_records()
            if (not scheduled.delivered
                and scheduled.skipped_reason is None
                and scheduled.due_session_time is not None
                and session_time >= scheduled.due_session_time)
        ]
        pending.sort(key=lambda item: item[1].due_session_time)
        if not pending:
            return

        mating, scheduled = pending[0]
        valid_number = scheduled.valid_mating_number
        internal_event_id = getattr(mating, "event_id", None)
        if punishment is None or not punishment.connected:
            scheduled.skipped_reason = "Arduino not connected"
            self._log(
                "After-mating vibration skipped for valid mating "
                f"#{valid_number} (internal event #{internal_event_id}): "
                "Arduino not connected"
            )
            return

        if punishment.trigger_punishment():
            scheduled.delivered = True
            scheduled.delivery_session_time = session_time
            scheduled.stimulus_duration_seconds = (
                punishment.planned_bout_duration_seconds()
            )
            self._post_mating_bout_active = True
            observe_stimulus = getattr(
                getattr(self, "mating_monitor", None),
                "observe_external_stimulus",
                None,
            )
            if observe_stimulus is not None:
                observe_stimulus(
                    session_time,
                    scheduled.stimulus_duration_seconds,
                )
            getattr(self, "_post_mating_deferred_record_ids", set()).discard(
                id(scheduled)
            )
            self._log(
                "After-mating vibration triggered for valid mating "
                f"#{valid_number} (internal event #{internal_event_id}) at "
                f"{session_time:.1f}s; observed end was "
                f"{getattr(mating, 'end_time_session', 0.0):.1f}s"
            )
            return

        if not punishment.connected:
            scheduled.skipped_reason = "Arduino connection failed"
            self._log(
                "After-mating vibration skipped for valid mating "
                f"#{valid_number}: Arduino connection failed"
            )
            return

        deferred = getattr(self, "_post_mating_deferred_record_ids", None)
        if deferred is None:
            deferred = set()
            self._post_mating_deferred_record_ids = deferred
        if id(scheduled) not in deferred:
            deferred.add(id(scheduled))
            self._log(
                "After-mating vibration due for valid mating "
                f"#{valid_number}, waiting for the active bout/cooldown to clear"
            )

    def _post_mating_stop_hold_required(self, valid_ended: int) -> bool:
        """Keep count auto-stop alive until required post-end bouts are resolved."""
        if (not getattr(self, "session_vibrations_enabled", True)
                or not getattr(self, "session_post_mating_vibrations_enabled", False)):
            return False
        if getattr(self, "_post_mating_bout_active", False):
            return True

        selection = getattr(
            self,
            "session_post_mating_vibration_numbers",
            None,
        )
        required = {
            number for number in range(1, max(0, int(valid_ended)) + 1)
            if vibration_mating_selected(selection, number)
        }
        if not required:
            return False
        resolved = {
            scheduled.valid_mating_number
            for _mating, scheduled in self._post_mating_records()
            if (scheduled.delivered or scheduled.skipped_reason is not None)
        }
        return not required.issubset(resolved)

    def _handle_scheduled_vibration(self, pending_punishment: Optional[float],
                                    session_time: float):
        """Dispatch or explicitly skip a scheduled relay vibration for this session."""
        if pending_punishment is None:
            return
        current_mating = getattr(self.mating_monitor, "current_mating", None)
        internal_event_id = getattr(current_mating, "event_id", None)
        valid_mating_number = current_valid_mating_number(
            self.mating_monitor,
            config.MIN_VALID_DURATION_SECONDS,
        )
        if current_mating is not None:
            for scheduled in getattr(current_mating, "scheduled_punishments", []):
                if (scheduled.time_into_mating_seconds == pending_punishment
                        and not scheduled.delivered and scheduled.skipped_reason is None):
                    scheduled.valid_mating_number = valid_mating_number
                    break
        if not self.session_vibrations_enabled:
            self._log(
                f"Vibration skipped at {pending_punishment/60:.1f}min: control trial"
            )
            self.mating_monitor.mark_punishment_skipped(
                pending_punishment,
                CONTROL_TRIAL_VIBRATION_SKIP_REASON,
            )
            return
        selection = getattr(self, "session_vibration_mating_numbers", None)
        if selection is not None:
            if (valid_mating_number is None
                    or not vibration_mating_selected(selection, valid_mating_number)):
                reason = (
                    UNSELECTED_MATING_VIBRATION_SKIP_REASON
                    if valid_mating_number is None
                    else (
                        f"Valid mating #{valid_mating_number} not selected for vibration "
                        f"(internal event #{internal_event_id})"
                    )
                )
                detail = (
                    "unknown"
                    if valid_mating_number is None
                    else f"#{valid_mating_number} (internal event #{internal_event_id})"
                )
                self._log(
                    f"Vibration skipped at {pending_punishment/60:.1f}min: "
                    f"valid mating {detail} is not selected"
                )
                self.mating_monitor.mark_punishment_skipped(
                    pending_punishment,
                    reason,
                )
                return
        if self.punishment and self.punishment.connected:
            if self.punishment.trigger_punishment():
                identity = (
                    f" for valid mating #{valid_mating_number} "
                    f"(internal event #{internal_event_id})"
                    if valid_mating_number is not None else ""
                )
                self._log(
                    f"Punishment triggered at {pending_punishment/60:.1f}min "
                    f"into mating{identity}"
                )
                self.mating_monitor.mark_punishment_delivered(
                    pending_punishment,
                    session_time,
                    stimulus_duration_seconds=(
                        self.punishment.planned_bout_duration_seconds()
                    ),
                )
            else:
                reason = "Relay busy or in cooldown"
                self._log(
                    f"Punishment skipped at {pending_punishment/60:.1f}min: {reason}"
                )
                self.mating_monitor.mark_punishment_skipped(
                    pending_punishment, reason
                )
            return
        reason = "Arduino not connected"
        self._log(f"Punishment skipped at {pending_punishment/60:.1f}min: {reason}")
        self.mating_monitor.mark_punishment_skipped(pending_punishment, reason)
    
    def _update_frame(self):
        """Main frame update loop."""
        if self.is_streaming and self.camera:
            frame = None
            detections = []
            mating_detections = []
            sustain_detections = []
            processed_frame_timestamp = None
            
            # In live mode, use ThreadedFrameProcessor for better performance
            if self.is_live_mode and self.threaded_processor:
                fatal_error = self.threaded_processor.fatal_error
                if fatal_error:
                    self._log(f"ERROR: inference failed; stopping experiment: {fatal_error}")
                    messagebox.showerror(
                        "Inference failed",
                        "Model inference failed, so the experiment was stopped.\n\n"
                        f"{fatal_error}",
                    )
                    self._toggle_live_mode(stop_reason="inference_error")
                    return
                result = self.threaded_processor.get_result()
                if result:
                    frame = result.frame
                    detections = result.detections
                    mating_detections = result.mating_detections
                    sustain_detections = result.sustain_detections
                    processed_frame_timestamp = result.timestamp
                    
                    # Show camera delivery and completed inference as separate rates.
                    stats = self.threaded_processor.get_stats()
                    mode = f"auto {self.camera_fps}" if self.auto_fps_enabled else f"fixed {self.camera_fps}"
                    self.fps_label.config(
                        text=(f"FPS: {stats['capture_fps']:.1f}/{stats['processing_fps']:.1f} "
                              f"({mode})"))
            else:
                # Not in live mode - read directly (for calibration preview)
                frame = self.camera.read_frame()
                if frame is not None:
                    detections, mating_detections = preview_model_detections(
                        frame, self.detector, self.mating_detector
                    )
            
            if frame is not None:
                # Preserve an unannotated copy for the snapshot button.
                self.current_raw_frame = frame.copy()
                
                display_frame = frame.copy()
                
                display_detections = preview_fly_detections(detections, self.mating_monitor)
                
                # Draw fly model detections (green)
                for det in display_detections:
                    x1, y1, x2, y2 = det.bbox
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(display_frame, det.center, 3, (0, 0, 255), -1)
                    cv2.putText(display_frame, f"F:{det.confidence:.2f}", 
                               (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Draw the strongest qualifying pair-model box in magenta.
                valid_mating = [
                    detection for detection in mating_detections
                    if detection.confidence >= MATING_PAIR_CONF
                ]
                best_mating_det = max(valid_mating, key=lambda detection: detection.confidence, default=None)
                if best_mating_det:
                    x1, y1, x2, y2 = best_mating_det.bbox
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.circle(display_frame, best_mating_det.center, 5, (255, 0, 255), -1)
                    overlay_label = "P" if config.PAIR_ONLY else "M"
                    cv2.putText(display_frame, f"{overlay_label}:{best_mating_det.confidence:.2f}",
                                (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                
                # Update flies count (show fly count and mating yes/no)
                mating_status = "YES" if best_mating_det else "no"
                if config.PAIR_ONLY:
                    self.flies_label.config(
                        text=f"Pair boxes: {len(valid_mating)} | Box: {mating_status}"
                    )
                else:
                    self.flies_label.config(
                        text=f"Flies: {len(display_detections)} | Mating: {mating_status}"
                    )
                
                # Live mode processing
                if self.is_live_mode and self.mating_monitor:
                    elapsed = time.time() - self.session_start_time
                    if duration_limit_reached(
                        elapsed,
                        self.total_experiment_duration_sec,
                        self.stop_after_matings,
                        self.session_run_until_stopped,
                    ):
                        self._log("Experiment duration reached - auto-stopping")
                        self._toggle_live_mode(stop_reason="duration_limit")
                        return
                    
                    # Duration mode shows elapsed time against the configured limit.
                    elapsed_min = int(elapsed // 60)
                    elapsed_sec = int(elapsed % 60)
                    if self.session_run_until_stopped:
                        elapsed_hours = int(elapsed // 3600)
                        elapsed_minutes = int((elapsed % 3600) // 60)
                        self.session_time_label.config(
                            text=(
                                f"Session: {elapsed_hours}:"
                                f"{elapsed_minutes:02d}:{elapsed_sec:02d} | manual stop"
                            )
                        )
                    elif self.stop_after_matings == 0:
                        total_min = int(self.total_experiment_duration_sec // 60)
                        self.session_time_label.config(
                            text=f"Session: {elapsed_min}:{elapsed_sec:02d} / {total_min}:00")
                    
                    monitor_now = (
                        max(self.session_start_time, processed_frame_timestamp)
                        if processed_frame_timestamp is not None else time.time()
                    )
                    if (self.punishment and self.punishment.is_punishing
                            and self.mating_monitor.session_start_time is not None):
                        projected_session_time = max(
                            0.0,
                            monitor_now - self.mating_monitor.session_start_time,
                        )
                        self.mating_monitor.note_punishment_activity(projected_session_time)
                    state, mating_confirmed, pending_punishment = self.mating_monitor.update(
                        detections, (OUTPUT_SIZE, OUTPUT_SIZE), mating_detections, self.optogenetic,
                        now=monitor_now, sustain_mating_detections=sustain_detections,
                    )

                    valid_ended = ended_mating_count(
                        self.mating_monitor,
                        config.MIN_VALID_DURATION_SECONDS,
                    )
                    count_stop_requested = False
                    if self.stop_after_matings > 0:
                        self.session_time_label.config(
                            text=(f"Session: {elapsed_min}:{elapsed_sec:02d} | "
                                  f"Target: {valid_ended}/{self.stop_after_matings} ended")
                        )
                        previous_deadline = self.target_stop_time
                        now = time.time()
                        self.target_stop_time, armed, stop_now = advance_count_stop(
                            self.target_stop_time,
                            valid_ended,
                            self.stop_after_matings,
                            self.stop_trailing_sec,
                            now,
                        )
                        if previous_deadline is not None and self.target_stop_time is None:
                            self._count_stop_post_hold_logged = False
                            self._log(
                                f"Auto-stop tail cancelled: mating target returned to "
                                f"{valid_ended}/{self.stop_after_matings} ended after a rejoin"
                            )
                        if armed:
                            self._count_stop_post_hold_logged = False
                            self._log(
                                f"Mating target reached ({valid_ended}/"
                                f"{self.stop_after_matings}) - recording "
                                f"{self.stop_trailing_sec:.0f}s more, then stopping"
                            )
                        count_stop_requested = stop_now

                    # Check for test punishment trigger (behavioral verification)
                    # A verification-output fault is logged without killing acquisition.
                    try:
                        self._handle_test_vibration()
                    except Exception as e:
                        self.logger.error(f"Test punishment error: {e}")
                        self._log(f"Warning: Test punishment error - {e}")
                    
                    # Handle state colors
                    if state == MatingState.BASELINE:
                        border_color = SAFE_COLOR_BGR
                    elif state == MatingState.MATING_CANDIDATE:
                        border_color = MATING_CANDIDATE_COLOR_BGR
                    elif state == MatingState.MATING_TESTING:
                        border_color = MATING_CANDIDATE_COLOR_BGR  # Same as candidate (yellow)
                    else:
                        border_color = MATING_COLOR_BGR
                    
                    cv2.rectangle(display_frame, (0, 0), 
                                 (OUTPUT_SIZE-1, OUTPUT_SIZE-1), 
                                 border_color, BORDER_WIDTH)
                    
                    # Update state label
                    state_text = display_mating_state(state)
                    self.state_label.config(text=f"State: {state_text}")
                    
                    # Mirror the monitor state in the compact status panel.
                    self.live_state_label.config(text=state_text)
                    preview_count = len(valid_mating) if config.PAIR_ONLY else len(display_detections)
                    self.live_fly_count_label.config(text=str(preview_count))
                    self.live_mating_label.config(text="YES" if best_mating_det else "no")
                    self.live_mating_count_label.config(
                        text=live_valid_mating_count_text(
                            self.mating_monitor,
                            config.MIN_VALID_DURATION_SECONDS,
                        )
                    )
                    if self.session_run_until_stopped:
                        self.live_target_progress_label.config(text="manual stop")
                    elif self.stop_after_matings > 0:
                        self.live_target_progress_label.config(
                            text=f"{valid_ended}/{self.stop_after_matings} ended"
                        )
                    else:
                        self.live_target_progress_label.config(text="off")
                    
                    # Candidate/Testing timer with the actual persistence requirement.
                    candidate_dur = self.mating_monitor.get_candidate_duration()
                    testing_dur = self.mating_monitor.get_testing_duration()
                    
                    if testing_dur is not None:
                        remaining = max(0.0, TEST_VERIFICATION_SECONDS - testing_dur)
                        frame_ratio = self.mating_monitor.get_testing_frame_ratio()
                        ratio_str = f" ({frame_ratio:.0%})" if frame_ratio is not None else ""
                        self.candidate_timer_label.config(
                            text=f"Testing pair: {remaining:.1f}s left{ratio_str}"
                        )
                        self.live_countdown_label.config(
                            text=f"Test: {remaining:.1f}s left", foreground='orange'
                        )
                    elif candidate_dur is not None:
                        frame_ratio = self.mating_monitor.get_candidate_frame_ratio()
                        candidate_text, countdown_text, countdown_color = confirmation_display(
                            candidate_dur,
                            confirmation_requirement_seconds(self.mating_monitor),
                            frame_ratio,
                            config.PERSIST_FRACTION,
                        )
                        self.candidate_timer_label.config(text=candidate_text)
                        self.live_countdown_label.config(
                            text=countdown_text,
                            foreground=countdown_color,
                        )
                    elif state == MatingState.MATING_CONFIRMED:
                        self.candidate_timer_label.config(
                            text="Mating confirmed: monitoring for separation"
                        )
                        self.live_countdown_label.config(
                            text="Mating active", foreground='green'
                        )
                    else:
                        exit_remaining = self.mating_monitor.get_exit_hysteresis_remaining()
                        if exit_remaining is not None:
                            self.candidate_timer_label.config(
                                text=f"Pair exit check: {exit_remaining:.1f}s left"
                            )
                            self.live_countdown_label.config(
                                text=f"Exit: {exit_remaining:.1f}s left", foreground='red'
                            )
                        else:
                            self.candidate_timer_label.config(text="")
                            self.live_countdown_label.config(text="--", foreground='gray')
                    
                    # Mating duration
                    mating_dur = self.mating_monitor.get_current_mating_duration()
                    if mating_dur is not None:
                        onset_time = self.mating_monitor.current_mating.start_time_session
                        self.mating_duration_label.config(
                            text=(f"Mating onset: {format_session_timestamp(onset_time)} | "
                                  f"Duration: {mating_dur/60:.1f} min"))
                        self.live_mating_duration_label.config(text=f"{mating_dur/60:.1f} min")
                        if self.mating_monitor.current_mating:
                            mm = self.mating_monitor.current_mating.total_movement_mm
                            self.movement_label.config(text=f"Movement: {mm:.1f} mm")
                    else:
                        self.mating_duration_label.config(text="Mating: --")
                        self.movement_label.config(text="Movement: --")
                        self.live_mating_duration_label.config(text="--")
                    
                    # Post-punishment tracking status
                    active_trackers = len(self.mating_monitor.active_post_punishment_trackers)
                    if active_trackers > 0:
                        self.post_punishment_label.config(
                            text=f"Tracking {active_trackers} post-punishment")
                    else:
                        self.post_punishment_label.config(text="")
                    
                    # Handle mating confirmed
                    if mating_confirmed:
                        current_number = current_valid_mating_number(
                            self.mating_monitor,
                            config.MIN_VALID_DURATION_SECONDS,
                        )
                        message = "Pair confirmed"
                        if current_number is not None:
                            message += (
                                f"; protocol position is provisional valid mating "
                                f"#{current_number}."
                            )
                        else:
                            message += "."
                        if self.stop_after_matings > 0:
                            message += (
                                f" Auto-stop progress remains {valid_ended}/"
                                f"{self.stop_after_matings} until this mating ends."
                            )
                        self._log(message)
                    
                    # Determine if mating is active (for contingent punishment)
                    # Verification pulses may continue while the monitor is in its test state.
                    mating_active = state in (MatingState.MATING_CONFIRMED, MatingState.MATING_TESTING)
                    
                    # Service scheduled and post-mating relay outputs without letting a
                    # hardware exception stop video acquisition.
                    try:
                        session_time = self.mating_monitor.last_session_time
                        self._handle_scheduled_vibration(
                            pending_punishment,
                            session_time,
                        )
                        self._handle_post_mating_vibration(session_time)
                        
                        # Advance the nonblocking pulse state machine once per frame.
                        if self.punishment:
                            was_punishing = self.punishment.is_punishing
                            post_mating_bout = self._post_mating_bout_active
                            self.punishment.update(
                                punishment_bout_may_continue(
                                    mating_active,
                                    post_mating_bout,
                                )
                            )
                            if was_punishing and not self.punishment.is_punishing:
                                self.mating_monitor.note_punishment_activity(
                                    session_time,
                                    completed=True,
                                )
                                if post_mating_bout:
                                    self._post_mating_bout_active = False
                            
                            # Update punishment status display
                            if self.session_vibrations_enabled:
                                self.punishment_status_label.config(
                                    text=f"Vibration: {self.punishment.get_status()}"
                                )
                            else:
                                self.punishment_status_label.config(
                                    text="Vibrations: OFF (control)"
                                )
                            
                            # Log if punishment just stopped
                            if was_punishing and not self.punishment.is_punishing:
                                bout_stats = self.punishment.get_bout_stats()
                                self._log(f"Punishment ended: {bout_stats['pulse_count']} pulses, "
                                         f"{bout_stats['total_punishment_ms']:.0f}ms total")
                    except Exception as e:
                        self.logger.error(f"Punishment handling error: {e}")
                        self._log(f"Warning: Punishment error - {e}")

                    if count_stop_requested:
                        if self._post_mating_stop_hold_required(valid_ended):
                            if not self._count_stop_post_hold_logged:
                                self._count_stop_post_hold_logged = True
                                self._log(
                                    "Auto-stop waiting for required after-mating "
                                    "vibration(s) to finish"
                                )
                        else:
                            self._log("Trailing record complete - auto-stopping")
                            self._toggle_live_mode(stop_reason="mating_target")
                            return
                    
                    try:
                        self._handle_optogenetic_schedule(session_time)
                    except Exception as e:
                        self.logger.exception("Optogenetic schedule error")
                        self._log(f"Warning: Optogenetic error - {e}")
                    
                    # Record frame (raw, without overlay rectangles)
                    if self.video_recorder:
                        try:
                            rotated = self.video_recorder.write_frame(
                                frame,
                                session_elapsed_s=elapsed,
                            )
                        except RecordingError as exc:
                            self.logger.exception(
                                "Video recording could not continue safely"
                            )
                            self._log(
                                "ERROR: video recording could not continue; "
                                f"stopping and saving the session: {exc}"
                            )
                            if "video_recording_interrupted" not in self.session_artifact_errors:
                                self.session_artifact_errors.append(
                                    "video_recording_interrupted"
                                )
                            self._toggle_live_mode(
                                stop_reason="video_recording_safety_stop"
                            )
                            return
                        if rotated:
                            self._log(
                                "Video segment finalized; now recording "
                                f"v{self.video_recorder.segment_index}: "
                                f"{self.video_recorder.filepath}"
                            )
                            self._checkpoint_session_summary(force=True)
                    self._refresh_mating_timeline()
                    self._checkpoint_session_summary()
                
                else:
                    self.state_label.config(text="State: --")
                    self.candidate_timer_label.config(text="")
                    self.post_punishment_label.config(text="")
                    # Reset live status panel
                    self.live_state_label.config(text="--")
                    self.live_countdown_label.config(text="--", foreground='gray')
                    self.live_fly_count_label.config(text="--")
                    self.live_mating_label.config(text="--")
                    self.live_mating_count_label.config(text="0 ended")
                    self.live_target_progress_label.config(text="--")
                    self.live_mating_duration_label.config(text="--")
                
                # Convert to PhotoImage
                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image)
                self.video_label.configure(image=photo)
                self.video_label.image = photo
        
        # Schedule next update
        self.after(30, self._update_frame)  # ~33 FPS GUI update
    
    def _on_close(self):
        """Handle window close."""
        if self.is_live_mode:
            if messagebox.askyesno("Confirm", "Experiment is running. Stop and save?"):
                self._toggle_live_mode(stop_reason="window_closed")
            else:
                return
        
        if self.is_streaming:
            self._toggle_streaming()
        
        if self.optogenetic:
            self.optogenetic.stop_light(force=True)

        if self.punishment:
            self.punishment.disconnect()
        
        self.destroy()
