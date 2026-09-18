"""Turn frame-by-frame pair detections into confirmation evidence.

``PersistenceGate`` keeps one rolling presence window per tracked pair. A short
detector blink can be bridged, but a candidate confirms only after the configured
fraction and minimum-frame requirements are met.

``VibrationTestCoordinator`` implements the optional pre-confirmation behavior
test. It chooses one eligible pair, requests a test vibration, waits through the
test and recovery phases, and reports whether that pair remained present. The
coordinator does not talk to the relay directly; the GUI performs the requested
hardware action.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional


# Per-pair, gap-bridged persistence.
class PairPersistence:
    """Store a rolling, gap-bridged presence window for one tracker event."""

    def __init__(self, window_frames: int, gap_frames: int):
        """Create a window and clamp both frame counts to valid ranges."""
        self.window_frames = max(1, int(window_frames))
        self.gap_frames = max(0, int(gap_frames))
        self.window: Deque[bool] = deque(maxlen=self.window_frames)
        self.last_present_idx: Optional[int] = None  # frame index of most recent real box

    def update(self, frame_index: int, has_box: bool) -> None:
        """Append one frame, treating a short box dropout as continued presence."""
        # Bridge short dropouts: if the box vanished for <= gap_frames, treat as present.
        if has_box:
            bridged = True
        elif self.last_present_idx is not None and (frame_index - self.last_present_idx) <= self.gap_frames:
            bridged = True
        else:
            bridged = False
        self.window.append(bridged)
        if has_box:
            self.last_present_idx = frame_index

    @property
    def present_fraction(self) -> float:
        """Return the fraction of stored frames counted as pair-box present."""
        if not self.window:
            return 0.0
        return sum(1 for b in self.window if b) / len(self.window)


class PersistenceGate:
    """Own one ``PairPersistence`` window per tracker event ID."""

    def __init__(self, window_frames: int, fraction: float,
                 min_frames: int, gap_frames: int):
        """Set the required window length, evidence fraction, and minimum history."""
        self.window_frames = max(1, int(window_frames))
        self.fraction = float(fraction)
        self.min_frames = max(1, int(min_frames))
        self.gap_frames = max(0, int(gap_frames))
        self._records: Dict[str, PairPersistence] = {}

    def update(self, event_id: str, frame_index: int, has_box: bool) -> None:
        """Record pair-box presence for an event, creating its window on first use."""
        rec = self._records.get(event_id)
        if rec is None:
            rec = PairPersistence(self.window_frames, self.gap_frames)
            self._records[event_id] = rec
        rec.update(frame_index, has_box)

    def is_persistent(self, event_id: str) -> bool:
        """Return true after the event has enough frames and evidence fraction."""
        rec = self._records.get(event_id)
        if rec is None:
            return False
        if len(rec.window) < self.min_frames:
            return False
        return rec.present_fraction >= self.fraction

    def present_fraction(self, event_id: str) -> float:
        """Return an event's current evidence fraction, or zero if it is unknown."""
        rec = self._records.get(event_id)
        return rec.present_fraction if rec is not None else 0.0

    def drop_event(self, event_id: str) -> None:
        """Delete persistence history after an event ends or changes identity."""
        self._records.pop(event_id, None)

    def active_event_ids(self) -> List[str]:
        """Return the tracker event IDs that currently have persistence history."""
        return list(self._records)


# Optional behavioral verification state.
class VerifyPhase(str, Enum):
    """Lifecycle phases for the optional pre-confirmation vibration test."""

    SUSTAINING = "sustaining"
    TESTING = "testing"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


@dataclass
class VibrationTestConfig:
    """Timing and evidence thresholds for optional behavioral verification."""

    sustain_seconds: float = 30.0
    sustain_fraction: float = 0.85
    window_seconds: float = 10.0
    fraction: float = 0.80
    cooldown_seconds: float = 8.0
    max_retests: int = 3


@dataclass
class PairStatus:
    """Read-only status shown for one pair during behavioral verification."""

    event_id: str
    phase: VerifyPhase
    sustain_remaining: float = 0.0
    window_remaining: float = 0.0
    retests: int = 0


@dataclass
class VibrationTestResult:
    """Actions and confirmations produced by one coordinator update."""

    fire_now: bool
    newly_confirmed: List[str] = field(default_factory=list)
    statuses: Dict[str, "PairStatus"] = field(default_factory=dict)


@dataclass
class _Record:
    """Internal counters for one event being verified."""

    phase: VerifyPhase = VerifyPhase.SUSTAINING
    sustain_start: float = 0.0
    sustain_hits: int = 0
    sustain_total: int = 0
    window_start: float = 0.0
    window_hits: int = 0
    window_total: int = 0
    retests: int = 0


class VibrationTestCoordinator:
    """Schedule one shared test pulse and score each eligible pair afterward."""

    def __init__(self, config: Optional[VibrationTestConfig] = None):
        """Create an empty coordinator with the supplied or default thresholds."""
        self.cfg = config or VibrationTestConfig()
        self._records: Dict[str, _Record] = {}
        self._last_fire_time: Optional[float] = None
        self.last_statuses: Dict[str, PairStatus] = {}
        self.test_failures = 0  # pairs that scattered on the pulse (rejected false positives)

    def drop_event(self, event_id: str) -> None:
        """Stop tracking an event that ended, confirmed, or was discarded."""
        self._records.pop(event_id, None)

    def active_event_ids(self) -> List[str]:
        """Return event IDs currently moving through verification."""
        return list(self._records)

    def update(self, now: float, evidence: Dict[str, bool]) -> VibrationTestResult:
        """Advance every event and request a shared pulse when candidates are ready.

        ``evidence`` maps event IDs to pair-box presence for the current frame.
        Events omitted from the mapping are removed. The return value tells the
        caller whether to fire now and which events passed their post-pulse window.
        """
        # Forget any event the caller stopped feeding (ended, or just-confirmed).
        for event_id in list(self._records):
            if event_id not in evidence:
                del self._records[event_id]

        newly_confirmed: List[str] = []
        ripe: List[str] = []

        for event_id, has_ev in evidence.items():
            rec = self._records.get(event_id)
            if rec is None:
                rec = _Record(phase=VerifyPhase.SUSTAINING, sustain_start=now)
                self._records[event_id] = rec

            if rec.phase == VerifyPhase.SUSTAINING:
                rec.sustain_total += 1
                if has_ev:
                    rec.sustain_hits += 1
                if now - rec.sustain_start >= self.cfg.sustain_seconds:
                    ratio = rec.sustain_hits / rec.sustain_total if rec.sustain_total else 0.0
                    if ratio >= self.cfg.sustain_fraction:
                        ripe.append(event_id)
                    else:
                        rec.sustain_start = now
                        rec.sustain_hits = 0
                        rec.sustain_total = 0

            elif rec.phase == VerifyPhase.TESTING:
                rec.window_total += 1
                if has_ev:
                    rec.window_hits += 1
                if now - rec.window_start >= self.cfg.window_seconds:
                    ratio = rec.window_hits / rec.window_total if rec.window_total else 0.0
                    if ratio >= self.cfg.fraction:
                        rec.phase = VerifyPhase.CONFIRMED
                        newly_confirmed.append(event_id)
                    else:
                        self.test_failures += 1
                        rec.retests += 1
                        if rec.retests >= self.cfg.max_retests:
                            rec.phase = VerifyPhase.REJECTED
                        else:
                            rec.phase = VerifyPhase.SUSTAINING
                            rec.sustain_start = now
                            rec.sustain_hits = 0
                            rec.sustain_total = 0

        fire_now = False
        if ripe and self._cooldown_elapsed(now):
            fire_now = True
            self._last_fire_time = now
            for event_id in ripe:
                rec = self._records[event_id]
                rec.phase = VerifyPhase.TESTING
                rec.window_start = now
                rec.window_hits = 0
                rec.window_total = 0

        self.last_statuses = self._snapshot(now)
        return VibrationTestResult(
            fire_now=fire_now,
            newly_confirmed=newly_confirmed,
            statuses=self.last_statuses,
        )

    def _cooldown_elapsed(self, now: float) -> bool:
        """Return whether enough time has passed since the previous shared pulse."""
        if self._last_fire_time is None:
            return True
        return (now - self._last_fire_time) >= self.cfg.cooldown_seconds

    def _snapshot(self, now: float) -> Dict[str, PairStatus]:
        """Build GUI-facing status records without exposing mutable counters."""
        out: Dict[str, PairStatus] = {}
        for event_id, rec in self._records.items():
            sustain_remaining = 0.0
            window_remaining = 0.0
            if rec.phase == VerifyPhase.SUSTAINING:
                sustain_remaining = max(0.0, self.cfg.sustain_seconds - (now - rec.sustain_start))
            elif rec.phase == VerifyPhase.TESTING:
                window_remaining = max(0.0, self.cfg.window_seconds - (now - rec.window_start))
            out[event_id] = PairStatus(
                event_id=event_id,
                phase=rec.phase,
                sustain_remaining=sustain_remaining,
                window_remaining=window_remaining,
                retests=rec.retests,
            )
        return out
