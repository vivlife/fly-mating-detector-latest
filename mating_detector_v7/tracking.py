"""Associate detections across frames and maintain tracker-level pair events.

This module tracks individual fly boxes and mating-pair boxes, predicts positions
through short gaps, assigns boxes without reusing a fly in two pairs, and carries
tracker event IDs from frame to frame. Its geometry scores answer an association
question: which current detection most likely continues which event?

The tracker does not decide that mating occurred. ``monitor.py`` owns confirmation,
end, validity, counting, and stimulus identity. A confirmed event also remains
active here until the monitor explicitly ends it.

``MotionAwareArenaTracker`` accepts externally tracked fly and pair-box IDs from
the detector. ``SharedArenaMatingTracker`` contains the internal association
implementation used underneath it.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import config


Point = Tuple[float, float]
BBox = Tuple[float, float, float, float]


def dist(a: Point, b: Point) -> float:
    """Return Euclidean distance between two image points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a numeric score to an inclusive range."""
    return max(low, min(high, value))


def bbox_center(bbox: BBox) -> Point:
    """Return the center point of an ``(x1, y1, x2, y2)`` box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_area(bbox: BBox) -> float:
    """Return non-negative area for an ``(x1, y1, x2, y2)`` box."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Return intersection over union for two boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    union = bbox_area(a) + bbox_area(b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def edge_distance(a: BBox, b: BBox) -> float:
    """Return the shortest distance between the edges of two boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    if ax2 < bx1:
        dx = bx1 - ax2
    elif bx2 < ax1:
        dx = ax1 - bx2
    else:
        dx = 0.0

    if ay2 < by1:
        dy = by1 - ay2
    elif by2 < ay1:
        dy = ay1 - by2
    else:
        dy = 0.0

    return math.hypot(dx, dy)


def midpoint(a: Point, b: Point) -> Point:
    """Return the midpoint between two image points."""
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


class EventState(str, Enum):
    """Tracker-level lifecycle; the monitor controls state transitions."""

    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    ENDED = "ended"


@dataclass(frozen=True)
class Detection:
    """Immutable box used by the internal association tracker."""

    bbox: BBox
    confidence: float
    sex: Optional[str] = None

    @property
    def center(self) -> Point:
        """Return the box center."""
        return bbox_center(self.bbox)

    @property
    def area(self) -> float:
        """Return the box area."""
        return bbox_area(self.bbox)

    @classmethod
    def from_dict(cls, item: Dict) -> "Detection":
        """Build a detection from cached JSON fields."""
        return cls(
            bbox=tuple(float(x) for x in item["bbox"]),
            confidence=float(item.get("confidence", item.get("conf", 1.0))),
            sex=item.get("sex"),
        )


@dataclass
class SharedArenaConfig:
    """Pixel-scaled thresholds used by fly, pair-box, and event association."""

    fly_length_px: float = 32.0

    min_fly_confidence: float = 0.35
    min_blob_confidence: float = 0.35

    fly_track_match_distance_fl: float = 2.0
    blob_track_match_distance_fl: float = 3.0
    max_fly_missed_frames: int = 45
    max_blob_missed_frames: int = 20

    candidate_pair_edge_distance_fl: float = 0.75
    exit_pair_edge_distance_fl: float = 1.25
    blob_midpoint_distance_fl: float = 2.0
    event_continuity_distance_fl: float = 3.0

    min_pair_score: float = 0.42
    confirm_score: float = 0.58
    confirm_fusion_score: float = 0.50
    confirm_collapse_score: float = 0.50
    candidate_confirm_frames: int = 15
    candidate_confirm_required_frames: int = 12
    exit_confirm_frames: int = 8
    event_missing_grace_frames: int = 18

    # A true mating mount should produce one blob closer to two flies than one fly.
    # This prevents brief courtship/contact from being confirmed as copulation.
    fusion_ratio_min: float = 1.35
    fusion_ratio_full: float = 1.90
    center_collapse_ratio_max: float = 1.00
    center_collapse_ratio_full: float = 0.55

    sex_compatibility_bonus: float = 0.08
    same_sex_penalty: float = 0.10
    continuity_bonus: float = 0.28
    crowding_penalty: float = 0.18
    crowding_radius_fl: float = 1.5
    onset_disagreement_use_sustained_frames: int = 90

    exact_assignment_candidate_limit: int = 26

    @property
    def fly_match_px(self) -> float:
        """Return the fly-track matching radius in pixels."""
        return self.fly_track_match_distance_fl * self.fly_length_px

    @property
    def blob_match_px(self) -> float:
        """Return the pair-box matching radius in pixels."""
        return self.blob_track_match_distance_fl * self.fly_length_px


@dataclass
class FlyTrack:
    """One fly box carried across frames with velocity-based coasting."""

    track_id: str
    bbox: BBox
    center: Point
    confidence: float
    sex: Optional[str] = None
    velocity: Point = (0.0, 0.0)
    age_frames: int = 1
    missed_frames: int = 0
    active_event_id: Optional[str] = None
    last_frame_index: int = 0

    @property
    def visible(self) -> bool:
        """Return whether the fly was detected on the current frame."""
        return self.missed_frames == 0

    @property
    def area(self) -> float:
        """Return the most recent fly-box area."""
        return bbox_area(self.bbox)

    def predicted_center(self) -> Point:
        """Predict the next center using the smoothed one-frame velocity."""
        return (self.center[0] + self.velocity[0], self.center[1] + self.velocity[1])

    def update(self, det: Detection, frame_index: int, velocity_smoothing: float = 0.55) -> None:
        """Update geometry, confidence, sex, velocity, and age from a match."""
        new_center = det.center
        vx = velocity_smoothing * (new_center[0] - self.center[0]) + (1.0 - velocity_smoothing) * self.velocity[0]
        vy = velocity_smoothing * (new_center[1] - self.center[1]) + (1.0 - velocity_smoothing) * self.velocity[1]
        self.bbox = det.bbox
        self.center = new_center
        self.confidence = det.confidence
        if det.sex:
            self.sex = det.sex
        self.velocity = (vx, vy)
        self.age_frames += 1
        self.missed_frames = 0
        self.last_frame_index = frame_index

    def mark_missed(self) -> None:
        """Coast the track one predicted frame and increment its miss count."""
        self.center = self.predicted_center()
        self.missed_frames += 1
        self.age_frames += 1


@dataclass
class PairBoxTrack:
    """One mating-pair box carried across frames through short detector gaps."""

    track_id: str
    bbox: BBox
    center: Point
    confidence: float
    velocity: Point = (0.0, 0.0)
    age_frames: int = 1
    missed_frames: int = 0
    last_frame_index: int = 0

    @property
    def visible(self) -> bool:
        """Return whether the pair box was detected on the current frame."""
        return self.missed_frames == 0

    @property
    def area(self) -> float:
        """Return the most recent pair-box area."""
        return bbox_area(self.bbox)

    def predicted_center(self) -> Point:
        """Predict the next center using the smoothed one-frame velocity."""
        return (self.center[0] + self.velocity[0], self.center[1] + self.velocity[1])

    def update(self, det: Detection, frame_index: int, velocity_smoothing: float = 0.55) -> None:
        """Update pair-box geometry, confidence, velocity, and age from a match."""
        new_center = det.center
        vx = velocity_smoothing * (new_center[0] - self.center[0]) + (1.0 - velocity_smoothing) * self.velocity[0]
        vy = velocity_smoothing * (new_center[1] - self.center[1]) + (1.0 - velocity_smoothing) * self.velocity[1]
        self.bbox = det.bbox
        self.center = new_center
        self.confidence = det.confidence
        self.velocity = (vx, vy)
        self.age_frames += 1
        self.missed_frames = 0
        self.last_frame_index = frame_index

    def mark_missed(self) -> None:
        """Coast the pair-box track one frame and increment its miss count."""
        self.center = self.predicted_center()
        self.missed_frames += 1
        self.age_frames += 1


class PairBoxTracker:
    """Assign persistent IDs to pair boxes when the model does not provide them."""

    def __init__(self, fly_length_px, match_distance_fl=2.5, coast_frames=120,
                 velocity_smoothing=0.55):
        """Set the pixel matching radius, coasting limit, and velocity smoothing."""
        self.fly_length_px = float(fly_length_px)
        self.match_px = float(match_distance_fl) * float(fly_length_px)
        self.coast_frames = int(coast_frames)
        self.velocity_smoothing = float(velocity_smoothing)
        self._tracks = {}
        self._next_id = 0

    def assign(self, detections, frame_index):
        """Give each detection a stable, motion-following track id (set in place) and return them.

        Matches this frame's boxes to existing tracks by nearest velocity-predicted centre within
        the reach, greedily by distance; updates matched tracks, opens a new track for an unmatched
        box, and coasts an unmatched track (predicting forward) until it exceeds the coast limit.
        """
        predicted = {tid: t.predicted_center() for tid, t in self._tracks.items()}
        pairings = []
        for di, det in enumerate(detections):
            for tid, pc in predicted.items():
                d = math.hypot(det.center[0] - pc[0], det.center[1] - pc[1])
                if d <= self.match_px:
                    pairings.append((d, di, tid))
        pairings.sort(key=lambda p: p[0])
        det_to_track = {}
        used_dets, used_tracks = set(), set()
        for _d, di, tid in pairings:
            if di in used_dets or tid in used_tracks:
                continue
            used_dets.add(di)
            used_tracks.add(tid)
            det_to_track[di] = tid
        for di, det in enumerate(detections):
            tid = det_to_track.get(di)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = PairBoxTrack(
                    track_id=tid, bbox=tuple(det.bbox), center=tuple(det.center),
                    confidence=det.confidence, last_frame_index=frame_index)
            else:
                self._tracks[tid].update(det, frame_index, self.velocity_smoothing)
            used_tracks.add(tid)
            det.track_id = tid
        for tid, track in self._tracks.items():
            if tid not in used_tracks:
                track.mark_missed()
        self._tracks = {tid: t for tid, t in self._tracks.items()
                        if t.missed_frames <= self.coast_frames}
        return detections


@dataclass
class PairCandidate:
    """Proposed association between two fly tracks and an optional pair box."""

    fly_a_id: str
    fly_b_id: str
    score: float
    centroid: Point
    blob_id: Optional[str] = None
    event_id: Optional[str] = None
    ambiguous: bool = False
    reasons: Dict[str, float] = field(default_factory=dict)

    @property
    def fly_key(self) -> Tuple[str, str]:
        """Return a stable, order-independent pair of fly IDs."""
        return tuple(sorted((self.fly_a_id, self.fly_b_id)))


@dataclass
class PairMatingEvent:
    """Tracker event that may later map to one application-level mating."""

    event_id: str
    fly_a_id: str
    fly_b_id: str
    state: EventState
    start_frame: int
    start_timestamp: Optional[float]
    blob_id: Optional[str] = None
    confirmed_start_frame: Optional[int] = None
    confirm_frame: Optional[int] = None
    end_frame: Optional[int] = None
    end_timestamp: Optional[float] = None
    candidate_frames: int = 0
    fusion_consecutive_frames: int = 0
    copulation_consecutive_frames: int = 0
    copulation_run_start_frame: Optional[int] = None
    longest_copulation_run_start_frame: Optional[int] = None
    longest_copulation_run_length: int = 0
    exit_frames: int = 0
    missing_frames: int = 0
    last_centroid: Optional[Point] = None
    centroid_history: List[Tuple[int, Point]] = field(default_factory=list)
    score_history: List[Tuple[int, float]] = field(default_factory=list)
    fusion_history: List[Tuple[int, float]] = field(default_factory=list)
    copulation_evidence_window: deque = field(default_factory=deque)
    ambiguity_flags: List[Tuple[int, str]] = field(default_factory=list)
    stimulus_lock_until: float = 0.0

    @property
    def participant_key(self) -> Tuple[str, str]:
        """Return the event's fly IDs in stable order."""
        return tuple(sorted((self.fly_a_id, self.fly_b_id)))

    def update_from_candidate(self, frame_index: int, timestamp: Optional[float],
                              candidate: PairCandidate, cfg: SharedArenaConfig) -> None:
        """Append association evidence without confirming the event."""
        self.blob_id = candidate.blob_id
        self.last_centroid = candidate.centroid
        self.centroid_history.append((frame_index, candidate.centroid))
        self.score_history.append((frame_index, candidate.score))
        fusion_score = candidate.reasons.get("fusion", 0.0)
        collapse_score = candidate.reasons.get("collapse", 0.0)
        self.fusion_history.append((frame_index, fusion_score))
        if fusion_score >= cfg.confirm_fusion_score:
            self.fusion_consecutive_frames += 1
        else:
            self.fusion_consecutive_frames = 0
        has_copulation_evidence = (
            fusion_score >= cfg.confirm_fusion_score
            and collapse_score >= cfg.confirm_collapse_score
        )
        self.copulation_evidence_window.append((frame_index, has_copulation_evidence))
        while len(self.copulation_evidence_window) > cfg.candidate_confirm_frames:
            self.copulation_evidence_window.popleft()

        if has_copulation_evidence:
            if self.copulation_consecutive_frames == 0:
                self.copulation_run_start_frame = frame_index
            self.copulation_consecutive_frames += 1
            if self.copulation_consecutive_frames > self.longest_copulation_run_length:
                self.longest_copulation_run_length = self.copulation_consecutive_frames
                self.longest_copulation_run_start_frame = self.copulation_run_start_frame
        else:
            self.copulation_consecutive_frames = 0
            self.copulation_run_start_frame = None
        self.missing_frames = 0
        self.exit_frames = 0
        self.candidate_frames += 1
        if candidate.ambiguous:
            self.ambiguity_flags.append((frame_index, "crowded_or_conflicted"))

        # Tracking maintains identity and onset evidence. Only the monitor's
        # persistence gate may promote this candidate to a confirmed mating.

    def mark_ended(self, frame_index: int, timestamp: Optional[float]) -> None:
        """Mark the tracker event ended at the supplied frame and session time."""
        self.state = EventState.ENDED
        self.end_frame = frame_index
        self.end_timestamp = timestamp


@dataclass
class FrameResult:
    """Selected candidates and event collections after one tracker update."""
    frame_index: int
    selected_candidates: List[PairCandidate]
    active_events: List[PairMatingEvent]
    completed_events: List[PairMatingEvent]


class SharedArenaMatingTracker:
    """Associate untracked fly and pair-box detections into ongoing events."""

    def __init__(self, config: Optional[SharedArenaConfig] = None):
        """Create empty tracks and event stores using the supplied thresholds."""
        self.cfg = config or SharedArenaConfig()
        self.fly_tracks: Dict[str, FlyTrack] = {}
        self.blob_tracks: Dict[str, BlobTrack] = {}
        self.active_events: Dict[str, PairMatingEvent] = {}
        self.completed_events: List[PairMatingEvent] = []
        self._next_fly_id = 1
        self._next_blob_id = 1
        self._next_event_id = 1

    def update(self, frame_index: int, fly_detections: Sequence[Detection],
               mating_blob_detections: Sequence[Detection],
               timestamp: Optional[float] = None) -> FrameResult:
        """Associate one frame and return selected candidates and event snapshots."""
        flies = [d for d in fly_detections if d.confidence >= self.cfg.min_fly_confidence]
        blobs = [d for d in mating_blob_detections if d.confidence >= self.cfg.min_blob_confidence]

        self._update_fly_tracks(flies, frame_index)
        self._update_blob_tracks(blobs, frame_index)

        for track in self.fly_tracks.values():
            track.active_event_id = None

        candidates = self._generate_candidates()
        selected = self._select_non_conflicting_candidates(candidates)
        selected_by_event = {candidate.event_id: candidate for candidate in selected if candidate.event_id}

        selected_new = [candidate for candidate in selected if candidate.event_id is None]
        for candidate in selected_new:
            owner = self._reacquire_owner(candidate, selected_by_event, timestamp)
            if owner is not None:
                # same mount, box reappeared past continuity reach: re-acquire onto the existing
                # event (adopt the new member ids) rather than mint a duplicate
                owner.fly_a_id, owner.fly_b_id = candidate.fly_a_id, candidate.fly_b_id
                candidate.event_id = owner.event_id
                selected_by_event[owner.event_id] = candidate
                continue
            event = self._create_event(candidate, frame_index, timestamp)
            candidate.event_id = event.event_id
            selected_by_event[event.event_id] = candidate

        active_before_update = list(self.active_events.values())
        for event in active_before_update:
            candidate = selected_by_event.get(event.event_id)
            if candidate is not None:
                event.update_from_candidate(frame_index, timestamp, candidate, self.cfg)
            else:
                self._update_unselected_event(event, frame_index, timestamp)

        self._drop_ended_events()

        for event in self.active_events.values():
            if event.fly_a_id in self.fly_tracks:
                self.fly_tracks[event.fly_a_id].active_event_id = event.event_id
            if event.fly_b_id in self.fly_tracks:
                self.fly_tracks[event.fly_b_id].active_event_id = event.event_id

        return FrameResult(
            frame_index=frame_index,
            selected_candidates=selected,
            active_events=list(self.active_events.values()),
            completed_events=list(self.completed_events),
        )

    def _update_fly_tracks(self, detections: Sequence[Detection], frame_index: int) -> None:
        """Match fly detections, coast misses, create tracks, and remove stale tracks."""
        assignments, unmatched_track_ids, unmatched_detection_indices = self._match_tracks(
            self.fly_tracks, detections, self.cfg.fly_match_px
        )

        for track_id, det_index in assignments:
            self.fly_tracks[track_id].update(detections[det_index], frame_index)

        for track_id in unmatched_track_ids:
            self.fly_tracks[track_id].mark_missed()

        for det_index in unmatched_detection_indices:
            det = detections[det_index]
            track_id = f"fly_{self._next_fly_id:03d}"
            self._next_fly_id += 1
            self.fly_tracks[track_id] = FlyTrack(
                track_id=track_id,
                bbox=det.bbox,
                center=det.center,
                confidence=det.confidence,
                sex=det.sex,
                last_frame_index=frame_index,
            )

        self.fly_tracks = {
            track_id: track
            for track_id, track in self.fly_tracks.items()
            if (
                track.missed_frames <= self.cfg.max_fly_missed_frames
                or self._track_in_active_event(track_id)
            )
        }

    def _update_blob_tracks(self, detections: Sequence[Detection], frame_index: int) -> None:
        """Match pair boxes, coast misses, create tracks, and remove stale tracks."""
        assignments, unmatched_track_ids, unmatched_detection_indices = self._match_tracks(
            self.blob_tracks, detections, self.cfg.blob_match_px
        )

        for track_id, det_index in assignments:
            self.blob_tracks[track_id].update(detections[det_index], frame_index)

        for track_id in unmatched_track_ids:
            self.blob_tracks[track_id].mark_missed()

        for det_index in unmatched_detection_indices:
            det = detections[det_index]
            track_id = f"blob_{self._next_blob_id:03d}"
            self._next_blob_id += 1
            self.blob_tracks[track_id] = BlobTrack(
                track_id=track_id,
                bbox=det.bbox,
                center=det.center,
                confidence=det.confidence,
                last_frame_index=frame_index,
            )

        self.blob_tracks = {
            track_id: track
            for track_id, track in self.blob_tracks.items()
            if track.missed_frames <= self.cfg.max_blob_missed_frames
        }

    @staticmethod
    def _match_tracks(tracks: Dict[str, object], detections: Sequence[Detection],
                      max_distance_px: float) -> Tuple[List[Tuple[str, int]], List[str], List[int]]:
        """Greedily match detections to predicted centers within a pixel radius."""
        edges: List[Tuple[float, str, int]] = []
        for track_id, track in tracks.items():
            for det_index, det in enumerate(detections):
                center = track.predicted_center()
                d = dist(center, det.center)
                if d <= max_distance_px:
                    edges.append((d, track_id, det_index))

        edges.sort(key=lambda item: item[0])
        used_tracks = set()
        used_detections = set()
        assignments: List[Tuple[str, int]] = []
        for _, track_id, det_index in edges:
            if track_id in used_tracks or det_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(det_index)
            assignments.append((track_id, det_index))

        unmatched_track_ids = [track_id for track_id in tracks if track_id not in used_tracks]
        unmatched_detection_indices = [
            det_index for det_index in range(len(detections)) if det_index not in used_detections
        ]
        return assignments, unmatched_track_ids, unmatched_detection_indices

    def _generate_candidates(self) -> List[PairCandidate]:
        """Build continuity candidates first, then nonconflicting new fly pairs."""
        candidates: List[PairCandidate] = []

        for event in self.active_events.values():
            candidate = self._continuity_candidate_for_event(event)
            if candidate is not None and candidate.score >= self.cfg.min_pair_score:
                candidates.append(candidate)

        visible_fly_ids = [
            track_id for track_id, track in self.fly_tracks.items()
            if track.visible and track.active_event_id is None
        ]

        active_blob_ids = {
            event.blob_id
            for event in self.active_events.values()
            if event.blob_id is not None and event.state != EventState.ENDED
        }

        for i, fly_a_id in enumerate(visible_fly_ids):
            for fly_b_id in visible_fly_ids[i + 1:]:
                if self._active_event_for_pair(fly_a_id, fly_b_id) is not None:
                    continue
                candidate = self._new_pair_candidate(fly_a_id, fly_b_id)
                if candidate is not None and candidate.score >= self.cfg.min_pair_score:
                    if candidate.blob_id in active_blob_ids:
                        continue
                    if self._near_active_event(candidate.centroid):
                        continue
                    candidates.append(candidate)

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates

    def _continuity_candidate_for_event(self, event: PairMatingEvent) -> Optional[PairCandidate]:
        """Propose the best continuation of an existing tracker event."""
        fly_a = self.fly_tracks.get(event.fly_a_id)
        fly_b = self.fly_tracks.get(event.fly_b_id)
        if fly_a is None or fly_b is None:
            return None

        if fly_a.visible and fly_b.visible:
            base = self._score_pair(fly_a, fly_b, continuity_event=event)
            if base is not None:
                base.event_id = event.event_id
                base.score = clamp(base.score + self.cfg.continuity_bonus, 0.0, 1.0)
                return base

        expected = event.last_centroid or midpoint(fly_a.predicted_center(), fly_b.predicted_center())
        blob = self._nearest_visible_blob(expected, self.cfg.event_continuity_distance_fl * self.cfg.fly_length_px)
        if blob is None:
            return None

        d = dist(expected, blob.center)
        closeness = 1.0 - d / (self.cfg.event_continuity_distance_fl * self.cfg.fly_length_px)
        score = clamp(0.45 * blob.confidence + 0.25 * closeness + self.cfg.continuity_bonus)
        return PairCandidate(
            fly_a_id=event.fly_a_id,
            fly_b_id=event.fly_b_id,
            blob_id=blob.track_id,
            event_id=event.event_id,
            score=score,
            centroid=blob.center,
            ambiguous=False,
            reasons={
                "blob_conf": blob.confidence,
                "continuity": self.cfg.continuity_bonus,
                "fusion": 1.0,
                "collapse": 1.0,
            },
        )

    def _new_pair_candidate(self, fly_a_id: str, fly_b_id: str) -> Optional[PairCandidate]:
        """Score a visible fly pair that is not already owned by an event."""
        fly_a = self.fly_tracks[fly_a_id]
        fly_b = self.fly_tracks[fly_b_id]
        return self._score_pair(fly_a, fly_b, continuity_event=None)

    def _score_pair(self, fly_a: FlyTrack, fly_b: FlyTrack,
                    continuity_event: Optional[PairMatingEvent]) -> Optional[PairCandidate]:
        """Score spatial association; this score cannot confirm mating."""
        edge = edge_distance(fly_a.bbox, fly_b.bbox)
        max_edge = self.cfg.candidate_pair_edge_distance_fl * self.cfg.fly_length_px
        proximity_score = clamp(1.0 - edge / max_edge) if max_edge > 0 else 0.0

        pair_midpoint = midpoint(fly_a.center, fly_b.center)
        best_blob = self._nearest_visible_blob(pair_midpoint, self.cfg.blob_midpoint_distance_fl * self.cfg.fly_length_px)

        blob_score = 0.0
        blob_id = None
        centroid = pair_midpoint
        area_score = 0.0
        fusion_score = 0.0
        center_distance = dist(fly_a.center, fly_b.center)
        center_ratio = center_distance / self.cfg.fly_length_px if self.cfg.fly_length_px > 0 else 999.0
        collapse_score = clamp(
            (self.cfg.center_collapse_ratio_max - center_ratio)
            / (self.cfg.center_collapse_ratio_max - self.cfg.center_collapse_ratio_full)
        )
        if best_blob is not None:
            blob_id = best_blob.track_id
            centroid = best_blob.center
            d = dist(pair_midpoint, best_blob.center)
            midpoint_score = clamp(1.0 - d / (self.cfg.blob_midpoint_distance_fl * self.cfg.fly_length_px))
            expected_area = max(1.0, self._expected_pair_area())
            area_score = clamp(1.0 - abs(best_blob.area - expected_area) / (expected_area * 1.5))
            pair_mean_area = max(1.0, (fly_a.area + fly_b.area) / 2.0)
            fusion_ratio = best_blob.area / pair_mean_area
            fusion_score = clamp(
                (fusion_ratio - self.cfg.fusion_ratio_min)
                / (self.cfg.fusion_ratio_full - self.cfg.fusion_ratio_min)
            )
            blob_score = clamp(0.65 * best_blob.confidence + 0.25 * midpoint_score + 0.10 * area_score)

        sex_score = self._sex_score(fly_a, fly_b)
        crowding = self._crowding_score(centroid, exclude={fly_a.track_id, fly_b.track_id})
        ambiguous = crowding > 0.0

        score = (
            0.36 * proximity_score
            + 0.26 * blob_score
            + 0.28 * fusion_score
            + sex_score
            - crowding
        )

        if continuity_event is not None:
            score += self.cfg.continuity_bonus

        if proximity_score <= 0.0 and blob_score <= 0.0:
            return None

        return PairCandidate(
            fly_a_id=fly_a.track_id,
            fly_b_id=fly_b.track_id,
            blob_id=blob_id,
            score=clamp(score),
            centroid=centroid,
            ambiguous=ambiguous,
            reasons={
                "proximity": proximity_score,
                "blob": blob_score,
                "area": area_score,
                "fusion": fusion_score,
                "collapse": collapse_score,
                "sex": sex_score,
                "crowding_penalty": crowding,
            },
        )

    def _nearest_visible_blob(self, point: Point, max_distance_px: float) -> Optional[BlobTrack]:
        """Return the nearest visible pair-box track inside the supplied radius."""
        visible_blobs = [blob for blob in self.blob_tracks.values() if blob.visible]
        if not visible_blobs:
            return None
        best = min(visible_blobs, key=lambda blob: dist(point, blob.center))
        if dist(point, best.center) <= max_distance_px:
            return best
        return None

    def _expected_pair_area(self) -> float:
        """Estimate a two-fly box area from the median visible fly area."""
        visible_areas = [track.area for track in self.fly_tracks.values() if track.visible and track.area > 0]
        if visible_areas:
            visible_areas.sort()
            median_area = visible_areas[len(visible_areas) // 2]
            return 2.0 * median_area
        return 2.0 * self.cfg.fly_length_px * self.cfg.fly_length_px * 0.5

    def _sex_score(self, fly_a: FlyTrack, fly_b: FlyTrack) -> float:
        """Return the configured sex compatibility bonus or same-sex penalty."""
        if not fly_a.sex or not fly_b.sex:
            return 0.0
        if fly_a.sex == fly_b.sex:
            return -self.cfg.same_sex_penalty
        return self.cfg.sex_compatibility_bonus

    def _crowding_score(self, center: Point, exclude: set) -> float:
        """Penalize a candidate when additional visible flies are nearby."""
        radius = self.cfg.crowding_radius_fl * self.cfg.fly_length_px
        nearby = 0
        for track in self.fly_tracks.values():
            if track.track_id in exclude or not track.visible:
                continue
            if dist(center, track.center) <= radius:
                nearby += 1
        if nearby == 0:
            return 0.0
        return min(self.cfg.crowding_penalty, nearby * self.cfg.crowding_penalty)

    def _select_non_conflicting_candidates(self, candidates: Sequence[PairCandidate]) -> List[PairCandidate]:
        """Choose the highest total score without reusing flies or pair boxes."""
        candidates = [candidate for candidate in candidates if candidate.score >= self.cfg.min_pair_score]
        if len(candidates) > self.cfg.exact_assignment_candidate_limit:
            return self._greedy_select(candidates)

        ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
        suffix_scores = [0.0] * (len(ordered) + 1)
        for i in range(len(ordered) - 1, -1, -1):
            suffix_scores[i] = suffix_scores[i + 1] + ordered[i].score

        best_score = -1.0
        best_selection: List[PairCandidate] = []

        def dfs(index: int, used_flies: set, used_blobs: set,
                current_score: float, current_selection: List[PairCandidate]) -> None:
            """Search the small candidate set with a suffix-score upper bound."""
            nonlocal best_score, best_selection
            if current_score + suffix_scores[index] <= best_score:
                return
            if index == len(ordered):
                if current_score > best_score:
                    best_score = current_score
                    best_selection = list(current_selection)
                return

            candidate = ordered[index]
            fly_a, fly_b = candidate.fly_key
            blob_conflict = candidate.blob_id is not None and candidate.blob_id in used_blobs
            if fly_a not in used_flies and fly_b not in used_flies and not blob_conflict:
                used_flies.update((fly_a, fly_b))
                if candidate.blob_id is not None:
                    used_blobs.add(candidate.blob_id)
                current_selection.append(candidate)
                dfs(index + 1, used_flies, used_blobs, current_score + candidate.score, current_selection)
                current_selection.pop()
                used_flies.remove(fly_a)
                used_flies.remove(fly_b)
                if candidate.blob_id is not None:
                    used_blobs.remove(candidate.blob_id)

            dfs(index + 1, used_flies, used_blobs, current_score, current_selection)

        dfs(0, set(), set(), 0.0, [])
        return best_selection

    @staticmethod
    def _greedy_select(candidates: Sequence[PairCandidate]) -> List[PairCandidate]:
        """Select nonconflicting candidates greedily for unusually large sets."""
        selected: List[PairCandidate] = []
        used_flies = set()
        used_blobs = set()
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            fly_a, fly_b = candidate.fly_key
            if fly_a in used_flies or fly_b in used_flies:
                continue
            if candidate.blob_id is not None and candidate.blob_id in used_blobs:
                continue
            selected.append(candidate)
            used_flies.update((fly_a, fly_b))
            if candidate.blob_id is not None:
                used_blobs.add(candidate.blob_id)
        return selected

    def _reacquire_owner(self, candidate: PairCandidate, claimed: Dict[str, PairCandidate],
                         timestamp: Optional[float] = None) -> Optional[PairMatingEvent]:
        """Return an active event that may safely reclaim an unclaimed candidate box."""
        normal_reach_fl = (
            config.PAIR_ONLY_ACTIVE_REACQUIRE_FL
            if config.PAIR_ONLY else config.SAME_MATING_REACQUIRE_FL
        )
        best, best_dist = None, None
        for event in self.active_events.values():
            if event.event_id in claimed or event.state == EventState.ENDED or event.last_centroid is None:
                continue
            reach_fl = normal_reach_fl
            if (timestamp is not None and timestamp < event.stimulus_lock_until
                    and config.POST_STIMULUS_REACQUIRE_FL > 0.0):
                reach_fl = max(reach_fl, config.POST_STIMULUS_REACQUIRE_FL)
            reach = reach_fl * self.cfg.fly_length_px
            d = dist(event.last_centroid, candidate.centroid)
            if d <= reach and (best_dist is None or d <= best_dist):
                best, best_dist = event, d
        return best

    def _create_event(self, candidate: PairCandidate, frame_index: int,
                      timestamp: Optional[float]) -> PairMatingEvent:
        """Create a candidate tracker event and register its first evidence frame."""
        event_id = f"event_{self._next_event_id:03d}"
        self._next_event_id += 1
        event = PairMatingEvent(
            event_id=event_id,
            fly_a_id=candidate.fly_a_id,
            fly_b_id=candidate.fly_b_id,
            blob_id=candidate.blob_id,
            state=EventState.CANDIDATE,
            start_frame=frame_index,
            start_timestamp=timestamp,
            candidate_frames=0,
            last_centroid=candidate.centroid,
        )
        event.update_from_candidate(frame_index, timestamp, candidate, self.cfg)
        self.active_events[event_id] = event
        return event

    def _update_unselected_event(self, event: PairMatingEvent, frame_index: int,
                                 timestamp: Optional[float]) -> None:
        """Age an unmatched candidate and end only unconfirmed stale events."""
        fly_a = self.fly_tracks.get(event.fly_a_id)
        fly_b = self.fly_tracks.get(event.fly_b_id)
        event.missing_frames += 1

        if fly_a is not None and fly_b is not None and fly_a.visible and fly_b.visible:
            if edge_distance(fly_a.bbox, fly_b.bbox) >= self.cfg.exit_pair_edge_distance_fl * self.cfg.fly_length_px:
                event.exit_frames += 1
            else:
                event.exit_frames = 0

        # Confirmed events are owned by the monitor's end and rejoin state machine.
        # The tracker may clean up only stale, unconfirmed candidates here.
        should_end = (
            event.exit_frames >= self.cfg.exit_confirm_frames
            or event.missing_frames >= self.cfg.event_missing_grace_frames
        ) and event.state != EventState.CONFIRMED
        if should_end:
            event.mark_ended(frame_index, timestamp)

    def _drop_ended_events(self) -> None:
        """Move tracker-ended events out of the active map."""
        for event_id, event in list(self.active_events.items()):
            if event.state == EventState.ENDED:
                self.completed_events.append(event)
                del self.active_events[event_id]

    def _active_event_for_pair(self, fly_a_id: str, fly_b_id: str) -> Optional[PairMatingEvent]:
        """Return an active event with the same order-independent fly IDs."""
        key = tuple(sorted((fly_a_id, fly_b_id)))
        for event in self.active_events.values():
            if event.participant_key == key:
                return event
        return None

    def _track_in_active_event(self, fly_id: str) -> bool:
        """Return whether a fly track belongs to any non-ended event."""
        for event in self.active_events.values():
            if event.state != EventState.ENDED and fly_id in (event.fly_a_id, event.fly_b_id):
                return True
        return False

    def _near_active_event(self, point: Point) -> bool:
        """Return whether a point falls inside an active event's continuity radius."""
        radius = self.cfg.event_continuity_distance_fl * self.cfg.fly_length_px
        for event in self.active_events.values():
            if event.state == EventState.ENDED or event.last_centroid is None:
                continue
            if dist(point, event.last_centroid) <= radius:
                return True
        return False

    def event_summaries(self) -> List[Dict]:
        """Serialize completed and active tracker events for diagnostics."""
        events = list(self.completed_events) + list(self.active_events.values())
        return [event_to_dict(event, self.cfg) for event in events]


def event_to_dict(event: PairMatingEvent, cfg: Optional[SharedArenaConfig] = None) -> Dict:
    """Serialize tracker evidence and choose its diagnostic onset frame."""
    scores = [score for _, score in event.score_history]
    fusions = [score for _, score in event.fusion_history]
    early_mating_start_frame = (
        event.confirmed_start_frame
        if event.confirmed_start_frame is not None
        else event.copulation_run_start_frame
        if event.copulation_run_start_frame is not None
        else event.confirm_frame
        if event.confirm_frame is not None
        else event.start_frame
    )
    sustained_mating_start_frame = event.longest_copulation_run_start_frame
    threshold = (
        cfg.onset_disagreement_use_sustained_frames
        if cfg is not None
        else SharedArenaConfig.onset_disagreement_use_sustained_frames
    )

    onset_source = "early_confirmed_evidence"
    mating_start_frame = early_mating_start_frame
    if sustained_mating_start_frame is not None:
        if early_mating_start_frame is None:
            mating_start_frame = sustained_mating_start_frame
            onset_source = "sustained_copulation_run"
        elif sustained_mating_start_frame - early_mating_start_frame >= threshold:
            mating_start_frame = sustained_mating_start_frame
            onset_source = "sustained_copulation_run"

    onset_disagreement_frames = None
    if early_mating_start_frame is not None and sustained_mating_start_frame is not None:
        onset_disagreement_frames = sustained_mating_start_frame - early_mating_start_frame

    return {
        "event_id": event.event_id,
        "state": event.state.value,
        "fly_a_id": event.fly_a_id,
        "fly_b_id": event.fly_b_id,
        "blob_id": event.blob_id,
        "candidate_start_frame": event.start_frame,
        "start_frame": mating_start_frame,
        "mating_start_frame": mating_start_frame,
        "early_mating_start_frame": early_mating_start_frame,
        "sustained_mating_start_frame": sustained_mating_start_frame,
        "onset_source": onset_source,
        "onset_disagreement_frames": onset_disagreement_frames,
        "confirm_frame": event.confirm_frame,
        "confirmed_start_frame": event.confirmed_start_frame,
        "copulation_run_start_frame": event.copulation_run_start_frame,
        "longest_copulation_run_start_frame": event.longest_copulation_run_start_frame,
        "longest_copulation_run_length": event.longest_copulation_run_length,
        "end_frame": event.end_frame,
        "mean_score": sum(scores) / len(scores) if scores else None,
        "mean_fusion_score": sum(fusions) / len(fusions) if fusions else None,
        "fusion_consecutive_frames": event.fusion_consecutive_frames,
        "copulation_consecutive_frames": event.copulation_consecutive_frames,
        "ambiguity_count": len(event.ambiguity_flags),
    }


# Compatibility alias retained for older callers and serialized diagnostics.
BlobTrack = PairBoxTrack


# Optional co-motion veto and known-fly-count prior for the two-model path.
# Both decisions use a time window; neither infers behavior from one frame.
def _l1_iou(a, b):
    """Return intersection over union for count-prior duplicate checks."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
             + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def comotion_ok(samples, fly_length, gap_apart_fl=2.5, vel_div_max=0.0,
                moving_floor_fl=0.02, min_samples=8):
    """Windowed separation veto. samples: list of dicts with keys a,b (centres) and
    va,vb (velocities). Returns (ok, stats); ok=False is a VETO. Innocent until proven
    guilty: veto ONLY when fresh data positively shows the pair apart -- gap past the
    mount range, or both flies moving and diverging. A close, jittery gap is a mount, not
    proof of independence. Too few samples => ok=True (never veto on absence of data)."""
    L = max(1.0, float(fly_length))
    n = len(samples)
    stats = {"n": n}
    if n < min_samples:
        stats["reason"] = "insufficient_samples"
        return True, stats
    gaps = []
    cosines = []
    for sample in samples:
        ax, ay = sample["a"]
        bx, by = sample["b"]
        gaps.append(math.hypot(ax - bx, ay - by) / L)
        vax, vay = sample["va"]
        vbx, vby = sample["vb"]
        if (math.hypot(vax, vay) / L > moving_floor_fl
                and math.hypot(vbx, vby) / L > moving_floor_fl):
            mag = math.hypot(vax, vay) * math.hypot(vbx, vby)
            if mag > 0:
                cosines.append((vax * vbx + vay * vby) / mag)
    mean_gap = sum(gaps) / len(gaps)
    std_gap = math.sqrt(sum((g - mean_gap) ** 2 for g in gaps) / len(gaps))
    vel_coh = (sum(cosines) / len(cosines)) if cosines else 1.0
    # proven apart: gap past the mount range, or both flies moving and diverging. gap
    # variance is NOT a veto term -- a small jittery gap is the signature of a mount.
    apart = mean_gap > gap_apart_fl or (bool(cosines) and vel_coh < vel_div_max)
    stats.update(mean_gap=mean_gap, std_gap=std_gap, vel_coh=vel_coh, apart=apart)
    return (not apart), stats


def _l1_coincident(t, k, fly_length, coincide_dist_fl, coincide_iou):
    """Return whether two fly tracks are likely duplicate views of one fly."""
    cd = math.hypot(t.center[0] - k.center[0], t.center[1] - k.center[1]) / max(1.0, fly_length)
    if cd <= coincide_dist_fl:
        return True
    return _l1_iou(t.bbox, k.bbox) >= coincide_iou


def apply_count_prior(tracks, num_flies, fly_length, coincide_dist_fl=0.35,
                      coincide_iou=0.60):
    """Cap fly tracks at the known count (upper bound only; never invents flies).
    Drops coincident duplicates first, then lowest-priority extras. Tracks in an
    active mating (active_event_id set) are never dropped."""
    if num_flies <= 0 or len(tracks) <= num_flies:
        return tracks
    items = list(tracks.values())

    def priority(t):
        """Keep mating members, older tracks, and higher-confidence tracks first."""
        return (1 if getattr(t, "active_event_id", None) else 0,
                getattr(t, "age_frames", 0), getattr(t, "confidence", 0.0))

    ordered = sorted(items, key=priority, reverse=True)
    chosen = []
    dropped = set()
    for t in ordered:
        protected = bool(getattr(t, "active_event_id", None))
        dup = any(_l1_coincident(t, k, fly_length, coincide_dist_fl, coincide_iou)
                  for k in chosen)
        if dup and not protected:
            dropped.add(t.track_id)
        else:
            chosen.append(t)
    survivors = [t for t in ordered if t.track_id not in dropped]
    if len(survivors) > num_flies:
        protected = [t for t in survivors if getattr(t, "active_event_id", None)]
        rest = [t for t in survivors if not getattr(t, "active_event_id", None)]
        budget = max(0, num_flies - len(protected))
        keep = {t.track_id for t in protected} | {t.track_id for t in rest[:budget]}
        survivors = [t for t in survivors if t.track_id in keep]
    return {t.track_id: t for t in survivors}


# bbox helpers the monitor uses for the observed-separation exit test
def _bbox_area(bbox) -> float:
    """Return non-negative box area for monitor separation helpers."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_overlap_smaller_fraction(a_bbox, b_bbox) -> float:
    """Return overlap area divided by the smaller box area."""
    ax1, ay1, ax2, ay2 = a_bbox
    bx1, by1, bx2, by2 = b_bbox
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(1.0, min(_bbox_area(a_bbox), _bbox_area(b_bbox)))


def _bbox_edge_distance(a_bbox, b_bbox) -> float:
    """Return the shortest distance between two box edges."""
    ax1, ay1, ax2, ay2 = a_bbox
    bx1, by1, bx2, by2 = b_bbox
    if ax2 < bx1:
        dx = bx1 - ax2
    elif bx2 < ax1:
        dx = ax1 - bx2
    else:
        dx = 0.0
    if ay2 < by1:
        dy = by1 - ay2
    elif by2 < ay1:
        dy = ay1 - by2
    else:
        dy = 0.0
    return math.hypot(dx, dy)


class MotionAwareArenaTracker(SharedArenaMatingTracker):
    """Use detector-provided IDs and add motion context to pair association.

    ``update_tracked`` accepts ``(track_id, Detection)`` items. The inherited
    event association then runs against those external fly and pair-box tracks.
    """

    def __init__(self, cfg=None, motion_weight=None,
                 motion_stationary_fl=None, motion_together_fl=None):
        """Set motion-score scales and initialize staged external detections."""
        super().__init__(cfg)
        self.motion_weight = config.MOTION_WEIGHT if motion_weight is None else float(motion_weight)
        self.motion_stationary_fl = max(1e-6, config.MOTION_STATIONARY_FL if motion_stationary_fl is None else float(motion_stationary_fl))
        self.motion_together_fl = max(1e-6, config.MOTION_TOGETHER_FL if motion_together_fl is None else float(motion_together_fl))
        self._staged_fly_items = None
        self._staged_blob_items = None

    def update_tracked(self, frame_index, fly_items, pairbox_items=None, timestamp=None,
                       blob_items=None):
        """Stage external IDs and run the inherited one-frame event update."""
        # ``blob_items`` remains an alias for older offline callers.
        if pairbox_items is None:
            pairbox_items = blob_items if blob_items is not None else []
        fly_items = [(k, d) for (k, d) in fly_items if d.confidence >= self.cfg.min_fly_confidence]
        pairbox_items = [(k, d) for (k, d) in pairbox_items if d.confidence >= self.cfg.min_blob_confidence]
        self._staged_fly_items = list(fly_items)
        self._staged_blob_items = list(pairbox_items)
        return super().update(
            frame_index=frame_index,
            fly_detections=[d for _, d in fly_items],
            mating_blob_detections=[d for _, d in pairbox_items],
            timestamp=timestamp,
        )

    def _update_fly_tracks(self, detections, frame_index):
        """Apply staged external fly tracks and enforce the known-fly upper bound."""
        if self._staged_fly_items is None:
            super()._update_fly_tracks(detections, frame_index)
        else:
            self.fly_tracks = self._apply_external_tracks(
                self.fly_tracks, self._staged_fly_items, frame_index,
                FlyTrack, self.cfg.max_fly_missed_frames, keep_alive_in_event=True)
            self._staged_fly_items = None
        # count prior C: a single fly split into two boxes is an extra track beyond the
        # known dish count -> drop it so it can never form a phantom pair. Upper bound
        # only; never invents flies; never drops a mating member.
        if config.NUM_FLIES > 0:
            self.fly_tracks = apply_count_prior(
                self.fly_tracks, config.NUM_FLIES, self.cfg.fly_length_px,
                config.COINCIDE_DIST_FL, config.COINCIDE_IOU)

    def _update_blob_tracks(self, detections, frame_index):
        """Apply staged external pair-box tracks or fall back to internal matching."""
        if self._staged_blob_items is None:
            return super()._update_blob_tracks(detections, frame_index)
        self.blob_tracks = self._apply_external_tracks(
            self.blob_tracks, self._staged_blob_items, frame_index,
            PairBoxTrack, self.cfg.max_blob_missed_frames, keep_alive_in_event=False)
        self._staged_blob_items = None

    def _apply_external_tracks(self, store, items, frame_index, track_cls, max_missed, keep_alive_in_event):
        """Update a track store from external IDs and coast omitted tracks."""
        by_key = {}
        for key, det in items:
            by_key[key] = det
        for key, det in by_key.items():
            track = store.get(key)
            if track is None:
                kwargs = dict(track_id=key, bbox=det.bbox, center=det.center,
                              confidence=det.confidence, last_frame_index=frame_index)
                if "sex" in getattr(track_cls, "__dataclass_fields__", {}):
                    kwargs["sex"] = det.sex
                store[key] = track_cls(**kwargs)
            else:
                track.update(det, frame_index)
        for key, track in store.items():
            if key not in by_key:
                track.mark_missed()
        kept = {}
        for key, track in store.items():
            if track.missed_frames <= max_missed or (keep_alive_in_event and self._track_in_active_event(key)):
                kept[key] = track
        return kept

    def _score_pair(self, fly_a, fly_b, continuity_event=None):
        """Add motion association and require a pair box for every new event."""
        candidate = super()._score_pair(fly_a, fly_b, continuity_event=continuity_event)
        if candidate is None:
            return None
        if self.motion_weight > 0.0:
            fly_length = max(1.0, self.cfg.fly_length_px)
            speed_a = math.hypot(fly_a.velocity[0], fly_a.velocity[1])
            speed_b = math.hypot(fly_b.velocity[0], fly_b.velocity[1])
            mean_speed_fl = (0.5 * (speed_a + speed_b)) / fly_length
            rel_speed_fl = math.hypot(fly_a.velocity[0] - fly_b.velocity[0],
                                      fly_a.velocity[1] - fly_b.velocity[1]) / fly_length
            stationary = clamp(1.0 - mean_speed_fl / self.motion_stationary_fl)
            together = clamp(1.0 - rel_speed_fl / self.motion_together_fl)
            motion_score = 0.5 * stationary + 0.5 * together
            candidate.reasons["motion"] = motion_score
            candidate.score = clamp(candidate.score + self.motion_weight * (motion_score - 0.5))

        # A new event requires direct pair-model evidence. Existing continuity
        # events remain eligible through a brief detector gap.
        if continuity_event is None and not candidate.blob_id:
            return None
        return candidate

    def _continuity_candidate_for_event(self, event):
        """Prefer a confirmed event's anchored pair box over fragile fly IDs."""
        # Confirmed events follow their pair-box anchor instead of fragile
        # individual-fly IDs. Unconfirmed candidates still use the normal score.
        if config.BLOB_ANCHOR_PRIORITY and event.state == EventState.CONFIRMED:
            blob = self._confirmed_anchor_blob(event)
            if blob is not None:
                return self._blob_lock_candidate(event, blob)
        return super()._continuity_candidate_for_event(event)

    def _confirmed_anchor_blob(self, event):
        """Return the visible anchored pair box or reacquire the nearest one."""
        if event.blob_id is not None:
            b = self.blob_tracks.get(event.blob_id)
            if b is not None and b.visible:
                return b
        expected = event.last_centroid
        if expected is None:
            fa = self.fly_tracks.get(event.fly_a_id)
            fb = self.fly_tracks.get(event.fly_b_id)
            if fa is not None and fb is not None:
                expected = midpoint(fa.predicted_center(), fb.predicted_center())
        if expected is None:
            return None
        return self._nearest_visible_blob(
            expected, self.cfg.event_continuity_distance_fl * self.cfg.fly_length_px)

    def _blob_lock_candidate(self, event, blob):
        """Build a high-continuity candidate from a confirmed event's pair box."""
        reach = self.cfg.event_continuity_distance_fl * self.cfg.fly_length_px
        expected = event.last_centroid or blob.center
        closeness = clamp(1.0 - dist(expected, blob.center) / reach) if reach > 0 else 1.0
        score = clamp(max(self.cfg.confirm_score,
                          0.45 * blob.confidence + 0.25 * closeness + self.cfg.continuity_bonus))
        return PairCandidate(
            fly_a_id=event.fly_a_id,
            fly_b_id=event.fly_b_id,
            blob_id=blob.track_id,
            event_id=event.event_id,
            score=score,
            centroid=blob.center,
            ambiguous=False,
            reasons={"blob_conf": blob.confidence, "continuity": self.cfg.continuity_bonus,
                     "fusion": 1.0, "collapse": 1.0, "blob_lock": 1.0},
        )
