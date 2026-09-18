"""Store experiment events and write video and spreadsheet artifacts.

``MatingEvent`` is the application-level record shared by the monitor, GUI,
summary JSON, and Excel export. It stores the retroactive onset, observed end,
stimulus decisions, movement bins, and lineage history for one biological mating.

``ExcelDataLogger`` writes the established workbook schema. Keep the sheet and
column names stable because downstream analysis expects them. ``VideoRecorder``
opens and verifies the output writer, optionally rotates numbered MP4 segments,
and reports failures that require the GUI to stop and preserve completed files.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from . import config as runtime_config
from .config import (
    CAMERA_FPS_DEFAULT,
    MOVEMENT_BIN_SECONDS,
    OUTPUT_SIZE,
    POST_PUNISHMENT_BIN_SECONDS,
    POST_PUNISHMENT_TRACKING_SECONDS,
)

logger = logging.getLogger(__name__)


@dataclass
class PostPunishmentMovement:
    """Tracks movement in 10-second bins after punishment delivery."""
    punishment_delivery_time: float  # Session time when punishment was delivered
    bin_movements_pixels: List[float] = field(default_factory=lambda: [0.0] * 6)  # 6 bins of 10s each
    bin_movements_mm: List[float] = field(default_factory=lambda: [0.0] * 6)
    bin_frame_counts: List[int] = field(default_factory=lambda: [0] * 6)  # Frames counted per bin
    tracking_complete: bool = False
    last_position: Optional[Tuple[int, int]] = None
    
    def get_current_bin(self, session_time: float) -> Optional[int]:
        """Get which bin (0-5) we're currently in, or None if tracking complete."""
        elapsed = session_time - self.punishment_delivery_time
        if elapsed < 0 or elapsed >= POST_PUNISHMENT_TRACKING_SECONDS:
            return None
        return int(elapsed // POST_PUNISHMENT_BIN_SECONDS)
    
    def add_movement(self, session_time: float, position: Tuple[int, int], pixels_per_mm: float):
        """Add movement to the appropriate bin."""
        bin_idx = self.get_current_bin(session_time)
        if bin_idx is None:
            self.tracking_complete = True
            return
        
        if self.last_position is not None:
            dx = position[0] - self.last_position[0]
            dy = position[1] - self.last_position[1]
            distance_px = math.sqrt(dx*dx + dy*dy)
            self.bin_movements_pixels[bin_idx] += distance_px
            if pixels_per_mm > 0:
                self.bin_movements_mm[bin_idx] += distance_px / pixels_per_mm
        
        self.bin_frame_counts[bin_idx] += 1
        self.last_position = position
    
    def get_bin_label(self, bin_idx: int) -> str:
        """Get label for a bin (e.g., '10-20s')."""
        start = bin_idx * POST_PUNISHMENT_BIN_SECONDS
        end = start + POST_PUNISHMENT_BIN_SECONDS
        return f"{start}-{end}s"


@dataclass
class ScheduledPunishment:
    """A punishment scheduled relative to a mating's start or finalized end."""
    time_into_mating_seconds: float  # When to deliver (seconds into mating)
    valid_mating_number: Optional[int] = None
    delivered: bool = False
    delivery_session_time: Optional[float] = None
    skipped_reason: Optional[str] = None
    post_movement: Optional[PostPunishmentMovement] = None
    stimulus_duration_seconds: Optional[float] = None
    hard_lock_until_session_time: Optional[float] = None
    schedule_basis: str = "mating_start"
    delay_after_end_seconds: Optional[float] = None
    due_session_time: Optional[float] = None
    pre_stimulus_duration_seconds: Optional[float] = None
    pre_stimulus_pair_evidence_fraction: Optional[float] = None
    live_pair_evidence_at_delivery: bool = False
    stimulated_duration_floor_qualified: bool = False


@dataclass
class MatingEvent:
    """A single mating event with all associated data."""
    event_id: int
    start_time_session: float  # Session time when mating started
    start_time_real: datetime  # Real timestamp of the mating onset
    confirmation_time_real: Optional[datetime] = None  # Wall-clock time the persistence gate confirmed it
    end_time_session: Optional[float] = None
    end_time_real: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    total_movement_pixels: float = 0.0
    total_movement_mm: float = 0.0
    scheduled_punishments: List[ScheduledPunishment] = field(default_factory=list)
    lineage_id: Optional[int] = None
    tracker_event_history: List[str] = field(default_factory=list)
    centroid_history: List[Tuple[float, Tuple[int, int]]] = field(default_factory=list)
    movement_bins: List[Dict] = field(default_factory=list)  # 5s bins: [{start_s, end_s, distance_mm, has_punishment}]
    # end-of-mating signal comparison (populated when END_ON_DIVERGENCE is enabled)
    end_method: str = ""  # box/divergence, or session_stop/clip_end when forcibly finalized
    divergence_end_time_session: Optional[float] = None  # when positive divergence fired
    box_end_time_session: Optional[float] = None          # when the box-based exit fired
    low_confidence_end: bool = False                      # True if ended by the timeout backstop
    below_min_duration: bool = False                      # True if filtered from the count (short false positive)
    pair_evidence_frames: int = 0                         # Confirmed-event frames observed by the pair model
    pair_evidence_present_frames: int = 0                 # Of those, frames with live pair evidence
    below_min_pair_evidence: bool = False                 # True if sparse pair evidence disqualifies the count
    transition_from_app_id: Optional[int] = None           # Prior app mating superseded at this onset
    transition_successor_app_id: Optional[int] = None      # New app mating that superseded this lineage


def pair_evidence_fraction(mating: MatingEvent) -> Optional[float]:
    """Return live pair evidence coverage for a confirmed event, if it was observed."""
    observed = max(0, int(getattr(mating, "pair_evidence_frames", 0) or 0))
    if observed == 0:
        return None
    present = max(0, int(getattr(mating, "pair_evidence_present_frames", 0) or 0))
    return min(1.0, present / observed)


def effective_min_valid_duration_seconds(
    mating: MatingEvent,
    min_duration_seconds: float,
    stimulated_min_duration_seconds: Optional[float] = None,
) -> float:
    """Return the duration floor that applies to one ended mating.

    Unstimulated matings use ``min_duration_seconds``. A during-mating relay
    delivery may use the shorter stimulated floor only when the delivery path
    recorded that the active event had enough pre-stimulus duration and pair
    evidence. Post-mating pulses never change the floor.
    """
    ordinary_floor = max(0.0, float(min_duration_seconds))
    if stimulated_min_duration_seconds is None:
        stimulated_min_duration_seconds = getattr(
            runtime_config,
            "STIMULATED_MIN_VALID_DURATION_SECONDS",
            ordinary_floor,
        )
    stimulated_floor = min(
        ordinary_floor,
        max(0.0, float(stimulated_min_duration_seconds)),
    )
    for punishment in getattr(mating, "scheduled_punishments", []) or []:
        if (
            getattr(punishment, "delivered", False)
            and getattr(punishment, "schedule_basis", "mating_start") == "mating_start"
            and getattr(punishment, "stimulated_duration_floor_qualified", False)
        ):
            return stimulated_floor
    return ordinary_floor


def mating_validity_failure(
    mating: MatingEvent,
    min_duration_seconds: float,
    min_pair_evidence_fraction: float = 0.0,
    end_time_session: Optional[float] = None,
) -> Optional[str]:
    """Return why an ended mating must not advance the valid mating count."""
    duration = getattr(mating, "duration_seconds", None)
    if duration is None and end_time_session is not None:
        start = getattr(mating, "start_time_session", None)
        if start is not None:
            duration = float(end_time_session) - float(start)
    duration_floor = effective_min_valid_duration_seconds(
        mating,
        min_duration_seconds,
    )
    if duration is None or duration < duration_floor:
        return "below_min_duration"

    if min_pair_evidence_fraction > 0.0:
        fraction = pair_evidence_fraction(mating)
        if fraction is None or fraction < min_pair_evidence_fraction:
            return "below_min_pair_evidence"
    return None


class MatingState(Enum):
    """GUI-facing names retained for workbook and status compatibility."""
    BASELINE = "baseline"
    MATING_CANDIDATE = "candidate"
    MATING_TESTING = "testing"      # After test punishment, verifying flies stay together
    MATING_CONFIRMED = "mating"
    MATING_ENDED = "ended"


class ExcelDataLogger:
    """Write the established experiment workbook without changing its schema."""

    @staticmethod
    def dependency_error() -> Optional[str]:
        """Return the reason Excel export is unavailable, if any."""
        try:
            importlib.import_module("openpyxl")
        except Exception as exc:
            return (
                "Excel export requires the Python package 'openpyxl' "
                f"({exc})."
            )
        return None
    
    def __init__(self, filepath: str, experiment_name: str, punishment_timepoints: List[float]):
        """Store workbook metadata; the file is created when ``save`` runs."""
        self.filepath = filepath
        self.experiment_name = experiment_name
        self.punishment_timepoints = punishment_timepoints
        self.start_time = datetime.now()
        self.logger = logging.getLogger(f"{__name__}.ExcelDataLogger")
    
    def save(self, completed_matings: List[MatingEvent], pixels_per_mm: float) -> bool:
        """Save all data to Excel and report whether the artifact was written."""
        try:
            with pd.ExcelWriter(self.filepath, engine='openpyxl') as writer:
                self._write_summary_sheet(writer, completed_matings, pixels_per_mm)
                self._write_matings_sheet(writer, completed_matings)
                self._write_punishments_sheet(writer, completed_matings)
                self._write_movement_bins_sheet(writer, completed_matings)
                self._write_post_punishment_sheet(writer, completed_matings)  # Legacy: 10s post-punishment
            
            self.logger.info(f"Data saved to {self.filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save Excel file: {e}")
            return False
    
    def _write_summary_sheet(self, writer, matings: List[MatingEvent], pixels_per_mm: float):
        """Write experiment summary."""
        total_duration = sum(m.duration_seconds or 0 for m in matings)
        total_movement = sum(m.total_movement_mm for m in matings)
        total_punishments = sum(
            sum(1 for sp in m.scheduled_punishments if sp.delivered)
            for m in matings
        )
        
        data = {
            'Parameter': [
                'Experiment Name',
                'Start Time',
                'End Time',
                'Pixels per mm',
                'Total Matings',
                'Total Mating Duration (s)',
                'Total Movement (mm)',
                'Total Punishments Delivered',
                'Punishment Timepoints (min)'
            ],
            'Value': [
                self.experiment_name,
                self.start_time.strftime('%Y-%m-%d %H:%M:%S'),
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                f"{pixels_per_mm:.2f}" if pixels_per_mm > 0 else "Not calibrated",
                len(matings),
                f"{total_duration:.1f}",
                f"{total_movement:.2f}",
                total_punishments,
                ', '.join(f"{t/60:.1f}" for t in self.punishment_timepoints)
            ]
        }
        
        df = pd.DataFrame(data)
        df.to_excel(writer, sheet_name='Summary', index=False)
    
    def _write_matings_sheet(self, writer, matings: List[MatingEvent]):
        """Write detailed mating events."""
        rows = []
        for m in matings:
            punishments_delivered = sum(1 for sp in m.scheduled_punishments if sp.delivered)
            punishments_skipped = sum(1 for sp in m.scheduled_punishments if sp.skipped_reason)
            
            rows.append({
                'Mating ID': m.event_id,
                'Start Time (s)': f"{m.start_time_session:.1f}",
                'End Time (s)': f"{m.end_time_session:.1f}" if m.end_time_session else "N/A",
                'Duration (s)': f"{m.duration_seconds:.1f}" if m.duration_seconds else "N/A",
                'Movement (pixels)': f"{m.total_movement_pixels:.1f}",
                'Movement (mm)': f"{m.total_movement_mm:.2f}",
                'Punishments Delivered': punishments_delivered,
                'Punishments Skipped': punishments_skipped
            })
        
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Matings', index=False)
    
    def _write_punishments_sheet(self, writer, matings: List[MatingEvent]):
        """Write detailed punishment log."""
        rows = []
        for m in matings:
            for sp in m.scheduled_punishments:
                rows.append({
                    'Mating ID': m.event_id,
                    'Valid Mating Number': sp.valid_mating_number or "N/A",
                    'Schedule Basis': sp.schedule_basis,
                    'Scheduled Time (min)': f"{sp.time_into_mating_seconds/60:.1f}",
                    'Delay After End (s)': (
                        f"{sp.delay_after_end_seconds:.1f}"
                        if sp.delay_after_end_seconds is not None else "N/A"
                    ),
                    'Delivered': 'Yes' if sp.delivered else 'No',
                    'Delivery Session Time (s)': f"{sp.delivery_session_time:.1f}" if sp.delivery_session_time else "N/A",
                    'Pre-stimulus Duration (s)': (
                        f"{sp.pre_stimulus_duration_seconds:.1f}"
                        if sp.pre_stimulus_duration_seconds is not None else "N/A"
                    ),
                    'Pre-stimulus Pair Evidence': (
                        f"{sp.pre_stimulus_pair_evidence_fraction:.3f}"
                        if sp.pre_stimulus_pair_evidence_fraction is not None else "N/A"
                    ),
                    'Stimulated Duration Floor Qualified': (
                        'Yes' if sp.stimulated_duration_floor_qualified else 'No'
                    ),
                    'Skip Reason': sp.skipped_reason or "N/A"
                })
        
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Punishments', index=False)
    
    def _write_movement_bins_sheet(self, writer, matings: List[MatingEvent]):
        """Write movement data in five-second bins from each mating onset."""
        rows = []
        for m in matings:
            if hasattr(m, 'movement_bins') and m.movement_bins:
                for bin_data in m.movement_bins:
                    rows.append({
                        'Mating ID': m.event_id,
                        'Bin Start (s into mating)': f"{bin_data['start_s']:.1f}",
                        'Bin End (s into mating)': f"{bin_data['end_s']:.1f}",
                        'Distance (mm)': f"{bin_data['distance_mm']:.2f}",
                        'Punishment During Bin': 'Yes' if bin_data['has_punishment'] else 'No'
                    })
        
        if rows:
            df = pd.DataFrame(rows)
        else:
            # Create empty dataframe with headers
            columns = ['Mating ID', 'Bin Start (s into mating)', 'Bin End (s into mating)', 
                      'Distance (mm)', 'Punishment During Bin']
            df = pd.DataFrame(columns=columns)
        
        df.to_excel(writer, sheet_name='Movement Bins (5s)', index=False)
    
    def _write_post_punishment_sheet(self, writer, matings: List[MatingEvent]):
        """Write post-punishment movement data in ten-second bins."""
        rows = []
        for m in matings:
            for sp in m.scheduled_punishments:
                if sp.delivered and sp.post_movement:
                    pm = sp.post_movement
                    row = {
                        'Mating ID': m.event_id,
                        'Punishment Time (min)': f"{sp.time_into_mating_seconds/60:.1f}",
                        'Delivery Session Time (s)': f"{sp.delivery_session_time:.1f}" if sp.delivery_session_time else "N/A",
                    }
                    
                    # Add each bin
                    for i in range(6):
                        bin_label = pm.get_bin_label(i)
                        row[f'Movement {bin_label} (mm)'] = f"{pm.bin_movements_mm[i]:.2f}"
                        row[f'Movement {bin_label} (px)'] = f"{pm.bin_movements_pixels[i]:.1f}"
                        row[f'Frames {bin_label}'] = pm.bin_frame_counts[i]
                    
                    row['Tracking Complete'] = 'Yes' if pm.tracking_complete else 'No'
                    row['Total Post-Punishment Movement (mm)'] = f"{sum(pm.bin_movements_mm):.2f}"
                    
                    rows.append(row)
        
        if rows:
            df = pd.DataFrame(rows)
        else:
            # Create empty dataframe with headers
            columns = ['Mating ID', 'Punishment Time (min)', 'Delivery Session Time (s)']
            for i in range(6):
                start = i * 10
                end = start + 10
                columns.extend([
                    f'Movement {start}-{end}s (mm)',
                    f'Movement {start}-{end}s (px)',
                    f'Frames {start}-{end}s'
                ])
            columns.extend(['Tracking Complete', 'Total Post-Punishment Movement (mm)'])
            df = pd.DataFrame(columns=columns)
        
        df.to_excel(writer, sheet_name='Post-Punishment Movement', index=False)


class RecordingError(RuntimeError):
    """Base class for recording failures that require an orderly session stop."""


class RecordingInitError(RecordingError):
    """Raised when recording cannot start and the experiment must not continue."""


class RecordingSegmentError(RecordingError):
    """Raised when an active recording cannot be finalized or continued safely."""


class VideoRecorder:
    """Write one MP4 or rotate a long session across independently finalized MP4 files.

    OpenCV may return a closed writer without raising an exception when a codec is
    unavailable. ``start`` checks that condition before the experiment begins, and
    every segment close checks that frames and bytes reached the output file.

    Segmentation is disabled when ``segment_seconds`` is zero, preserving the
    original ``prefix.mp4`` output. A positive interval writes
    ``prefix_v1.mp4``, ``prefix_v2.mp4``, and so on. Closing each completed
    segment finalizes its MP4 metadata, so a machine crash can damage at most the
    segment that was open at the time rather than the full overnight recording.
    """
    
    def __init__(
        self,
        filepath: str,
        fps: int = CAMERA_FPS_DEFAULT,
        frame_size: Tuple[int, int] = (OUTPUT_SIZE, OUTPUT_SIZE),
        segment_seconds: float = 0.0,
        min_free_space_gb: float = 0.0,
        disk_check_interval_seconds: float = 60.0,
    ):
        """Prepare recorder state without opening the video writer."""
        if not math.isfinite(segment_seconds) or segment_seconds < 0:
            raise ValueError("Video segment duration must be zero or greater")
        if not math.isfinite(min_free_space_gb) or min_free_space_gb < 0:
            raise ValueError("Minimum free recording space must be zero or greater")
        if (not math.isfinite(disk_check_interval_seconds)
                or disk_check_interval_seconds <= 0):
            raise ValueError("Disk check interval must be positive")

        self.base_filepath = filepath
        self.filepath = filepath
        self.fps = fps
        self.frame_size = frame_size
        self.segment_seconds = float(segment_seconds)
        self.min_free_space_bytes = int(float(min_free_space_gb) * (1024 ** 3))
        self.disk_check_interval_seconds = float(disk_check_interval_seconds)
        self.writer: Optional[cv2.VideoWriter] = None
        self.frame_count = 0
        self.current_segment_frame_count = 0
        self.segment_index = 0
        self.segment_started_at_s = 0.0
        self.segments: List[Dict] = []
        self._last_disk_check_session_s: Optional[float] = None
        self.logger = logging.getLogger(f"{__name__}.VideoRecorder")

    @staticmethod
    def numbered_filepath(filepath: str, segment_index: int) -> str:
        """Return ``prefix_vN.ext`` for one-based segment number ``N``."""
        stem, extension = os.path.splitext(filepath)
        return f"{stem}_v{segment_index}{extension}"

    def first_output_filepath(self) -> str:
        """Return the first path this recorder will create."""
        if self.segment_seconds > 0:
            return self.numbered_filepath(self.base_filepath, 1)
        return self.base_filepath

    def segment_manifest(self) -> List[Dict]:
        """Return JSON-safe copies of current and finalized segment records."""
        return [dict(segment) for segment in self.segments]

    def _segment_filepath(self, segment_index: int) -> str:
        """Choose the legacy path or numbered path for a segment."""
        if self.segment_seconds > 0:
            return self.numbered_filepath(self.base_filepath, segment_index)
        return self.base_filepath

    def _check_free_space(
        self,
        session_elapsed_s: float,
        *,
        force: bool = False,
        error_type=RecordingSegmentError,
    ) -> None:
        """Stop before disk exhaustion can silently corrupt the active recording."""
        if self.min_free_space_bytes <= 0:
            return
        if (not force
                and self._last_disk_check_session_s is not None
                and session_elapsed_s - self._last_disk_check_session_s
                < self.disk_check_interval_seconds):
            return
        output_dir = os.path.dirname(os.path.abspath(self.base_filepath)) or "."
        try:
            free_bytes = shutil.disk_usage(output_dir).free
        except OSError as exc:
            raise error_type(
                f"Could not check free space for recording folder {output_dir!r}: {exc}"
            ) from exc
        self._last_disk_check_session_s = float(session_elapsed_s)
        if free_bytes < self.min_free_space_bytes:
            free_gb = free_bytes / (1024 ** 3)
            required_gb = self.min_free_space_bytes / (1024 ** 3)
            raise error_type(
                f"Recording stopped before the output disk filled: {free_gb:.2f} GiB "
                f"free is below the {required_gb:.2f} GiB safety reserve "
                f"for {output_dir!r}."
            )

    def _open_segment(
        self,
        segment_index: int,
        session_elapsed_s: float,
        *,
        error_type=RecordingSegmentError,
    ) -> None:
        """Open and verify one writer, retaining a failed manifest entry on error."""
        self._check_free_space(
            session_elapsed_s,
            force=True,
            error_type=error_type,
        )
        filepath = self._segment_filepath(segment_index)
        record = {
            "segment": segment_index,
            "path": filepath,
            "start_session_s": float(session_elapsed_s),
            "end_session_s": None,
            "frames_written": 0,
            "bytes": None,
            "status": "opening",
            "ok": None,
        }
        self.segments.append(record)

        fourcc_name = "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        try:
            writer = cv2.VideoWriter(filepath, fourcc, self.fps, self.frame_size)
        except Exception as exc:
            record.update(status="failed_to_open", ok=False)
            message = (
                f"Video recording FAILED to initialize segment v{segment_index}: "
                f"writer construction raised {exc!r} for {filepath!r}."
            )
            self.logger.exception(message)
            raise error_type(message) from exc
        if not writer.isOpened():
            writer.release()
            record.update(status="failed_to_open", ok=False)
            message = (
                f"Video recording FAILED to initialize segment v{segment_index}: "
                f"cv2.VideoWriter could not open (codec={fourcc_name!r}, "
                f"size={self.frame_size}, fps={self.fps}, path={filepath!r}). "
                "No footage can be recorded safely."
            )
            self.logger.error(message)
            raise error_type(message)

        self.writer = writer
        self.filepath = filepath
        self.segment_index = segment_index
        self.segment_started_at_s = float(session_elapsed_s)
        self.current_segment_frame_count = 0
        record["status"] = "recording"
        self.logger.info(
            "Started video segment v%s -> %s",
            segment_index,
            filepath,
        )

    @staticmethod
    def _sync_completed_file(filepath: str) -> bool:
        """Flush a finalized segment and report whether storage accepted the sync."""
        try:
            file_descriptor = os.open(filepath, os.O_RDWR)
            try:
                os.fsync(file_descriptor)
            finally:
                os.close(file_descriptor)
            return True
        except OSError:
            logging.getLogger(f"{__name__}.VideoRecorder").exception(
                "Could not fsync finalized video segment %s",
                filepath,
            )
            return False

    def _finalize_active_segment(self, session_elapsed_s: float) -> bool:
        """Release and verify the active MP4, then update its manifest record."""
        if self.writer is None:
            return False

        release_ok = True
        try:
            self.writer.release()
        except Exception:
            release_ok = False
            self.logger.exception(
                "Video writer release failed for segment v%s at %s",
                self.segment_index,
                self.filepath,
            )
        self.writer = None
        record = self.segments[-1]
        exists = os.path.exists(self.filepath)
        try:
            byte_count = os.path.getsize(self.filepath) if exists else 0
        except OSError:
            self.logger.exception(
                "Could not inspect finalized video segment %s",
                self.filepath,
            )
            byte_count = 0
        ok = (
            release_ok
            and self.current_segment_frame_count > 0
            and byte_count > 0
        )
        if ok:
            ok = self._sync_completed_file(self.filepath)
        record.update(
            end_session_s=float(session_elapsed_s),
            frames_written=self.current_segment_frame_count,
            bytes=byte_count,
            status="finalized" if ok else "invalid",
            ok=ok,
        )
        if ok:
            self.logger.info(
                "Finalized video segment v%s: %s frames, %s bytes, %s",
                self.segment_index,
                self.current_segment_frame_count,
                byte_count,
                self.filepath,
            )
        else:
            self.logger.error(
                "Video segment v%s INVALID: output is missing, empty, or has no "
                "frames. path=%r, frames_written=%s, bytes=%s.",
                self.segment_index,
                self.filepath,
                self.current_segment_frame_count,
                byte_count,
            )
        self.current_segment_frame_count = 0
        return ok

    def start(self):
        """Open the video writer and verify it actually opened.

        cv2.VideoWriter does NOT raise when the platform's video backend lacks the
        codec for `fourcc`: it returns a writer whose isOpened() is False, and every
        later write_frame() is silently dropped. The result is a zero-byte file that
        looks like a successful recording, so an entire unattended session's footage
        is lost with no error anywhere. This check catches that at session start,
        while the operator is still present to fix the codec, instead of after a long
        run. Raises RecordingInitError (naming the codec and path) if the writer did
        not open; the caller must not start the session in that case.
        """
        self.frame_count = 0
        self.current_segment_frame_count = 0
        self.segment_index = 0
        self.segment_started_at_s = 0.0
        self.segments = []
        self._last_disk_check_session_s = None
        self._open_segment(1, 0.0, error_type=RecordingInitError)
    
    def write_frame(
        self,
        frame: np.ndarray,
        session_elapsed_s: Optional[float] = None,
    ) -> bool:
        """Write one frame and return whether a new numbered segment was opened."""
        if self.writer is None:
            raise RecordingSegmentError("Video writer is not open")
        elapsed_s = (
            float(session_elapsed_s)
            if session_elapsed_s is not None
            else self.frame_count / max(float(self.fps), 1.0)
        )
        self._check_free_space(elapsed_s)

        rotated = False
        if (self.segment_seconds > 0
                and elapsed_s - self.segment_started_at_s >= self.segment_seconds):
            if not self._finalize_active_segment(elapsed_s):
                raise RecordingSegmentError(
                    f"Video segment v{self.segment_index} did not finalize correctly"
                )
            self._open_segment(self.segment_index + 1, elapsed_s)
            rotated = True

        if frame.shape[:2] != (self.frame_size[1], self.frame_size[0]):
            frame = cv2.resize(frame, self.frame_size)
        try:
            self.writer.write(frame)
        except Exception as exc:
            raise RecordingSegmentError(
                f"Video writer failed while writing segment v{self.segment_index}: {exc}"
            ) from exc
        self.frame_count += 1
        self.current_segment_frame_count += 1
        self.segments[-1]["frames_written"] = self.current_segment_frame_count
        return rotated
    
    def stop(self, session_elapsed_s: Optional[float] = None):
        """Close the active writer and verify every segment created by this session.

        A file that is missing or zero bytes after a session means the footage was
        not saved (for example, the writer never encoded a frame). We check and log a
        loud error naming the file at session end. Returns True only when every opened
        segment finalized with at least one frame and nonzero bytes.
        """
        if self.writer is not None:
            elapsed_s = (
                float(session_elapsed_s)
                if session_elapsed_s is not None
                else self.segment_started_at_s
                + self.current_segment_frame_count / max(float(self.fps), 1.0)
            )
            self._finalize_active_segment(elapsed_s)
        all_ok = bool(self.segments) and all(
            segment.get("status") == "finalized" and segment.get("ok") is True
            for segment in self.segments
        )
        self.logger.info(
            "Stopped recording. Total frames: %s; segments: %s; all_ok=%s",
            self.frame_count,
            len(self.segments),
            all_ok,
        )
        return all_ok
