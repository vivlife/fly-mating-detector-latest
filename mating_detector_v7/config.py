"""Read and validate the detector's environment-based configuration.

Every setting has a Python constant and, where operators need to change it, a
``FLY_MATING_*`` environment variable. Launch scripts set those variables before
the GUI starts. Values that describe time are stored in seconds; the monitor
converts them to frame counts using the session FPS.

The file is grouped by responsibility: model thresholds, persistence and event
lifecycle, stimulus output, camera behavior, recording, and GUI defaults. Invalid
environment values fall back to the documented default instead of preventing the
GUI from opening.
"""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Optional


# Environment readers used by every setting below.
def _env_int(name: str, default: int, min_value: Optional[int] = None,
             max_value: Optional[int] = None) -> int:
    """Read an integer, fall back on invalid text, and apply optional bounds."""
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _env_float(name: str, default: float, min_value: Optional[float] = None,
               max_value: Optional[float] = None) -> float:
    """Read a finite float, fall back on invalid text, and apply optional bounds."""
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _env_bool(name: str, default: bool) -> bool:
    """Read common true/false spellings and fall back on ambiguous input."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(name: str, default: str) -> str:
    """Read a string environment value without stripping intentional whitespace."""
    return os.environ.get(name, default).strip() or default


# Model paths. These values only prefill the GUI; the operator may load another
# compatible model without restarting the application.
def _find_default_model(*filenames: str) -> Path:
    """Best-effort search for a bundled weight near the package / cwd.

    The first filename is the preferred default; later filenames are compatibility
    fallbacks for older bundles/checkouts.
    """
    here = Path(__file__).resolve().parent
    candidates = []
    for filename in filenames:
        candidates.extend([
            here / filename,
            here.parent / filename,
            here.parent / "fly-mating" / filename,
            Path.home() / "Downloads" / "fly-mating" / filename,
            Path.cwd() / filename,
        ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_FLY_MODEL_PATH = Path(
    os.environ.get("FLY_MATING_FLY_MODEL", str(_find_default_model("green_courtship.pt")))
).expanduser()
DEFAULT_MATING_MODEL_PATH = Path(
    os.environ.get(
        "FLY_MATING_MATING_MODEL",
        str(_find_default_model(
            "NEWEST_fp16.engine",
            "models/NEWEST_fp16.engine",
            "models/NEWEST.pt",
            "NEWEST.pt",
            "WITHOUT_fp16.engine",
            "WITHOUT.pt",
            "UPDATED_fp16.engine",
            "UPDATED.pt",
            "THE_best.pt",
            "best.pt",
        )),
    )
).expanduser()


# Pair-model evidence and persistence.
#
# A box at or above this confidence can start or confirm a candidate. It does
# not create a mating on its own; the persistence gate below makes that decision.
MATING_PAIR_CONF = _env_float("FLY_MATING_PAIR_CONF", 0.35, 0.0, 1.0)

# A lower sustain threshold may keep an existing mating alive near its tracked
# position, but may never start or confirm one. Equal thresholds disable this
# hysteresis and make the strong and sustain views identical.
MATING_PAIR_SUSTAIN_CONF = _env_float("FLY_MATING_PAIR_SUSTAIN_CONF", MATING_PAIR_CONF, 0.0, 1.0)
PAIR_SUSTAIN_REACH_FL = _env_float("FLY_MATING_PAIR_SUSTAIN_REACH_FL", 2.0, 0.0)

# Pair-only mode runs no individual-fly model. It tracks pair boxes, confirms
# from pair-box persistence, and uses pair-box loss for its default end signal.
PAIR_ONLY = _env_bool("FLY_MATING_PAIR_ONLY", False)
# The pair-box tracker supplies stable internal IDs and can coast through a brief
# detector gap. Distances are expressed in calibrated fly lengths.
PAIR_TRACK_MATCH_FL = _env_float("FLY_MATING_PAIR_TRACK_MATCH_FL", 2.5, 0.0)
PAIR_TRACK_COAST_SECONDS = _env_float("FLY_MATING_PAIR_TRACK_COAST_SECONDS", 12.0, 0.0)
# When enabled, the rolling coverage end rule replaces a single consecutive-gap
# cutoff. A mating exits when nearby pair-box coverage falls below the fraction.
PAIR_COVERAGE_END = _env_bool("FLY_MATING_PAIR_COVERAGE_END", False)
PAIR_END_WINDOW_SECONDS = _env_float("FLY_MATING_PAIR_END_WINDOW_SECONDS", 50.0, 1.0)
PAIR_END_FRACTION = _env_float("FLY_MATING_PAIR_END_FRACTION", 0.70, 0.0, 1.0)
# Pair-only launchers use every processed frame.
MATING_PAIR_EVERY_N = _env_int("FLY_MATING_PAIR_EVERY_N", 1, 1)

# The confirmation gate measures box coverage over a rolling time window. Short
# gaps up to ``PERSIST_GAP_SECONDS`` are treated as detector blinks. All values
# are converted from seconds using the actual session FPS.
PERSIST_WINDOW_SECONDS = _env_float("FLY_MATING_PERSIST_WINDOW_S", 8.0, 0.2)
PERSIST_FRACTION = _env_float("FLY_MATING_PERSIST_FRACTION", 0.70, 0.0, 1.0)
PERSIST_MIN_SECONDS = _env_float("FLY_MATING_PERSIST_MIN_S", 8.0, 0.0)
PERSIST_GAP_SECONDS = _env_float("FLY_MATING_PERSIST_GAP_S", 0.6, 0.0)


# Camera, tracking, verification, and event lifecycle.
DEFAULT_CAMERA_INDEX = _env_int("FLY_MATING_CAMERA_INDEX", 0, 0)
# Fixed-rate mode accepts 1–30 FPS. Detection windows remain time-based, so
# changing FPS changes sampling density rather than biological durations.
DEFAULT_CAMERA_FPS = _env_int("FLY_MATING_CAMERA_FPS", 10, 1, 30)

# A camera that stops returning frames must end an unattended session instead of
# leaving the GUI alive with no new detections or recording. This only covers
# read failures that return promptly; a kernel-level blocked read still needs a
# camera/driver reset.
CAMERA_FAILURE_TIMEOUT_SECONDS = _env_float(
    "FLY_MATING_CAMERA_FAILURE_TIMEOUT_S", 5.0, 1.0
)

# Optional semicolon-separated V4L2 control requests, applied in order before the
# camera is opened. Keep this empty by default because exposure controls are camera-specific.
V4L2_CAMERA_CONTROLS = os.environ.get("FLY_MATING_V4L2_CAMERA_CONTROLS", "").strip()

# Default mode for the live GUI's FPS control. When enabled the field reads "Auto": CameraHandler
# reads the camera's V4L2 capability list and opens at its maximum supported rate for the configured
# resolution. Session startup then benchmarks the complete capture + inference path and locks the
# processor to a fixed rate this many FPS below that measured ceiling. If the camera itself can only
# deliver a low rate, Auto keeps a viable rate instead of subtracting into a 1-FPS experiment. The
# fallback is used only when the camera cannot report its capabilities. Set FLY_MATING_AUTO_FPS=0 to
# use DEFAULT_CAMERA_FPS instead. The operator can still switch between Auto and a fixed 1-30 FPS.
AUTO_FPS = _env_bool("FLY_MATING_AUTO_FPS", True)
AUTO_FPS_HEADROOM = _env_float("FLY_MATING_AUTO_FPS_HEADROOM", 10.0, 0.0)
AUTO_FPS_MIN_EXPERIMENT_FPS = _env_int("FLY_MATING_AUTO_FPS_MIN_EXPERIMENT_FPS", 10, 1, 240)
AUTO_FPS_FALLBACK_CAPTURE_FPS = _env_int(
    "FLY_MATING_AUTO_FPS_FALLBACK_CAPTURE_FPS", 60, 1, 240
)
AUTO_FPS_MEASURE_S = _env_float("FLY_MATING_AUTO_FPS_MEASURE_S", 3.0, 0.5, 30.0)

# Track coast times are stored in seconds so the same biological gap behaves
# consistently at every processing rate.
FLY_COAST_S = _env_float("FLY_MATING_FLY_COAST_S", 1.5, 0.2)
BLOB_COAST_S = _env_float("FLY_MATING_BLOB_COAST_S", 1.5, 0.2)

# Confirmed events prefer the pair-box anchor because individual fly IDs may
# change during a long mating.
BLOB_ANCHOR_PRIORITY = _env_bool("FLY_MATING_BLOB_ANCHOR_PRIORITY", True)
BLOB_REACQUIRE_FL = _env_float("FLY_MATING_BLOB_REACQUIRE_FL", 3.0, 0.0)
PAIR_ONLY_ACTIVE_REACQUIRE_FL = _env_float(
    "FLY_MATING_PAIR_ONLY_ACTIVE_REACQUIRE_FL", BLOB_REACQUIRE_FL, 0.0
)
# This wider bound is used only by the same-mating rejoin path after a blink.
SAME_MATING_REACQUIRE_FL = _env_float("FLY_MATING_SAME_MATING_REACQUIRE_FL", 5.0, 0.0)

# Pair-box confidence floor for the tracker's context layer.
PAIR_BOX_CONF = _env_float("FLY_MATING_BLOB_CONF", 0.25, 0.05, 1.0)

YOLO_DEVICE = os.environ.get("FLY_MATING_YOLO_DEVICE", "").strip()
YOLO_HALF = os.environ.get("FLY_MATING_YOLO_HALF", "0").strip().lower() in {"1", "true", "yes"}

# ByteTrack identity layer + motion feature on the pair score.
USE_BYTETRACK = _env_bool("FLY_MATING_USE_BYTETRACK", True)
BYTETRACK_CONFIG = _env_str("FLY_MATING_TRACKER", "bytetrack.yaml")
MOTION_WEIGHT = _env_float("FLY_MATING_MOTION_WEIGHT", 0.15, 0.0, 1.0)
MOTION_STATIONARY_FL = _env_float("FLY_MATING_MOTION_STATIONARY_FL", 0.35, 1e-3)
MOTION_TOGETHER_FL = _env_float("FLY_MATING_MOTION_TOGETHER_FL", 0.35, 1e-3)

# Optional verification vibration used by the legacy two-model workflow. The
# current pair-only launcher disables it.
VERIFY_ENABLED = _env_bool("FLY_MATING_VERIFY_ENABLED", True)
VERIFY_SUSTAIN_SECONDS = _env_float("FLY_MATING_VERIFY_SUSTAIN_SECONDS", 30.0, 1.0)
VERIFY_SUSTAIN_FRACTION = _env_float("FLY_MATING_VERIFY_SUSTAIN_FRACTION", 0.85, 0.5, 1.0)
VERIFY_WINDOW_SECONDS = _env_float("FLY_MATING_VERIFY_WINDOW_SECONDS", 10.0, 1.0)
VERIFY_FRACTION = _env_float("FLY_MATING_VERIFY_FRACTION", 0.80, 0.5, 1.0)
VERIFY_COOLDOWN_SECONDS = _env_float("FLY_MATING_VERIFY_COOLDOWN_SECONDS", 8.0, 0.0)
VERIFY_MAX_RETESTS = _env_int("FLY_MATING_VERIFY_MAX_RETESTS", 3, 1)
VERIFY_PULSES = _env_int("FLY_MATING_VERIFY_PULSES", 2, 1)
VERIFY_PULSE_MS = _env_int("FLY_MATING_VERIFY_PULSE_MS", 500, 1)
VERIFY_GAP_MS = _env_int("FLY_MATING_VERIFY_GAP_MS", 1000, 0)

# Exit / rejoin lifecycle. Matings run ~20+ min; a confirmed mating that briefly
# breaks and reforms in the same place is one mating, not two.
END_GRACE_SECONDS = _env_float("FLY_MATING_END_GRACE_SECONDS", 10.0, 0.5)
# Backward-compatible environment name: after a scheduled stimulus, this extends the
# rejoin window for a detector dropout. It does not keep a box-missing mating active.
POST_STIMULUS_CONTINUITY_SECONDS = _env_float(
    "FLY_MATING_POST_STIMULUS_CONTINUITY_S", 60.0, 0.0
)
# A delivered vibration temporarily suspends automatic mating exits for the actuator's actual bout
# duration plus this padding. The hardware loop extends the deadline while the relay bout is active,
# so scheduler/frame jitter cannot shorten the protection. Once it expires, ordinary pair evidence and
# the normal end/rejoin state machine take over again.
POST_STIMULUS_HARD_LOCK_PADDING_SECONDS = _env_float(
    "FLY_MATING_POST_STIMULUS_LOCK_PADDING_S", 3.0, 0.0
)
# This switch exists for controlled offline A/B tests. Live launchers leave the
# hard lock enabled.
STIMULUS_HARD_LOCK_ENABLED = _env_bool("FLY_MATING_STIMULUS_HARD_LOCK", True)
# A stimulus can move the pair farther than the ordinary rejoin radius. This
# temporary, bounded radius applies only during post-stimulus continuity.
POST_STIMULUS_REACQUIRE_FL = _env_float("FLY_MATING_POST_STIMULUS_REACQUIRE_FL", 20.0, 0.0)
# End an orphaned tracker event after both member identities have disappeared.
# The pending-rejoin state can still restore the mating afterward.
MEMBERS_LOST_SECONDS = _env_float("FLY_MATING_MEMBERS_LOST_SECONDS", 2.0, 0.0)
REJOIN_SECONDS = _env_float("FLY_MATING_REJOIN_SECONDS", 120.0, 0.0)
# Ordinary rejoin uses a deliberately tight radius so nearby back-to-back
# matings are not merged. Position-aware and stimulus-specific paths may use
# wider bounds when they have additional continuity evidence.
REJOIN_DISTANCE_FL = _env_float("FLY_MATING_REJOIN_DISTANCE_FL", 2.5, 0.0)

# A tracker replacement can appear immediately after the old event exits but land just outside the
# ordinary same-mating radius. That happened live on mating93: the replacement started 1.6 s later at
# 6.15 FL while the configured bound was 6.0 FL. This narrowly bounded fallback applies only when no
# positive separation was observed and the replacement itself began within this many seconds of the
# observed end. It is not a general radius increase, so later genuine matings still use the tighter
# position-aware rules below.
REJOIN_SHORT_GAP_SECONDS = _env_float("FLY_MATING_REJOIN_SHORT_GAP_S", 3.0, 0.0)
REJOIN_SHORT_GAP_REACQUIRE_FL = _env_float(
    "FLY_MATING_REJOIN_SHORT_GAP_REACQUIRE_FL", 8.0, 0.0
)

# Position-aware rejoin uses the wider same-mating radius only when no positive
# separation was observed. A real dismount keeps the ordinary tight radius.
POSITION_AWARE_REJOIN = _env_bool("FLY_MATING_POSITION_AWARE_REJOIN", True)
PAIR_ONLY_EXCLUSIVE_CONFIRMATION = _env_bool(
    "FLY_MATING_PAIR_ONLY_EXCLUSIVE_CONFIRMATION", False
)

# Opt-in pair-only transition handoff. Pair-only mode cannot see the individual flies separate, so
# a confirmed tracker identity can otherwise remain attached to an old mating while a genuinely new
# persistent pair appears elsewhere. When enabled, a mature active mating whose own anchor has been
# continuously box-free may be superseded by a persistent candidate outside the normal and short-gap
# same-mating continuity radii. This remains off in the shared runtime. The
# pair-transition experiment enables it explicitly so it can be compared with the
# live baseline without changing normal experiments.
# Scheduled-stimulus hard locks and post-stimulus continuity always take precedence, preserving the
# one-lineage behavior validated on mating91 and mating93.
PAIR_ONLY_TRANSITION_HANDOFF = _env_bool(
    "FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF", False
)
PAIR_ONLY_TRANSITION_MIN_HOST_SECONDS = _env_float(
    "FLY_MATING_PAIR_ONLY_TRANSITION_MIN_HOST_S", 120.0, 0.0
)
PAIR_ONLY_TRANSITION_HOST_ABSENCE_SECONDS = _env_float(
    "FLY_MATING_PAIR_ONLY_TRANSITION_HOST_ABSENCE_S", 2.0, 0.0
)
PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL = _env_float(
    "FLY_MATING_PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL",
    max(SAME_MATING_REACQUIRE_FL, REJOIN_SHORT_GAP_REACQUIRE_FL),
    0.0,
)

# Optional dismount hardening for the legacy individual-fly path. When enabled,
# missing tracks alone are not enough; the monitor also needs positive separation
# evidence or the maximum-duration backstop.
STRICT_DISMOUNT_EXIT = _env_bool("FLY_MATING_STRICT_DISMOUNT_EXIT", False)
DISMOUNT_DIVERGENCE_WINDOW_SECONDS = _env_float(
    "FLY_MATING_DISMOUNT_DIVERGENCE_WINDOW_SECONDS", 2.0, 0.1
)
DISMOUNT_DIVERGENCE_MIN_SAMPLES = _env_int("FLY_MATING_DISMOUNT_DIVERGENCE_MIN_SAMPLES", 4, 2)
DISMOUNT_DIVERGENCE_MIN_DELTA_FL = _env_float(
    "FLY_MATING_DISMOUNT_DIVERGENCE_MIN_DELTA_FL", 0.75, 0.0
)
DISMOUNT_DIVERGENCE_MIN_VELOCITY_FL_S = _env_float(
    "FLY_MATING_DISMOUNT_DIVERGENCE_MIN_VELOCITY_FL_S", 0.15, 0.0
)
DISMOUNT_MAX_DURATION_SECONDS = _env_float("FLY_MATING_DISMOUNT_MAX_DURATION_SECONDS", 3600.0, 0.0)

# Optional positive end signal for the individual-fly path. Two nearby tracks
# must separate and continue moving apart for the debounce period. Missing tracks
# alone cannot satisfy this rule.
END_ON_DIVERGENCE = _env_bool("FLY_MATING_END_ON_DIVERGENCE", False)
# Edge-to-edge separation measured in calibrated fly lengths.
END_ON_DIVERGENCE_SEPARATION_FL = _env_float("FLY_MATING_END_ON_DIVERGENCE_SEPARATION_FL", 2.0, 0.0)
# The tracks must remain separated for this long before the end is accepted.
END_ON_DIVERGENCE_DEBOUNCE_SECONDS = _env_float("FLY_MATING_END_ON_DIVERGENCE_DEBOUNCE_S", 1.0, 0.0)
END_ON_DIVERGENCE_MIN_SAMPLES = _env_int("FLY_MATING_END_ON_DIVERGENCE_MIN_SAMPLES", 3, 2)
# Prevent an event from remaining active forever when divergence never resolves.
END_ON_DIVERGENCE_MAX_DURATION_SECONDS = _env_float(
    "FLY_MATING_END_ON_DIVERGENCE_MAX_DURATION_S", 3600.0, 0.0
)
# Before this age, only a very large separation may end a mating through the
# divergence path. Set the value to zero when an experiment intentionally treats
# early stimulus-induced dismounts as biological outcomes.
END_ON_DIVERGENCE_MIN_MATING_SECONDS = _env_float(
    "FLY_MATING_END_ON_DIVERGENCE_MIN_MATING_S", 900.0, 0.0
)
# A large separation may override the minimum-age guard.
END_ON_DIVERGENCE_STRONG_SEPARATION_FL = _env_float(
    "FLY_MATING_END_ON_DIVERGENCE_STRONG_SEPARATION_FL", 4.0, 0.0
)

# Full-session over-count guards use time and location rather than long-lived fly
# IDs. A nearby overlapping confirmation is treated as the current mating unless
# positive separation shows that a real dismount occurred.
MERGE_OVERLAPPING = _env_bool("FLY_MATING_MERGE_OVERLAPPING", True)
# This radius finds the nearby active event; separation evidence makes the final
# merge-or-count decision.
MERGE_OVERLAPPING_FL = _env_float("FLY_MATING_MERGE_OVERLAPPING_FL", 8.0, 0.0)
# Require several separated frames so one noisy track update cannot create a
# second mating.
MERGE_SEPARATION_MIN_FRAMES = _env_int("FLY_MATING_MERGE_SEPARATION_MIN_FRAMES", 3, 1)

# In the one-male rig, a candidate born while another mating is active cannot be
# a simultaneous second mating. Remembering its onset prevents a delayed duplicate
# confirmation just after the original event ends.
SUPPRESS_CONCURRENT_ONSET = _env_bool("FLY_MATING_SUPPRESS_CONCURRENT_ONSET", True)

# Ended events shorter than this floor remain in the discarded diagnostics and
# do not advance valid mating order. The live dataset used to choose this value
# had no scored mating shorter than 345 seconds, while the known split/false
# fragments ended by 178 seconds.
MIN_VALID_DURATION_SECONDS = _env_float("FLY_MATING_MIN_VALID_DURATION_S", 240.0, 0.0)
# A during-mating vibration can make a genuine pair separate before it reaches
# the ordinary floor. A delivered pulse lowers the floor only when the mating
# had already reached this duration and passed the pre-stimulus evidence checks.
STIMULATED_MIN_VALID_DURATION_SECONDS = _env_float(
    "FLY_MATING_STIMULATED_MIN_VALID_DURATION_S", 120.0, 0.0
)
# A long-lived false event can survive the duration floor by blinking pair boxes often enough to
# reset the end grace. When enabled, require this fraction of observed confirmed-event frames to
# contain live pair-model evidence before the event can advance a count-controlled experiment.
# A value of zero disables this final evidence filter. The live launcher sets 0.70.
MIN_VALID_PAIR_EVIDENCE_FRACTION = _env_float(
    "FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION", 0.0, 0.0, 1.0
)

# Optional co-motion veto for the legacy individual-fly path. It can reject a
# candidate but never confirm one.
NUM_FLIES = _env_int("FLY_MATING_NUM_FLIES", 0, 0)            # 0 = off; set to dish count
COINCIDE_DIST_FL = _env_float("FLY_MATING_COINCIDE_DIST_FL", 0.35, 0.0)
COINCIDE_IOU = _env_float("FLY_MATING_COINCIDE_IOU", 0.60, 0.0, 1.0)
REQUIRE_COMOTION = _env_bool("FLY_MATING_REQUIRE_COMOTION", False)
COMOTION_WINDOW_S = _env_float("FLY_MATING_COMOTION_WINDOW_S", 3.0, 0.5)
COMOTION_GAP_APART_FL = _env_float("FLY_MATING_COMOTION_GAP_APART_FL", 2.5, 0.0)     # veto only when gap exceeds this (clearly past the mount range)
COMOTION_VEL_DIV_MAX = _env_float("FLY_MATING_COMOTION_VEL_DIV_MAX", 0.0, -1.0, 1.0)  # veto only when both flies move and coherence drops below this (diverging)
COMOTION_MOVING_FLOOR_FL = _env_float("FLY_MATING_COMOTION_MOVING_FLOOR_FL", 0.02, 0.0)
COMOTION_MIN_SAMPLES = _env_int("FLY_MATING_COMOTION_MIN_SAMPLES", 8, 1)

# Offline runner: also write an annotated .mp4 alongside the JSONL.
RECORD_ANNOTATED_VIDEO = _env_bool("FLY_MATING_RECORD_ANNOTATED", False)


# Recording, stimulus output, and GUI defaults.
# Camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_ID = 0
OUTPUT_SIZE = 480                 # crop to 480x480 square
CAMERA_FPS_DEFAULT = DEFAULT_CAMERA_FPS

# Mating timing
MATING_CONFIRMATION_SECONDS = 30  # legacy display only
MATING_RETROACTIVE_SECONDS = 20   # assume mating started this long before confirmation
MATING_FRAME_THRESHOLD = 0.80     # legacy display only

# Detection filtering (fly model)
MIN_DETECTION_CONFIDENCE = _env_float("FLY_MATING_MIN_DETECTION_CONFIDENCE", 0.50, 0.0, 1.0)
MAX_DETECTIONS = 2
MIN_FLY_AREA_FRACTION = 0.4       # >= this fraction of expected fly area
MAX_FLY_AREA_FRACTION = 3.0       # <= this fraction (a pair box can be ~2x)

# Movement tracking
MOVEMENT_BIN_SECONDS = 5
POST_PUNISHMENT_TRACKING_SECONDS = 60
POST_PUNISHMENT_BIN_SECONDS = 10

# Experiment
DEFAULT_EXPERIMENT_DURATION_MIN = 90
DEFAULT_RUN_UNTIL_STOPPED = _env_bool(
    "FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED", False
)
# Long sessions may rotate video without resetting detection, mating identity, or
# stimulus schedules. Zero preserves the original single-MP4 behavior.
VIDEO_SEGMENT_SECONDS = _env_float(
    "FLY_MATING_VIDEO_SEGMENT_S", 0.0, 0.0
)
# An optional reserve lets the GUI stop and finalize the current MP4 before an
# unattended output disk fills. Zero disables the reserve check.
VIDEO_MIN_FREE_SPACE_GB = _env_float(
    "FLY_MATING_VIDEO_MIN_FREE_GB", 0.0, 0.0
)
VIDEO_DISK_CHECK_INTERVAL_SECONDS = _env_float(
    "FLY_MATING_VIDEO_DISK_CHECK_INTERVAL_S", 60.0, 1.0
)
DEFAULT_DURING_VIBRATION_TIMEPOINTS_MIN = _env_str(
    "FLY_MATING_DEFAULT_DURING_VIBRATION_MIN", "5, 10, 15"
)
DEFAULT_DURING_VIBRATION_MATINGS = _env_str(
    "FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS", "All"
)
DEFAULT_VIBRATIONS_ENABLED = _env_bool(
    "FLY_MATING_DEFAULT_VIBRATIONS", True
)
DEFAULT_POST_MATING_VIBRATIONS_ENABLED = _env_bool(
    "FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS", False
)
DEFAULT_POST_MATING_DELAY_SECONDS = _env_float(
    "FLY_MATING_DEFAULT_POST_MATING_DELAY_S", 30.0, 0.0
)
DEFAULT_POST_MATING_VIBRATION_MATINGS = _env_str(
    "FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS", "All"
)
DEFAULT_OPTOGENETICS_ENABLED = _env_bool(
    "FLY_MATING_DEFAULT_OPTOGENETICS", False
)
DEFAULT_OPTOGENETIC_MATINGS = _env_str(
    "FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS", "All"
)
# Comma-separated minute/state transitions. Example: 8:on,28:off keeps the light on
# from minute 8 until minute 28, with an earlier fail-safe OFF when that mating ends.
DEFAULT_OPTOGENETIC_SCHEDULE = _env_str(
    "FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE", "8:on,28:off"
)
PUNISHMENT_OUTPUTS_ENABLED = _env_bool("FLY_MATING_PUNISHMENT_OUTPUTS", False)
# A confirmed mating remains active through the end-grace window so detector dropouts can rejoin
# cleanly. Do not begin a vibration or optogenetic light-on transition during that grace unless the
# current frame still has pair-model evidence for the event.
REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS = _env_bool(
    "FLY_MATING_REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS", True
)
# Scheduled outputs are experimental timepoints, not eventual reminders. At the first processed
# frame at or after a scheduled time, require both a current pair box and this recent coverage.
# If either is absent, the output is recorded as skipped rather than firing late if a stale event
# later blinks back. This is a trailing window, so it does not delay the output.
STIMULUS_EVIDENCE_WINDOW_SECONDS = _env_float(
    "FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S", 5.0, 0.1
)
STIMULUS_EVIDENCE_MIN_FRACTION = _env_float(
    "FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION", 0.70, 0.0, 1.0
)

# Event-based auto-stop: end the session once this many valid matings have finished, then record
# STOP_TRAILING_SECONDS more before stopping. A positive target disables the duration cutoff; it is
# a count-controlled experiment, not a 90-minute experiment with a count preference. 0 = off, in
# which case the duration timer is used.
STOP_AFTER_MATINGS = _env_int("FLY_MATING_STOP_AFTER_MATINGS", 0, 0)
STOP_TRAILING_SECONDS = _env_float("FLY_MATING_STOP_TRAILING_SECONDS", 60.0, 0.0)

# Keep a usable JSON checkpoint on disk during long unattended sessions. Final stop always forces
# one more write; this interval only controls in-run checkpoints.
SESSION_SUMMARY_INTERVAL_SECONDS = _env_float("FLY_MATING_SUMMARY_INTERVAL_S", 30.0, 1.0)

# Test-pulse (behavioral verify) -- 2 x 500 ms, 1 s gap, 10 s verify
TEST_PUNISHMENT_PULSES = VERIFY_PULSES
TEST_PUNISHMENT_PULSE_MS = VERIFY_PULSE_MS
TEST_PUNISHMENT_GAP_MS = VERIFY_GAP_MS
TEST_VERIFICATION_SECONDS = 10

# Punishment relay timing (Arduino pin 8 = '1'/'0'; pin 9 opto = '3'/'2').
# MAX values prefill the live GUI's fixed pulse and gap fields. The MIN/MAX ranges remain available
# to non-GUI callers; setting MIN == MAX gives fixed timing there as well.
PULSE_DURATION_MIN_MS = _env_int("FLY_MATING_PULSE_MIN_MS", 400, 1)
PULSE_DURATION_MAX_MS = _env_int("FLY_MATING_PULSE_MAX_MS", 1000, 1)
PAUSE_DURATION_MIN_MS = _env_int("FLY_MATING_PAUSE_MIN_MS", 400, 1)
PAUSE_DURATION_MAX_MS = _env_int("FLY_MATING_PAUSE_MAX_MS", 1000, 1)
COOLDOWN_DURATION_SECONDS = _env_int("FLY_MATING_COOLDOWN_S", 5, 0)
DEFAULT_PULSES_PER_PUNISHMENT = _env_int("FLY_MATING_PULSES_PER_PUNISHMENT", 10, 1)

# Display colours
BORDER_WIDTH = 8
SAFE_COLOR_BGR = (255, 150, 50)              # blue - baseline
PROXIMITY_COLOR_BGR = (0, 165, 255)          # orange - flies close
MATING_CANDIDATE_COLOR_BGR = (0, 255, 255)   # yellow - potential mating
MATING_COLOR_BGR = (0, 255, 0)               # green - confirmed mating
SAFE_COLOR_RGB = "#3296FF"
PROXIMITY_COLOR_RGB = "#FFA500"
MATING_CANDIDATE_COLOR_RGB = "#FFFF00"
MATING_COLOR_RGB = "#00FF00"


# ---------------------------------------------------------------------------
def resolve_model_path(path, kind: str) -> Path:
    """Return an existing weight path or raise a friendly, actionable error.

    The model files live on the lab machine -- this never silently stubs a model.
    """
    p = Path(path).expanduser()
    if p.is_file():
        return p
    env = "FLY_MATING_MATING_MODEL" if kind == "mating-pair" else "FLY_MATING_FLY_MODEL"
    raise FileNotFoundError(
        f"\n[mating_detector_v7] {kind} model weights not found at:\n"
        f"    {p}\n"
        f"Select any compatible YOLO .pt file or same-device TensorRT .engine file in the GUI,\n"
        f"or point {env}=PATH and retry. The program remains open so another file can be selected.\n"
        f"(Suggested defaults: models/NEWEST.pt or a Jetson-built NEWEST_fp16.engine.)"
    )
