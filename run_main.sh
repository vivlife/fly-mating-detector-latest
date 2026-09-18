#!/usr/bin/env bash
# Base Jetson launcher for the fixed-10-FPS, single-model live profile.
#
# Usage:
#   ./run_main.sh
#   ./run_main.sh /path/to/model.pt
#
# The script selects operator-tested defaults but leaves the mating target,
# stimulus schedule, and relay pulse pattern editable in the GUI. It never writes
# camera exposure controls.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

unset FLY_MATING_V4L2_CAMERA_CONTROLS

PYTHON_BIN="${FLY_MATING_PYTHON:-python3}"

if ! "$PYTHON_BIN" -c 'import openpyxl' >/dev/null 2>&1; then
    echo "ERROR: Python package 'openpyxl' is required for .xlsx session export."
    echo "Install it into the selected interpreter with:"
    echo "  \"$PYTHON_BIN\" -m pip install openpyxl"
    exit 1
fi

# A model is selected in the GUI, not hard-wired by filename. A first command-line argument wins,
# followed by FLY_MATING_MATING_MODEL, then the current NEWEST model, then legacy WITHOUT fallbacks.
# A missing selection is only a GUI warning when Load is clicked; it never prevents the program
# opening.
MODEL_PATH="${1:-}"
if [[ -z "$MODEL_PATH" ]]; then
    MODEL_PATH="${FLY_MATING_MATING_MODEL:-}"
fi
if [[ -z "$MODEL_PATH" ]]; then
    for CANDIDATE in \
        "$DIR/NEWEST_fp16.engine" \
        "$DIR/models/NEWEST_fp16.engine" \
        "$DIR/models/NEWEST.pt" \
        "$DIR/NEWEST.pt" \
        "$DIR/WITHOUT_fp16.engine" \
        "$DIR/WITHOUT.pt"
    do
        if [[ -f "$CANDIDATE" ]]; then
            MODEL_PATH="$CANDIDATE"
            break
        fi
    done
fi
if [[ -n "$MODEL_PATH" ]]; then
    export FLY_MATING_MATING_MODEL="$MODEL_PATH"
    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "WARNING: preselected mating model '$MODEL_PATH' was not found."
        echo "The GUI will still open; click ... beside Mating and choose any compatible .pt or Jetson .engine."
    fi
else
    unset FLY_MATING_MATING_MODEL
    echo "WARNING: no preselected mating model was found. Choose any compatible .pt or Jetson .engine in the GUI."
fi
export FLY_MATING_PAIR_ONLY=1
# Held-out comparison on mating41–45 and mating50 selected 0.35 for this model lineage. Override it
# only when deliberately validating a different threshold.
export FLY_MATING_PAIR_CONF="${FLY_MATING_PAIR_CONF:-0.35}"
export FLY_MATING_PAIR_SUSTAIN_CONF="${FLY_MATING_PAIR_SUSTAIN_CONF:-$FLY_MATING_PAIR_CONF}"

# Confirmation, end, and rejoin behavior. Every duration is expressed in seconds.
export FLY_MATING_REJOIN_SECONDS=18
export FLY_MATING_END_GRACE_SECONDS=10
export FLY_MATING_POST_STIMULUS_CONTINUITY_S=60
export FLY_MATING_POST_STIMULUS_LOCK_PADDING_S=3
export FLY_MATING_POST_STIMULUS_REACQUIRE_FL=20
export FLY_MATING_PERSIST_FRACTION=0.8
export FLY_MATING_PERSIST_WINDOW_S=8
export FLY_MATING_PERSIST_MIN_S=8
export FLY_MATING_PERSIST_GAP_S=0.6
export FLY_MATING_SAME_MATING_REACQUIRE_FL=6
export FLY_MATING_REJOIN_DISTANCE_FL=2.5
export FLY_MATING_REJOIN_SHORT_GAP_S=3
export FLY_MATING_REJOIN_SHORT_GAP_REACQUIRE_FL=8
export FLY_MATING_PAIR_ONLY_ACTIVE_REACQUIRE_FL=3
export FLY_MATING_PAIR_ONLY_EXCLUSIVE_CONFIRMATION=1
export FLY_MATING_MIN_VALID_DURATION_S="${FLY_MATING_MIN_VALID_DURATION_S:-240}"
export FLY_MATING_STIMULATED_MIN_VALID_DURATION_S="${FLY_MATING_STIMULATED_MIN_VALID_DURATION_S:-120}"

# Sparse intermittent pair boxes may not consume a valid count or trigger output.
export FLY_MATING_PAIR_COVERAGE_END=1
export FLY_MATING_PAIR_END_WINDOW_SECONDS=50
export FLY_MATING_PAIR_END_FRACTION=0.70
export FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70
export FLY_MATING_VERIFY_ENABLED=0

# Inference and stimulus-output settings.
export FLY_MATING_YOLO_DEVICE=0
export FLY_MATING_YOLO_HALF=0
export FLY_MATING_PUNISHMENT_OUTPUTS=1
export FLY_MATING_REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=1
export FLY_MATING_STIMULUS_EVIDENCE_WINDOW_S=5
export FLY_MATING_STIMULUS_EVIDENCE_MIN_FRACTION=0.70
export FLY_MATING_PULSE_MIN_MS=500
export FLY_MATING_PULSE_MAX_MS=500
export FLY_MATING_PAUSE_MIN_MS=500
export FLY_MATING_PAUSE_MAX_MS=500

# Leave count stopping unset by default so the GUI accepts whatever target the operator enters.
# Any positive whole number enables count mode; blank/0 uses the duration field instead.
export FLY_MATING_STOP_AFTER_MATINGS="${FLY_MATING_STOP_AFTER_MATINGS:-0}"
export FLY_MATING_STOP_TRAILING_SECONDS=60
export FLY_MATING_AUTO_FPS=0
export FLY_MATING_CAMERA_FPS=10

PROFILE_NAME="${FLY_MATING_PROFILE_NAME:-custom_experiment}"
echo "Launching $PROFILE_NAME from $DIR"
echo "  pair model : ${FLY_MATING_MATING_MODEL:-choose in GUI}"
echo "  FPS        : fixed 10"
echo "  camera     : no V4L2 exposure, gain, or white-balance controls applied"
echo "  stimulus   : fires at its scheduled frame with a current box + 70% of the trailing 5 s"
echo "  stim lock  : same mating is protected through the vibration + 3 s; reacquire bound is 20 fly lengths"
echo "  pair state : active boxes stay within 3 fly lengths; a second candidate waits for clean end/rejoin"
echo "  transition : ${FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF:-0} (persistent separate-pair handoff)"
echo "  count floor: ${FLY_MATING_MIN_VALID_DURATION_S}s normally; ${FLY_MATING_STIMULATED_MIN_VALID_DURATION_S}s after a qualifying during-mating pulse"
if [[ "${FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED:-0}" == "1" ]]; then
    echo "  auto-stop  : disabled; use Stop & Save"
else
    echo "  auto-stop  : enter any positive whole number in Stop after; blank/0 uses duration"
fi
if [[ "${FLY_MATING_VIDEO_SEGMENT_S:-0}" != "0" ]]; then
    echo "  video      : numbered segments every ${FLY_MATING_VIDEO_SEGMENT_S}s"
    echo "  disk guard : stop below ${FLY_MATING_VIDEO_MIN_FREE_GB:-0} GiB free"
else
    echo "  video      : one MP4 for the full session"
fi
echo "  GUI        : editable vibration time, target, pulse length/count/gaps, and optogenetics"
"$PYTHON_BIN" -m mating_detector_v7
