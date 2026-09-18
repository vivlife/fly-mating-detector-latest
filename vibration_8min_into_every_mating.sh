#!/usr/bin/env bash
# Vibrate eight minutes into every valid mating and run until the operator stops.
#
# Run from any directory:
#   bash ~/Downloads/aviv_mating/vibration_8min_into_every_mating.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLY_MATING_PROFILE_NAME=vibration_8min_into_every_mating
export FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=1
export FLY_MATING_STOP_AFTER_MATINGS=0
export FLY_MATING_DEFAULT_DURING_VIBRATION_MIN=8
export FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS=All
export FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS=0
export FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS=All
export FLY_MATING_DEFAULT_OPTOGENETICS=0
export FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS=All
export FLY_MATING_VIDEO_SEGMENT_S=10800
export FLY_MATING_VIDEO_MIN_FREE_GB=5
export FLY_MATING_VIDEO_DISK_CHECK_INTERVAL_S=60

exec bash "$DIR/run_main.sh"
