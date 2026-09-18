#!/usr/bin/env bash
# Run one six-mating block.
#
# Valid matings 1-5 vibrate 30 seconds after each mating ends. Valid mating 6
# vibrates 8 minutes after onset and receives no post-mating vibration. The
# session stops after valid mating 6 and the normal trailing recording period.
#
# Run from any directory:
#   bash ~/Downloads/aviv_mating/vibration_30s_after_first_5_then_8min_into_6th.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLY_MATING_PROFILE_NAME=vibration_30s_after_first_5_then_8min_into_6th
export FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=0
export FLY_MATING_STOP_AFTER_MATINGS=6
export FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS=1-5
export FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS=6

export FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS=1
export FLY_MATING_DEFAULT_POST_MATING_DELAY_S=30

export FLY_MATING_DEFAULT_DURING_VIBRATION_MIN=8

export FLY_MATING_DEFAULT_OPTOGENETICS=0

export FLY_MATING_VIDEO_SEGMENT_S=10800
export FLY_MATING_VIDEO_MIN_FREE_GB=5
export FLY_MATING_VIDEO_DISK_CHECK_INTERVAL_S=60

exec bash "$DIR/run_main.sh"
