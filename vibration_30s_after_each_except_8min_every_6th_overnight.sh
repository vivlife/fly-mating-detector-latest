#!/usr/bin/env bash
# Repeat six-mating blocks until the operator clicks Stop & Save.
#
# Valid matings 1-5, 7-11, and so on vibrate 30 seconds after ending.
# Valid matings 6, 12, 18, and so on vibrate 8 minutes after onset and
# receive no post-mating vibration. Video is saved in three-hour segments.
#
# Run from any directory:
#   bash ~/Downloads/aviv_mating/vibration_30s_after_each_except_8min_every_6th_overnight.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLY_MATING_PROFILE_NAME=vibration_30s_after_each_except_8min_every_6th_overnight
export FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=1
export FLY_MATING_STOP_AFTER_MATINGS=0
export FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS="All except every 6"
export FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS="Every 6"

export FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS=1
export FLY_MATING_DEFAULT_POST_MATING_DELAY_S=30

export FLY_MATING_DEFAULT_DURING_VIBRATION_MIN=8

export FLY_MATING_DEFAULT_OPTOGENETICS=0

export FLY_MATING_VIDEO_SEGMENT_S=10800
export FLY_MATING_VIDEO_MIN_FREE_GB=5
export FLY_MATING_VIDEO_DISK_CHECK_INTERVAL_S=60

exec bash "$DIR/run_main.sh"
