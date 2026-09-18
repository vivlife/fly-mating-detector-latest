#!/usr/bin/env bash
# Run one six-mating block with editable vibration and optogenetic settings.
#
# Valid matings 1-5 receive an after-mating relay bout. Valid mating 6 receives
# a during-mating bout at minute 8. Optogenetics is preconfigured for minute 8
# ON and minute 28 OFF but remains disabled until selected in the GUI.
#
# Run from any directory:
#   bash ~/Downloads/aviv_mating/six_mating_vibration_optional_opto.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLY_MATING_PROFILE_NAME=six_mating_vibration_optional_opto
export FLY_MATING_STOP_AFTER_MATINGS=6
export FLY_MATING_DEFAULT_DURING_VIBRATION_MIN=8
export FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS=6
export FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS=1
export FLY_MATING_DEFAULT_POST_MATING_DELAY_S=30
export FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS=1-5
export FLY_MATING_DEFAULT_OPTOGENETICS=0
export FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS=6
export FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE=8:on,28:off

exec bash "$DIR/run_main.sh" "$@"
