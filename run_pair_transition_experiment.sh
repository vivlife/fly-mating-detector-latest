#!/usr/bin/env bash
# Optional pair-transition experiment for the stale tracker-lineage failure seen in Control3.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLY_MATING_PROFILE_NAME=pair_transition_experiment

# A new persistent pair may close a mature stale lineage only when it is outside the normal
# eight-fly-length short-gap continuity zone and the old anchor has stayed box-free for two seconds.
# The normal vibration hard lock and 60-second post-stimulus lineage protection override this rule.
export FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF=1
export FLY_MATING_PAIR_ONLY_TRANSITION_MIN_HOST_S=120
export FLY_MATING_PAIR_ONLY_TRANSITION_HOST_ABSENCE_S=2
export FLY_MATING_PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL=8

# Keep the validated floor. Control3 has a 60-second true event, but mating91 also has a known
# 69.6-second false event with even stronger pair evidence; lowering this globally would make live
# counting worse. Short ambiguous events remain exported as discarded diagnostics for retraining.
export FLY_MATING_MIN_VALID_DURATION_S=120

exec "$DIR/run_main.sh" "$@"
