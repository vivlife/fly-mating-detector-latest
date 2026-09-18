#!/usr/bin/env python3
"""Run one six-mating vibration block with editable optogenetic settings."""

from experiment_launcher import run_profile


if __name__ == "__main__":
    raise SystemExit(run_profile("six_mating_vibration_optional_opto.sh"))

