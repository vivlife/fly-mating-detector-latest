#!/usr/bin/env python3
"""Vibrate eight minutes into every valid mating until manual stop."""

from experiment_launcher import run_profile


if __name__ == "__main__":
    raise SystemExit(run_profile("vibration_8min_into_every_mating.sh"))

