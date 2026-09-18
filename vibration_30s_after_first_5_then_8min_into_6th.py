#!/usr/bin/env python3
"""Vibrate after matings 1-5, then eight minutes into mating 6."""

from experiment_launcher import run_profile


if __name__ == "__main__":
    raise SystemExit(
        run_profile("vibration_30s_after_first_5_then_8min_into_6th.sh")
    )

