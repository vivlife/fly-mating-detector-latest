#!/usr/bin/env python3
"""Repeat the five post-mating plus sixth-mating-at-eight-minutes protocol."""

from experiment_launcher import run_profile


if __name__ == "__main__":
    raise SystemExit(
        run_profile(
            "vibration_30s_after_each_except_8min_every_6th_overnight.sh"
        )
    )
