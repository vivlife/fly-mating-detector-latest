#!/usr/bin/env python3
"""Open the customizable live experiment from VS Code.

Open this file and click the Run Python File triangle. The GUI opens with the
tested 10-FPS pair-only profile and no fixed mating or stimulus target.
"""

from __future__ import annotations

from experiment_launcher import run_profile


def main() -> int:
    """Launch the customizable live GUI."""
    return run_profile("run_main.sh")


if __name__ == "__main__":
    raise SystemExit(main())
