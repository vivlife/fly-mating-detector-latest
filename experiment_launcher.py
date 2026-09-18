#!/usr/bin/env python3
"""Run a Jetson shell profile from a VS Code Python Play button."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent


def build_launch(
    shell_profile: str,
    project_root: Path = PROJECT_ROOT,
    python_executable: str = sys.executable,
    base_environment: Optional[Mapping[str, str]] = None,
) -> Tuple[Sequence[str], Path, dict[str, str]]:
    """Return the command, working directory, and environment for a profile."""
    root = Path(project_root).resolve()
    launcher = root / shell_profile
    if not launcher.is_file():
        raise FileNotFoundError(f"Experiment profile not found: {launcher}")

    environment = dict(os.environ if base_environment is None else base_environment)
    environment["FLY_MATING_PYTHON"] = str(Path(python_executable).resolve())
    return ["bash", str(launcher)], root, environment


def run_profile(shell_profile: str) -> int:
    """Run one shell profile with the Python interpreter selected in VS Code."""
    try:
        command, working_directory, environment = build_launch(shell_profile)
        return subprocess.call(
            command,
            cwd=working_directory,
            env=environment,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

