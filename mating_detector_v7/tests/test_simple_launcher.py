"""Tests for the basic protocol form opened by simple.py."""

from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from simple import build_simple_environment  # noqa: E402


def test_simple_stimulation_prefills_live_gui_defaults():
    environment = build_simple_environment(
        control_trial=False,
        vibrations_enabled=True,
        vibration_minutes="3, 8",
        mating_selection="Every 2",
        optogenetics_enabled=True,
        run_until_stopped=True,
        stop_after="6",
    )

    assert environment["FLY_MATING_PROFILE_NAME"] == "simple_experiment"
    assert environment["FLY_MATING_DEFAULT_VIBRATIONS"] == "1"
    assert environment["FLY_MATING_DEFAULT_DURING_VIBRATION_MIN"] == "3,8"
    assert environment["FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS"] == "Every 2"
    assert environment["FLY_MATING_DEFAULT_OPTOGENETICS"] == "1"
    assert environment["FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS"] == "Every 2"
    assert environment["FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED"] == "1"
    assert environment["FLY_MATING_STOP_AFTER_MATINGS"] == "0"
    assert environment["FLY_MATING_VIDEO_SEGMENT_S"] == "10800"


def test_simple_control_forces_every_stimulus_output_off():
    environment = build_simple_environment(
        control_trial=True,
        vibrations_enabled=True,
        vibration_minutes="not used in a control",
        mating_selection="99",
        optogenetics_enabled=True,
        run_until_stopped=False,
        stop_after="6",
    )

    assert environment["FLY_MATING_PROFILE_NAME"] == "simple_control"
    assert environment["FLY_MATING_DEFAULT_VIBRATIONS"] == "0"
    assert environment["FLY_MATING_DEFAULT_DURING_VIBRATION_MIN"] == "8"
    assert environment["FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS"] == "All"
    assert environment["FLY_MATING_DEFAULT_OPTOGENETICS"] == "0"
    assert environment["FLY_MATING_STOP_AFTER_MATINGS"] == "6"


def test_simple_launcher_rejects_selected_mating_above_stop_target():
    with pytest.raises(ValueError, match="exceed Stop after"):
        build_simple_environment(
            control_trial=False,
            vibrations_enabled=True,
            vibration_minutes="8",
            mating_selection="7",
            optogenetics_enabled=False,
            run_until_stopped=False,
            stop_after="6",
        )


@pytest.mark.parametrize("invalid_minutes", ("", "-1", "eight", "3,,8"))
def test_simple_launcher_rejects_invalid_vibration_minutes(invalid_minutes):
    with pytest.raises(ValueError, match="Vibration time|at least one"):
        build_simple_environment(
            control_trial=False,
            vibrations_enabled=True,
            vibration_minutes=invalid_minutes,
            mating_selection="All",
            optogenetics_enabled=False,
            run_until_stopped=True,
            stop_after="0",
        )


def test_live_gui_reads_the_simple_vibration_default():
    config_source = (
        PROJECT_ROOT / "mating_detector_v7" / "config.py"
    ).read_text(encoding="utf-8")
    gui_source = (
        PROJECT_ROOT / "mating_detector_v7" / "gui.py"
    ).read_text(encoding="utf-8")

    assert "FLY_MATING_DEFAULT_VIBRATIONS" in config_source
    assert "config.DEFAULT_VIBRATIONS_ENABLED" in gui_source
