"""Tests for the experiment-specific VS Code Play launchers."""

import importlib.util
import json
from pathlib import Path
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_launcher_module():
    module_path = PROJECT_ROOT / "experiment_launcher.py"
    spec = importlib.util.spec_from_file_location("experiment_launcher", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_experiment_launcher_uses_selected_shell_profile_and_python():
    launcher = _load_launcher_module()
    selected_python = PROJECT_ROOT / "test-python"

    command, working_directory, environment = launcher.build_launch(
        "vibration_8min_into_every_mating.sh",
        project_root=PROJECT_ROOT,
        python_executable=str(selected_python),
        base_environment={"PATH": "/usr/bin"},
    )

    assert command == [
        "bash",
        str(PROJECT_ROOT / "vibration_8min_into_every_mating.sh"),
    ]
    assert working_directory == PROJECT_ROOT
    assert environment["FLY_MATING_PYTHON"] == str(selected_python)
    assert environment["PATH"] == "/usr/bin"


@pytest.mark.parametrize(
    ("python_launcher", "shell_profile"),
    (
        ("custom_experiment.py", "run_main.sh"),
        (
            "vibration_30s_after_first_5_then_8min_into_6th.py",
            "vibration_30s_after_first_5_then_8min_into_6th.sh",
        ),
        (
            "vibration_30s_after_each_except_8min_every_6th_overnight.py",
            "vibration_30s_after_each_except_8min_every_6th_overnight.sh",
        ),
        (
            "vibration_8min_into_odd_matings.py",
            "vibration_8min_into_odd_matings.sh",
        ),
        (
            "vibration_8min_into_even_matings.py",
            "vibration_8min_into_even_matings.sh",
        ),
        (
            "vibration_8min_into_every_mating.py",
            "vibration_8min_into_every_mating.sh",
        ),
        (
            "six_mating_vibration_optional_opto.py",
            "six_mating_vibration_optional_opto.sh",
        ),
    ),
)
def test_each_python_experiment_calls_its_named_shell_profile(
    python_launcher,
    shell_profile,
):
    python_path = PROJECT_ROOT / python_launcher
    shell_path = PROJECT_ROOT / shell_profile

    assert python_path.is_file()
    assert shell_path.is_file()
    source = python_path.read_text(encoding="utf-8")
    assert "run_profile" in source
    assert f'"{shell_profile}"' in source


def test_vscode_play_configuration_runs_the_open_experiment_file():
    launch_path = PROJECT_ROOT / ".vscode" / "launch.json"
    configuration = json.loads(launch_path.read_text(encoding="utf-8"))

    assert configuration["version"] == "0.2.0"
    assert configuration["configurations"][0]["program"] == "${file}"
    assert configuration["configurations"][0]["cwd"] == "${workspaceFolder}"
    assert configuration["configurations"][1]["program"] == (
        "${workspaceFolder}/simple.py"
    )


def test_simple_setup_is_a_top_level_play_launcher():
    source = (PROJECT_ROOT / "simple.py").read_text(encoding="utf-8")

    assert "class SimpleProtocolWindow" in source
    assert 'run_profile("run_main.sh")' in source


def test_old_ambiguous_experiment_filenames_are_not_present():
    legacy_names = (
        "30_sec.sh",
        "vibration_30s_after_each_except_8min_every_6th.py",
        "vibration_30s_after_each_except_8min_every_6th.sh",
        "8_1.sh",
        "8_2.sh",
        "c_mate.sh",
        "RUN_EXPERIMENT.sh",
        "run_custom.sh",
        "run_detector.py",
        "test.sh",
    )

    assert not any((PROJECT_ROOT / name).exists() for name in legacy_names)


def test_click_to_run_profiles_do_not_pause_for_terminal_questions():
    shell_profiles = (
        "vibration_30s_after_first_5_then_8min_into_6th.sh",
        "vibration_30s_after_each_except_8min_every_6th_overnight.sh",
        "vibration_8min_into_odd_matings.sh",
        "vibration_8min_into_even_matings.sh",
        "vibration_8min_into_every_mating.sh",
        "six_mating_vibration_optional_opto.sh",
    )

    for shell_profile in shell_profiles:
        launcher = (PROJECT_ROOT / shell_profile).read_text(encoding="utf-8")
        assert "read -r" not in launcher


def test_single_and_overnight_six_mating_profiles_are_explicit():
    single = (
        PROJECT_ROOT / "vibration_30s_after_first_5_then_8min_into_6th.sh"
    ).read_text(encoding="utf-8")
    overnight = (
        PROJECT_ROOT
        / "vibration_30s_after_each_except_8min_every_6th_overnight.sh"
    ).read_text(encoding="utf-8")

    assert "FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=0" in single
    assert "FLY_MATING_STOP_AFTER_MATINGS=6" in single
    assert "FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS=1-5" in single
    assert "FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS=6" in single

    assert "FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED=1" in overnight
    assert "FLY_MATING_STOP_AFTER_MATINGS=0" in overnight
    assert (
        'FLY_MATING_DEFAULT_POST_MATING_VIBRATION_MATINGS="All except every 6"'
        in overnight
    )
    assert (
        'FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS="Every 6"' in overnight
    )
