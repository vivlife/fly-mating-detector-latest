"""Tests for the experiment-specific VS Code Play launchers."""

import importlib.util
import json
from pathlib import Path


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
        "run_main.sh",
        project_root=PROJECT_ROOT,
        python_executable=str(selected_python),
        base_environment={"PATH": "/usr/bin"},
    )

    assert command == [
        "bash",
        str(PROJECT_ROOT / "run_main.sh"),
    ]
    assert working_directory == PROJECT_ROOT
    assert environment["FLY_MATING_PYTHON"] == str(selected_python)
    assert environment["PATH"] == "/usr/bin"


def test_custom_experiment_uses_main_launcher():
    python_path = PROJECT_ROOT / "custom_experiment.py"
    shell_path = PROJECT_ROOT / "run_main.sh"

    assert python_path.is_file()
    assert shell_path.is_file()
    source = python_path.read_text(encoding="utf-8")
    assert "run_profile" in source
    assert '"run_main.sh"' in source


def test_vscode_play_configuration_runs_the_open_experiment_file():
    launch_path = PROJECT_ROOT / ".vscode" / "launch.json"
    configuration = json.loads(launch_path.read_text(encoding="utf-8"))

    assert configuration["version"] == "0.2.0"
    assert configuration["configurations"][0]["program"] == "${file}"
    assert configuration["configurations"][0]["cwd"] == "${workspaceFolder}"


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
