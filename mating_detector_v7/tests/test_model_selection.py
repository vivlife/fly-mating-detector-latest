"""Regression tests for GUI-selectable mating model files and launcher fallback."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mating_detector_v7.detection import YOLODetector, load_model_file  # noqa: E402


class SuccessfulDetector:
    def __init__(self, model_path, kind):
        self.model_path = model_path
        self.kind = kind

    def load(self):
        return True


class FailingDetector(SuccessfulDetector):
    def load(self):
        return False


class ExplodingDetector(SuccessfulDetector):
    def load(self):
        raise RuntimeError("incompatible checkpoint")


def test_any_existing_pt_filename_can_be_selected():
    with tempfile.TemporaryDirectory() as temporary_dir:
        model_path = Path(temporary_dir) / "my-new-2026-custom-weights.pt"
        model_path.touch()
        detector, resolved, error = load_model_file(
            str(model_path), kind="mating-pair", detector_factory=SuccessfulDetector
        )

    assert error is None
    assert detector is not None
    assert resolved == str(model_path)
    assert detector.model_path == str(model_path)


def test_any_existing_engine_filename_can_be_selected():
    with tempfile.TemporaryDirectory() as temporary_dir:
        model_path = Path(temporary_dir) / "different-experiment.engine"
        model_path.touch()
        detector, resolved, error = load_model_file(
            str(model_path), kind="mating-pair", detector_factory=SuccessfulDetector
        )

    assert error is None
    assert detector is not None
    assert resolved == str(model_path)


def test_bad_selection_returns_error_without_creating_detector():
    with tempfile.TemporaryDirectory() as temporary_dir:
        missing_path = Path(temporary_dir) / "not-here.pt"
        detector, _resolved, error = load_model_file(
            str(missing_path), kind="mating-pair", detector_factory=SuccessfulDetector
        )

    assert detector is None
    assert error is not None
    assert "not found" in error.lower()


def test_unloadable_selection_returns_error_for_immediate_retry():
    with tempfile.TemporaryDirectory() as temporary_dir:
        model_path = Path(temporary_dir) / "wrong-model.pt"
        model_path.touch()
        detector, _resolved, error = load_model_file(
            str(model_path), kind="mating-pair", detector_factory=FailingDetector
        )

    assert detector is None
    assert error is not None
    assert "choose another" in error.lower()


def test_loader_catches_backend_load_exceptions():
    with tempfile.TemporaryDirectory() as temporary_dir:
        model_path = Path(temporary_dir) / "broken.pt"
        model_path.touch()
        detector, _resolved, error = load_model_file(
            str(model_path), kind="mating-pair", detector_factory=ExplodingDetector
        )

    assert detector is None
    assert error is not None
    assert "incompatible checkpoint" in error


def _run_launcher(model_path=None):
    package_root = Path(__file__).resolve().parent.parent.parent
    launcher = package_root / "run_main.sh"
    with tempfile.TemporaryDirectory() as temporary_dir:
        temporary_root = Path(temporary_dir)
        capture_path = temporary_root / "model_path.txt"
        stub_python = temporary_root / "python3"
        stub_python.write_text(
            "#!/usr/bin/env bash\n"
            "if [[ \"${1:-}\" == \"-c\" ]]; then exit 0; fi\n"
            "printf '%s' \"${FLY_MATING_MATING_MODEL:-}\" > \"$MODEL_CAPTURE\"\n"
            "exit 0\n",
            encoding="utf-8",
        )
        stub_python.chmod(0o755)
        environment = os.environ.copy()
        environment["PATH"] = f"{temporary_root}{os.pathsep}{environment['PATH']}"
        environment["MODEL_CAPTURE"] = str(capture_path)
        environment.pop("FLY_MATING_PYTHON", None)
        if model_path is None:
            environment.pop("FLY_MATING_MATING_MODEL", None)
        else:
            environment["FLY_MATING_MATING_MODEL"] = str(model_path)
        result = subprocess.run(
            ["bash", str(launcher)],
            cwd=package_root,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        selected = capture_path.read_text(encoding="utf-8") if capture_path.exists() else None
    return result, selected


def test_launcher_opens_even_when_preselected_model_is_missing():
    result, selected = _run_launcher("/tmp/missing-user-selected-model.pt")

    assert result.returncode == 0
    assert selected == "/tmp/missing-user-selected-model.pt"
    assert "GUI will still open" in result.stdout


def test_launcher_prefers_any_existing_user_selected_pt_file():
    with tempfile.TemporaryDirectory() as temporary_dir:
        selected_model = Path(temporary_dir) / "named-however-you-like.pt"
        selected_model.touch()
        result, selected = _run_launcher(selected_model)

    assert result.returncode == 0
    assert selected == str(selected_model)


def test_launcher_defaults_to_the_current_newest_checkpoint():
    result, selected = _run_launcher()
    expected = Path(__file__).resolve().parents[2] / "models" / "NEWEST.pt"

    assert result.returncode == 0
    assert selected == str(expected)


def test_detector_keeps_track_method_after_loader_helper_addition():
    assert callable(getattr(YOLODetector, "track", None))


if __name__ == "__main__":
    for test_name, test_function in sorted(globals().items()):
        if test_name.startswith("test_"):
            test_function()
            print(f"ok  {test_name}")
    print("all model-selection tests passed")
