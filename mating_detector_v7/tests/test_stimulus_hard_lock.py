"""Regression tests for stimulus hard-lock identity continuity."""

from contextlib import contextmanager
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = types.ModuleType("cv2")

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.detection import FlyDetection, synthetic_pair_from_boxes  # noqa: E402
from mating_detector_v7.hardware import PunishmentController  # noqa: E402
from mating_detector_v7.monitor import V7MatingMonitor  # noqa: E402


@contextmanager
def patched_config(**overrides):
    previous = {name: getattr(config, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(config, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(config, name, value)


def live_settings():
    return {
        "PAIR_ONLY": True,
        "PAIR_ONLY_EXCLUSIVE_CONFIRMATION": True,
        "PAIR_ONLY_ACTIVE_REACQUIRE_FL": 3.0,
        "POST_STIMULUS_REACQUIRE_FL": 20.0,
        "POST_STIMULUS_CONTINUITY_SECONDS": 2.0,
        "POST_STIMULUS_HARD_LOCK_PADDING_SECONDS": 3.0,
        "PERSIST_WINDOW_SECONDS": 1.0,
        "PERSIST_MIN_SECONDS": 0.8,
        "PERSIST_GAP_SECONDS": 0.2,
        "PERSIST_FRACTION": 0.7,
        "END_GRACE_SECONDS": 0.4,
        "REJOIN_SECONDS": 0.5,
        "REQUIRE_COMOTION": False,
        "MATING_PAIR_CONF": 0.2,
        "MATING_PAIR_SUSTAIN_CONF": 0.2,
        "PAIR_COVERAGE_END": True,
        "PAIR_END_WINDOW_SECONDS": 1.0,
        "PAIR_END_FRACTION": 0.7,
        "NUM_FLIES": 0,
        "USE_BYTETRACK": True,
        "MIN_VALID_DURATION_SECONDS": 0.0,
        "MIN_VALID_PAIR_EVIDENCE_FRACTION": 0.0,
        "PUNISHMENT_OUTPUTS_ENABLED": True,
        "REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS": False,
    }


def pair_box(center_x=111, track_id=7):
    width = 44
    height = 22
    center_y = 100
    return FlyDetection(
        bbox=(
            center_x - width // 2,
            center_y - height // 2,
            center_x + width // 2,
            center_y + height // 2,
        ),
        confidence=0.6,
        center=(center_x, center_y),
        area=float(width * height),
        track_id=track_id,
    )


def feed(monitor, time_s, box=None):
    pair_detections = [] if box is None else [box]
    fly_detections = synthetic_pair_from_boxes(pair_detections)
    return monitor.update(
        fly_detections,
        (config.OUTPUT_SIZE, config.OUTPUT_SIZE),
        pair_detections,
        None,
        now=1000.0 + time_s,
    )


def confirmed_monitor():
    monitor = V7MatingMonitor(
        fly_length_pixels=30.0,
        pixels_per_mm=10.0,
        punishment_timepoints_minutes=[0.0],
        camera_fps=10,
        verify_enabled=False,
    )
    for frame_index in range(12):
        feed(monitor, frame_index / 10.0, pair_box())
    assert monitor.mating_counter == 1
    assert monitor.current_mating is not None
    return monitor


def test_fixed_ten_pulse_bout_duration_is_nine_point_five_seconds():
    controller = PunishmentController(max_pulses=10)
    controller._current_bout_max_pulses = 10
    controller._fixed_pulse_ms = 500.0
    controller._fixed_pause_ms = 500.0

    assert controller.planned_bout_duration_seconds() == 9.5


class OpenSerialRecorder:
    """Record relay bytes while presenting the open-port interface used by the controller."""

    is_open = True

    def __init__(self):
        self.commands = []

    def write(self, payload):
        self.commands.append(payload)
        return len(payload)


def connected_controller(pulses, pulse_ms, gap_ms):
    controller = PunishmentController(max_pulses=pulses)
    controller.serial_port = OpenSerialRecorder()
    controller.connected = True
    controller.set_timing(pulse_ms, gap_ms)
    return controller


def finish_current_phase(controller, extra_ms=1.0):
    controller.phase_start_time -= (
        controller.current_phase_duration_ms + extra_ms
    ) / 1000.0
    return controller.update(mating_active=True)


def test_no_gap_bout_keeps_relay_on_continuously_between_logical_pulses():
    controller = connected_controller(pulses=3, pulse_ms=500, gap_ms=0)

    assert controller.planned_bout_duration_seconds() == 1.5
    assert controller.trigger_punishment() is True
    assert controller.serial_port.commands == [b"1"]

    assert finish_current_phase(controller) is True
    assert controller.current_phase == "PULSING"
    assert controller.bout_pulse_count == 2
    assert controller.serial_port.commands == [b"1"]

    assert finish_current_phase(controller) is True
    assert controller.current_phase == "PULSING"
    assert controller.bout_pulse_count == 3
    assert controller.serial_port.commands == [b"1"]

    assert finish_current_phase(controller) is False
    assert controller.serial_port.commands == [b"1", b"0"]


def test_configured_gap_switches_relay_off_between_pulses():
    controller = connected_controller(pulses=2, pulse_ms=500, gap_ms=250)

    assert controller.planned_bout_duration_seconds() == 1.25
    assert controller.trigger_punishment() is True
    assert finish_current_phase(controller) is True
    assert controller.current_phase == "PAUSING"
    assert controller.serial_port.commands == [b"1", b"0"]

    assert finish_current_phase(controller) is True
    assert controller.current_phase == "PULSING"
    assert controller.serial_port.commands == [b"1", b"0", b"1"]


def test_stimulated_mating_stays_one_event_through_dropout_and_displaced_return():
    with patched_config(**live_settings()):
        monitor = confirmed_monitor()
        mating = monitor.current_mating
        tracker_event_id = mating.v_event_id
        onset = mating.start_time_session
        evidence_before = (
            mating.pair_evidence_frames,
            mating.pair_evidence_present_frames,
        )

        assert monitor.mark_punishment_delivered(
            0.0,
            monitor.last_session_time,
            stimulus_duration_seconds=9.5,
        ) is True
        punishment = mating.scheduled_punishments[0]
        initial_deadline = punishment.hard_lock_until_session_time

        for frame_index in range(12, 42):
            feed(monitor, frame_index / 10.0)

        assert monitor.current_mating is mating
        assert monitor.mating_counter == 1
        assert mating.v_event_id == tracker_event_id
        assert mating.start_time_session == onset
        assert punishment.delivered is True
        assert (
            mating.pair_evidence_frames,
            mating.pair_evidence_present_frames,
        ) == evidence_before

        displaced = pair_box(center_x=411, track_id=8)
        feed(monitor, 4.2, displaced)

        assert monitor.current_mating is mating
        assert monitor.mating_counter == 1
        assert mating.v_event_id == tracker_event_id
        assert monitor.tracker.active_events[tracker_event_id].last_centroid == (411.0, 100.0)
        assert punishment.hard_lock_until_session_time == initial_deadline
        assert initial_deadline > 7.2

        monitor.note_punishment_activity(4.2, completed=True)
        assert punishment.hard_lock_until_session_time == 7.2

        for frame_index in range(43, 74):
            feed(monitor, frame_index / 10.0, pair_box(center_x=411, track_id=8))

        assert monitor.current_mating is mating
        assert monitor.mating_counter == 1

        for frame_index in range(74, 95):
            feed(monitor, frame_index / 10.0)

        assert monitor.current_mating is None
        assert monitor.mating_counter == 1
        assert len(monitor.completed_matings) == 1
        assert monitor.completed_matings[0] is mating
        assert mating.start_time_session == onset
        assert mating.scheduled_punishments[0].delivered is True


def test_active_post_stimulus_reacquisition_radius_is_bounded():
    with patched_config(**live_settings()):
        monitor = confirmed_monitor()
        mating = monitor.current_mating
        tracker_event_id = mating.v_event_id
        original_centroid = monitor.tracker.active_events[tracker_event_id].last_centroid

        monitor.mark_punishment_delivered(
            0.0,
            monitor.last_session_time,
            stimulus_duration_seconds=1.0,
        )
        for frame_index in range(12, 20):
            feed(monitor, frame_index / 10.0)

        feed(monitor, 2.0, pair_box(center_x=741, track_id=9))

        assert monitor.current_mating is mating
        assert monitor.mating_counter == 1
        assert monitor.tracker.active_events[tracker_event_id].last_centroid == original_centroid


if __name__ == "__main__":
    for test_name, test_function in sorted(globals().items()):
        if test_name.startswith("test_"):
            test_function()
            print(f"ok  {test_name}")
    print("all stimulus hard-lock tests passed")
