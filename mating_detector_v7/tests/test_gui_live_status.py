"""Regression tests for live GUI status text and its on-screen mating timeline."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.experiment import MatingEvent, MatingState, ScheduledPunishment  # noqa: E402
from mating_detector_v7.gui import (  # noqa: E402
    CONTROL_TRIAL_VIBRATION_SKIP_REASON,
    MainApplication,
    RepeatingMatingSelection,
    VibrationBoutSettings,
    confirmation_display,
    confirmation_requirement_seconds,
    current_valid_mating_number,
    display_mating_state,
    format_vibration_bout,
    format_mating_selection,
    live_valid_mating_count_text,
    mating_timeline_rows,
    parse_count_stop_settings,
    parse_post_mating_delay,
    parse_run_until_stopped_setting,
    parse_vibration_bout_settings,
    parse_vibration_mating_selection,
    parse_vibrations_setting,
    punishment_bout_may_continue,
    verification_enabled_for_session,
    validate_vibration_mating_selection,
    vibration_mating_selected,
    vibration_session_metadata,
    duration_limit_reached,
)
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


def event(event_id, start, end=None, delivered=False, skipped=False):
    mating = MatingEvent(event_id, start, datetime.now())
    mating.end_time_session = end
    mating.duration_seconds = None if end is None else end - start
    if delivered or skipped:
        mating.scheduled_punishments = [
            ScheduledPunishment(
                180.0,
                delivered=delivered,
                skipped_reason="Mating ended before punishment time" if skipped else None,
            )
        ]
    return mating


def bind_gui_methods(session, *method_names):
    for method_name in method_names:
        setattr(
            session,
            method_name,
            MethodType(getattr(MainApplication, method_name), session),
        )
    return session


def test_confirmation_countdown_uses_monitor_persistence_not_legacy_thirty_seconds():
    monitor = SimpleNamespace(_persist_min_frames=80, camera_fps=10)

    requirement = confirmation_requirement_seconds(monitor)
    detail, countdown, color = confirmation_display(0.0, requirement, 1.0, 0.7)

    assert requirement == 8.0
    assert detail == "Checking pair: 8.0s left | pair evidence 100%"
    assert countdown == "Check: 8.0s left"
    assert color == "dark orange"
    assert "30" not in detail


def test_manual_stop_mode_never_reaches_the_duration_limit():
    assert parse_run_until_stopped_setting("Yes") is True
    assert parse_run_until_stopped_setting("No") is False
    assert duration_limit_reached(100_000.0, 60.0, 0, True) is False
    assert duration_limit_reached(60.0, 60.0, 0, False) is True


def test_confirmation_status_explains_when_evidence_is_the_remaining_gate():
    detail, countdown, color = confirmation_display(8.1, 8.0, 0.65, 0.7)

    assert detail == "Checking pair: waiting for 70% pair evidence (now 65%)"
    assert countdown == "Check: evidence 65%"
    assert color == "dark orange"


def test_plain_language_state_names_explain_detector_logic():
    assert display_mating_state(MatingState.BASELINE) == "Waiting for pair"
    assert display_mating_state(MatingState.MATING_CANDIDATE) == "Checking pair"
    assert display_mating_state(MatingState.MATING_CONFIRMED) == "Mating confirmed"


def test_vibration_yes_no_selection_controls_relay_and_verification_mode():
    assert parse_vibrations_setting("Yes") is True
    assert parse_vibrations_setting("y") is True
    assert parse_vibrations_setting("No") is False
    assert parse_vibrations_setting("N") is False
    assert verification_enabled_for_session(True, True) is True
    assert verification_enabled_for_session(True, False) is False
    assert verification_enabled_for_session(False, True) is False


def test_vibration_selection_rejects_ambiguous_input():
    try:
        parse_vibrations_setting("maybe")
    except ValueError as error:
        assert str(error) == "Vibrations must be Yes or No"
    else:
        raise AssertionError("ambiguous vibration selection was accepted")


def test_vibration_bout_settings_cover_fixed_gaps_and_continuous_output():
    with_gaps = parse_vibration_bout_settings("10", "500", "Yes", "500")
    assert with_gaps == VibrationBoutSettings(10, 500, True, 500)
    assert with_gaps.planned_duration_seconds == 9.5
    assert format_vibration_bout(with_gaps) == (
        "10 x 500 ms pulses + 9 x 500 ms gaps = 9.5 s"
    )

    no_gaps = parse_vibration_bout_settings("4", "750", "No", "ignored")
    assert no_gaps == VibrationBoutSettings(4, 750, False, 0)
    assert no_gaps.planned_duration_seconds == 3.0
    assert format_vibration_bout(no_gaps) == (
        "4 x 750 ms pulses + no gaps = 3 s continuous"
    )


def test_vibration_bout_settings_reject_invalid_operator_input():
    invalid = (
        (("0", "500", "Yes", "500"), "Pulses"),
        (("ten", "500", "Yes", "500"), "Pulses"),
        (("10", "0", "Yes", "500"), "Pulse length"),
        (("10", "500.5", "Yes", "500"), "Pulse length"),
        (("10", "500", "Maybe", "500"), "Pause between pulses"),
        (("10", "500", "Yes", "0"), "Pause length"),
        (("10", "500", "Yes", "half"), "Pause length"),
    )
    for values, expected_message in invalid:
        try:
            parse_vibration_bout_settings(*values)
        except ValueError as error:
            assert expected_message in str(error)
            continue
        raise AssertionError(f"invalid vibration settings were accepted: {values!r}")


def test_vibration_mating_selection_accepts_all_numbers_and_ranges():
    assert parse_vibration_mating_selection("All") is None
    assert parse_vibration_mating_selection("*") is None
    assert parse_vibration_mating_selection("3") == frozenset({3})
    assert parse_vibration_mating_selection("1, 3, 5") == frozenset({1, 3, 5})
    assert parse_vibration_mating_selection("2-4, 7") == frozenset({2, 3, 4, 7})
    assert vibration_mating_selected(None, 99) is True
    assert vibration_mating_selected(frozenset({2, 4}), 2) is True
    assert vibration_mating_selected(frozenset({2, 4}), 3) is False


def test_vibration_mating_selection_supports_unlimited_repeating_cycles():
    every_sixth = parse_vibration_mating_selection("Every 6")
    except_every_sixth = parse_vibration_mating_selection(
        "All except every 6th"
    )

    assert every_sixth == RepeatingMatingSelection(6, True)
    assert except_every_sixth == RepeatingMatingSelection(6, False)
    assert [
        number for number in range(1, 19)
        if vibration_mating_selected(every_sixth, number)
    ] == [6, 12, 18]
    assert [
        number for number in range(1, 13)
        if vibration_mating_selected(except_every_sixth, number)
    ] == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    assert format_mating_selection(every_sixth) == "every 6th valid mating"
    assert format_mating_selection(except_every_sixth) == (
        "all valid matings except every 6th"
    )

    first_then_every_other = parse_vibration_mating_selection(
        "All except every 2"
    )
    second_then_every_other = parse_vibration_mating_selection("Every 2")
    assert [
        number for number in range(1, 11)
        if vibration_mating_selected(first_then_every_other, number)
    ] == [1, 3, 5, 7, 9]
    assert [
        number for number in range(1, 11)
        if vibration_mating_selected(second_then_every_other, number)
    ] == [2, 4, 6, 8, 10]


def test_eight_minute_schedule_is_due_once_from_retroactive_mating_onset():
    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=False,
    ):
        monitor = V7MatingMonitor(
            fly_length_pixels=20,
            pixels_per_mm=10,
            punishment_timepoints_minutes=[8],
            camera_fps=10,
            verify_enabled=False,
        )
        current = event(1, 100.0)
        current.scheduled_punishments = [
            ScheduledPunishment(time_into_mating_seconds=timepoint)
            for timepoint in monitor.punishment_timepoints
        ]
        monitor.current_mating = current

        assert monitor.punishment_timepoints == [480.0]
        assert monitor._next_pending_punishment(579.9) is None
        assert monitor._next_pending_punishment(580.0) == 480.0

        current.scheduled_punishments[0].delivered = True
        assert monitor._next_pending_punishment(580.1) is None


def test_vibration_mating_selection_rejects_invalid_values():
    for raw in (
        "",
        "0",
        "2-1",
        "one",
        "1,,3",
        "Every 0",
        "All every 6",
        "All except every 0",
    ):
        try:
            parse_vibration_mating_selection(raw)
        except ValueError:
            continue
        raise AssertionError(f"invalid mating selection was accepted: {raw!r}")


def test_post_mating_delay_accepts_zero_and_rejects_invalid_values():
    assert parse_post_mating_delay("0") == 0.0
    assert parse_post_mating_delay("30.5") == 30.5
    for raw in ("", "-1", "nan", "later"):
        try:
            parse_post_mating_delay(raw)
        except ValueError:
            continue
        raise AssertionError(f"invalid after-mating delay was accepted: {raw!r}")


def test_post_mating_bout_is_not_terminated_by_the_finished_mating():
    assert punishment_bout_may_continue(True, False) is True
    assert punishment_bout_may_continue(False, True) is True
    assert punishment_bout_may_continue(False, False) is False


def test_vibration_mating_selection_must_fit_count_stop_target():
    validate_vibration_mating_selection(None, 5)
    validate_vibration_mating_selection(frozenset({1, 3, 5}), 5)
    validate_vibration_mating_selection(frozenset({100}), 0)
    validate_vibration_mating_selection(frozenset({1_000_000}), 1_000_000)

    try:
        validate_vibration_mating_selection(frozenset({2, 6, 9}), 5)
    except ValueError as error:
        assert str(error) == "Valid vibration mating numbers 6, 9 exceed Stop after = 5"
    else:
        raise AssertionError("unreachable vibration mating numbers were accepted")

    validate_vibration_mating_selection(RepeatingMatingSelection(6), 0)
    validate_vibration_mating_selection(RepeatingMatingSelection(6), 6)
    try:
        validate_vibration_mating_selection(RepeatingMatingSelection(6), 5)
    except ValueError as error:
        assert str(error) == (
            "First selected valid vibration mating 6 exceeds Stop after = 5"
        )
    else:
        raise AssertionError("unreachable repeating vibration schedule was accepted")


def test_count_stop_target_has_no_artificial_maximum():
    assert parse_count_stop_settings("1000000", "60") == (1_000_000, 60.0)


def test_control_trial_metadata_is_explicit_in_session_summary():
    bout = VibrationBoutSettings(10, 500, True, 500)
    assert vibration_session_metadata(True, bout_settings=bout) == {
        "enabled": True,
        "control_trial": False,
        "skip_reason": None,
        "mating_selection": "all",
        "mating_selection_basis": "valid_mating_order",
        "bout": {
            "pulse_count": 10,
            "pulse_duration_ms": 500,
            "pauses_between_pulses": True,
            "pause_duration_ms": 500,
            "planned_duration_s": 9.5,
        },
        "post_mating": {
            "configured_enabled": False,
            "enabled": False,
            "delay_after_valid_end_s": 0.0,
            "mating_selection": "all",
            "mating_selection_basis": "finalized_valid_mating_order",
            "validity_gate": "minimum_duration_and_pair_evidence_after_rejoin",
        },
    }
    assert vibration_session_metadata(
        False,
        frozenset({2, 5}),
        True,
        30.0,
        frozenset({1, 3}),
        bout,
    ) == {
        "enabled": False,
        "control_trial": True,
        "skip_reason": "Vibrations disabled in GUI (control trial)",
        "mating_selection": [2, 5],
        "mating_selection_basis": "valid_mating_order",
        "bout": {
            "pulse_count": 10,
            "pulse_duration_ms": 500,
            "pauses_between_pulses": True,
            "pause_duration_ms": 500,
            "planned_duration_s": 9.5,
        },
        "post_mating": {
            "configured_enabled": True,
            "enabled": False,
            "delay_after_valid_end_s": 30.0,
            "mating_selection": [1, 3],
            "mating_selection_basis": "finalized_valid_mating_order",
            "validity_gate": "minimum_duration_and_pair_evidence_after_rejoin",
        },
    }

    repeating_metadata = vibration_session_metadata(
        True,
        RepeatingMatingSelection(6, True),
        True,
        30.0,
        RepeatingMatingSelection(6, False),
    )
    assert repeating_metadata["mating_selection"] == {
        "mode": "every_nth",
        "period": 6,
        "description": "every 6th valid mating",
    }
    assert repeating_metadata["post_mating"]["mating_selection"] == {
        "mode": "all_except_every_nth",
        "period": 6,
        "description": "all valid matings except every 6th",
    }

    continuous_metadata = vibration_session_metadata(
        True,
        bout_settings=VibrationBoutSettings(4, 750, False, 0),
    )
    assert continuous_metadata["bout"] == {
        "pulse_count": 4,
        "pulse_duration_ms": 750,
        "pauses_between_pulses": False,
        "pause_duration_ms": 0,
        "planned_duration_s": 3.0,
    }


def test_control_trial_never_dispatches_test_or_scheduled_relay_pulses():
    class Monitor:
        def __init__(self):
            self.skips = []

        def should_trigger_test_punishment(self):
            return True

        def mark_punishment_skipped(self, time_into_mating, reason):
            self.skips.append((time_into_mating, reason))

    class Relay:
        connected = True

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self, *args, **kwargs):
            self.trigger_calls += 1
            return True

    monitor = Monitor()
    relay = Relay()
    logs = []
    control_session = SimpleNamespace(
        session_vibrations_enabled=False,
        mating_monitor=monitor,
        punishment=relay,
        _log=logs.append,
    )

    MainApplication._handle_test_vibration(control_session)
    MainApplication._handle_scheduled_vibration(control_session, 120.0, 360.0)

    assert relay.trigger_calls == 0
    assert monitor.skips == [(120.0, CONTROL_TRIAL_VIBRATION_SKIP_REASON)]
    assert "TEST vibration suppressed: control trial" in logs


def test_enabled_session_dispatches_scheduled_relay_pulse_once():
    class Monitor:
        current_mating = SimpleNamespace(event_id=3)

        def __init__(self):
            self.deliveries = []

        def mark_punishment_delivered(self, time_into_mating, session_time,
                                      stimulus_duration_seconds):
            self.deliveries.append(
                (time_into_mating, session_time, stimulus_duration_seconds)
            )

    class Relay:
        connected = True

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self):
            self.trigger_calls += 1
            return True

        def planned_bout_duration_seconds(self):
            return 9.5

    monitor = Monitor()
    relay = Relay()
    live_session = SimpleNamespace(
        session_vibrations_enabled=True,
        session_vibration_mating_numbers=frozenset({1, 3, 5}),
        mating_monitor=monitor,
        punishment=relay,
        _log=lambda _message: None,
    )

    MainApplication._handle_scheduled_vibration(live_session, 120.0, 360.0)

    assert relay.trigger_calls == 1
    assert monitor.deliveries == [(120.0, 360.0, 9.5)]


def test_unselected_mating_records_skip_without_dispatching_relay():
    class Monitor:
        current_mating = SimpleNamespace(event_id=2)

        def __init__(self):
            self.skips = []

        def mark_punishment_skipped(self, time_into_mating, reason):
            self.skips.append((time_into_mating, reason))

    class Relay:
        connected = True

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self):
            self.trigger_calls += 1
            return True

    monitor = Monitor()
    relay = Relay()
    live_session = SimpleNamespace(
        session_vibrations_enabled=True,
        session_vibration_mating_numbers=frozenset({2, 4}),
        mating_monitor=monitor,
        punishment=relay,
        _log=lambda _message: None,
    )

    MainApplication._handle_scheduled_vibration(live_session, 120.0, 360.0)

    assert relay.trigger_calls == 0
    assert monitor.skips == [(
        120.0,
        "Valid mating #1 not selected for vibration (internal event #2)",
    )]


def test_sixth_valid_mating_uses_valid_order_not_internal_event_id():
    def counted_mating(event_id, start):
        mating = event(event_id, start, start + 600.0)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 97
        return mating

    completed = [
        counted_mating(event_id, index * 1000.0)
        for index, event_id in enumerate((1, 2, 3, 12, 23))
    ]
    current = event(26, 13528.0)
    current.scheduled_punishments = [ScheduledPunishment(480.0)]

    class Monitor:
        current_mating = current
        completed_matings = completed
        discarded_short_matings = [
            event(event_id, 0.0, 30.0)
            for event_id in (
                4, 5, 6, 7, 8, 9, 10, 11,
                13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25,
            )
        ]
        _pending_end = {}

        def __init__(self):
            self.deliveries = []

        def mark_punishment_delivered(self, time_into_mating, session_time,
                                      stimulus_duration_seconds):
            self.deliveries.append(
                (time_into_mating, session_time, stimulus_duration_seconds)
            )

    class Relay:
        connected = True

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self):
            self.trigger_calls += 1
            return True

        def planned_bout_duration_seconds(self):
            return 9.5

    monitor = Monitor()
    relay = Relay()
    logs = []
    live_session = SimpleNamespace(
        session_vibrations_enabled=True,
        session_vibration_mating_numbers=frozenset({6}),
        mating_monitor=monitor,
        punishment=relay,
        _log=logs.append,
    )

    with patched_config(MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70):
        assert current_valid_mating_number(monitor, 120.0) == 6
        MainApplication._handle_scheduled_vibration(
            live_session,
            480.0,
            14008.0,
        )

    assert relay.trigger_calls == 1
    assert monitor.deliveries == [(480.0, 14008.0, 9.5)]
    assert current.scheduled_punishments[0].valid_mating_number == 6
    assert logs == [
        "Punishment triggered at 8.0min into mating for valid mating #6 "
        "(internal event #26)"
    ]


def test_repeating_during_mating_cycle_fires_again_on_valid_mating_twelve():
    completed = []
    for number in range(1, 12):
        mating = event(number * 17, number * 1000.0, number * 1000.0 + 600.0)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 95
        completed.append(mating)

    current = event(225, 12000.0)
    current.scheduled_punishments = [ScheduledPunishment(480.0)]
    deliveries = []

    def record_delivery(
        timepoint,
        session_time,
        stimulus_duration_seconds,
    ):
        deliveries.append(
            (timepoint, session_time, stimulus_duration_seconds)
        )

    monitor = SimpleNamespace(
        current_mating=current,
        completed_matings=completed,
        discarded_short_matings=[],
        _pending_end={},
        mark_punishment_delivered=record_delivery,
    )

    class Relay:
        connected = True

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self):
            self.trigger_calls += 1
            return True

        def planned_bout_duration_seconds(self):
            return 9.5

    relay = Relay()
    live_session = SimpleNamespace(
        session_vibrations_enabled=True,
        session_vibration_mating_numbers=(
            parse_vibration_mating_selection("Every 6")
        ),
        mating_monitor=monitor,
        punishment=relay,
        _log=lambda _message: None,
    )

    with patched_config(
        MIN_VALID_DURATION_SECONDS=240.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        MainApplication._handle_scheduled_vibration(
            live_session,
            480.0,
            12480.0,
        )

    assert relay.trigger_calls == 1
    assert deliveries == [(480.0, 12480.0, 9.5)]
    assert current.scheduled_punishments[0].valid_mating_number == 12


def test_live_count_shows_valid_order_not_inflated_detector_event_number():
    def counted_mating(event_id, start):
        mating = event(event_id, start, start + 600.0)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 95
        return mating

    completed = [
        counted_mating(event_id, index * 1000.0)
        for index, event_id in enumerate((1, 4, 28, 109, 224))
    ]
    monitor = SimpleNamespace(
        mating_counter=225,
        completed_matings=completed,
        discarded_short_matings=[
            event(event_id, 0.0, 30.0)
            for event_id in range(2, 221)
        ],
        _pending_end={},
        current_mating=event(225, 6000.0),
    )

    with patched_config(MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70):
        text = live_valid_mating_count_text(monitor, 240.0)

    assert text == "5 ended | current #6"
    assert "225" not in text

    monitor.current_mating = None
    with patched_config(MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70):
        assert live_valid_mating_count_text(monitor, 240.0) == "5 ended"


def test_after_mating_schedule_uses_finalized_valid_order_and_excludes_sixth():
    def valid_mating(event_id, start):
        mating = event(event_id, start, start + 600.0)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 95
        return mating

    def invalid_mating(event_id, start, duration, evidence):
        mating = event(event_id, start, start + duration)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = evidence
        return mating

    valid = [
        valid_mating(event_id, index * 1000.0)
        for index, event_id in enumerate((1, 2, 3, 12, 23, 26))
    ]
    short_false_event = invalid_mating(6, 500.0, 30.0, 100)
    low_evidence_event = invalid_mating(18, 3500.0, 600.0, 25)
    monitor = SimpleNamespace(
        completed_matings=[
            valid[0],
            short_false_event,
            valid[1],
            valid[2],
            low_evidence_event,
            valid[3],
            valid[4],
            valid[5],
        ]
    )
    logs = []
    live_session = SimpleNamespace(
        mating_monitor=monitor,
        session_vibrations_enabled=True,
        session_post_mating_vibrations_enabled=True,
        session_post_mating_delay_seconds=30.0,
        session_post_mating_vibration_numbers=frozenset({1, 2, 3, 4, 5}),
        _post_mating_processed_ids=set(),
        _log=logs.append,
    )

    with patched_config(
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        assert MainApplication._register_post_mating_vibrations(live_session) == 6
        assert MainApplication._register_post_mating_vibrations(live_session) == 0

    records = [
        (mating.event_id, scheduled)
        for mating in monitor.completed_matings
        for scheduled in mating.scheduled_punishments
        if scheduled.schedule_basis == "mating_end"
    ]
    assert [event_id for event_id, _scheduled in records] == [1, 2, 3, 12, 23, 26]
    assert [scheduled.valid_mating_number for _event_id, scheduled in records] == [
        1, 2, 3, 4, 5, 6,
    ]
    assert all(
        scheduled.due_session_time
        == mating.end_time_session + 30.0
        for mating in valid
        for scheduled in mating.scheduled_punishments
        if scheduled.schedule_basis == "mating_end"
    )
    assert records[-1][1].skipped_reason == (
        "Valid mating number not selected for post-mating vibration"
    )
    assert short_false_event.scheduled_punishments == []
    assert low_evidence_event.scheduled_punishments == []


def test_repeating_cycle_skips_post_mating_pulse_on_every_sixth_valid_mating():
    completed = []
    for number in range(1, 13):
        mating = event(number, number * 1000.0, number * 1000.0 + 600.0)
        mating.pair_evidence_frames = 100
        mating.pair_evidence_present_frames = 95
        completed.append(mating)

    monitor = SimpleNamespace(completed_matings=completed)
    live_session = SimpleNamespace(
        mating_monitor=monitor,
        session_vibrations_enabled=True,
        session_post_mating_vibrations_enabled=True,
        session_post_mating_delay_seconds=30.0,
        session_post_mating_vibration_numbers=(
            parse_vibration_mating_selection("All except every 6")
        ),
        _post_mating_processed_ids=set(),
        _log=lambda _message: None,
    )

    with patched_config(
        MIN_VALID_DURATION_SECONDS=240.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        assert MainApplication._register_post_mating_vibrations(
            live_session
        ) == 12

    records = [
        scheduled
        for mating in completed
        for scheduled in mating.scheduled_punishments
        if scheduled.schedule_basis == "mating_end"
    ]
    assert [scheduled.valid_mating_number for scheduled in records] == list(
        range(1, 13)
    )
    assert [
        scheduled.valid_mating_number
        for scheduled in records
        if scheduled.skipped_reason is None
    ] == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    assert [
        scheduled.valid_mating_number
        for scheduled in records
        if scheduled.skipped_reason
        == "Valid mating number not selected for post-mating vibration"
    ] == [6, 12]


def test_due_after_mating_pulse_holds_auto_stop_until_bout_finishes():
    mating = event(26, 100.0, 700.0)
    mating.pair_evidence_frames = 100
    mating.pair_evidence_present_frames = 95
    observed_stimuli = []
    monitor = SimpleNamespace(
        completed_matings=[mating],
        observe_external_stimulus=lambda session_time, duration: (
            observed_stimuli.append((session_time, duration))
        ),
    )

    class Relay:
        connected = True
        is_punishing = False

        def __init__(self):
            self.trigger_calls = 0

        def trigger_punishment(self):
            self.trigger_calls += 1
            self.is_punishing = True
            return True

        def planned_bout_duration_seconds(self):
            return 9.5

    relay = Relay()
    logs = []
    live_session = bind_gui_methods(
        SimpleNamespace(
            mating_monitor=monitor,
            punishment=relay,
            session_vibrations_enabled=True,
            session_post_mating_vibrations_enabled=True,
            session_post_mating_delay_seconds=30.0,
            session_post_mating_vibration_numbers=frozenset({1}),
            _post_mating_processed_ids=set(),
            _post_mating_deferred_record_ids=set(),
            _post_mating_bout_active=False,
            _log=logs.append,
        ),
        "_register_post_mating_vibrations",
        "_post_mating_records",
    )

    with patched_config(
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        assert live_session._register_post_mating_vibrations() == 1
        assert MainApplication._post_mating_stop_hold_required(
            live_session, 1
        ) is True
        MainApplication._handle_post_mating_vibration(live_session, 730.0)

    scheduled = mating.scheduled_punishments[0]
    assert relay.trigger_calls == 1
    assert scheduled.delivered is True
    assert scheduled.delivery_session_time == 730.0
    assert scheduled.stimulus_duration_seconds == 9.5
    assert observed_stimuli == [(730.0, 9.5)]
    assert live_session._post_mating_bout_active is True
    assert MainApplication._post_mating_stop_hold_required(live_session, 1) is True

    live_session._post_mating_bout_active = False
    assert MainApplication._post_mating_stop_hold_required(live_session, 1) is False


def test_timeline_lists_start_end_and_live_state_for_each_mating():
    completed = event(1, 5.0, 205.0, delivered=True)
    discarded = event(2, 230.0, 250.0, skipped=True)
    pending = event(3, 260.0)
    active = event(4, 280.0)
    monitor = SimpleNamespace(
        completed_matings=[completed],
        discarded_short_matings=[discarded],
        _pending_end={"pending": {"mating": pending, "ended_at": 270.0}},
        _event_map={"active": active},
    )

    with patched_config(
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.0,
    ):
        rows = mating_timeline_rows(monitor)

    assert rows == [
        ("1", "0:05.0", "3:25.0", "Ended | pulse"),
        ("2", "3:50.0", "4:10.0", "Ended, not counted | no pulse"),
        ("3", "4:20.0", "4:30.0", "Checking rejoin"),
        ("4", "4:40.0", "--", "Mating now"),
    ]


if __name__ == "__main__":
    for test_name, test_function in sorted(globals().items()):
        if test_name.startswith("test_"):
            test_function()
            print(f"ok  {test_name}")
    print("all GUI live-status tests passed")
