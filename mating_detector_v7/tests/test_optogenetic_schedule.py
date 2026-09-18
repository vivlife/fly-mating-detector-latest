"""Regression coverage for valid-order continuous optogenetic schedules."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mating_detector_v7 import config  # noqa: E402
from mating_detector_v7.experiment import MatingEvent  # noqa: E402
from mating_detector_v7.gui import (  # noqa: E402
    MainApplication,
    format_optogenetic_schedule,
    optogenetic_session_metadata,
    parse_optogenetic_schedule,
    parse_optogenetics_setting,
)
from mating_detector_v7.hardware import OptogeneticBlock, OptogeneticController  # noqa: E402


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


class FakeLabel:
    def __init__(self):
        self.values = {}

    def config(self, **values):
        self.values.update(values)


class FakeLightController:
    def __init__(self):
        self.is_active = False
        self.started = []
        self.stop_calls = 0

    def start_light(self, block):
        self.started.append(block.time_seconds)
        self.is_active = True
        return True

    def stop_light(self, force=False):
        self.stop_calls += 1
        self.is_active = False
        return True


class FakeSerial:
    def __init__(self):
        self.is_open = True
        self.commands = []

    def write(self, payload):
        self.commands.append(payload)
        return len(payload)


def completed_event(event_id):
    mating = MatingEvent(event_id, event_id * 300.0, datetime.now())
    mating.end_time_session = mating.start_time_session + 200.0
    mating.duration_seconds = 200.0
    mating.pair_evidence_frames = 100
    mating.pair_evidence_present_frames = 100
    return mating


def bind_optogenetic_methods(session):
    for method_name in (
        "_record_optogenetic_event",
        "_resolve_illuminated_mating",
        "_force_optogenetic_off",
        "_optogenetic_evidence_failure",
        "_apply_optogenetic_on",
        "_process_inactive_optogenetic_mating",
        "_handle_optogenetic_schedule",
    ):
        setattr(
            session,
            method_name,
            MethodType(getattr(MainApplication, method_name), session),
        )
    return session


def make_session(selection=frozenset({6})):
    current = MatingEvent(26, 0.0, datetime.now(), lineage_id=6)
    monitor = SimpleNamespace(
        current_mating=current,
        completed_matings=[completed_event(number) for number in range(1, 6)],
        discarded_short_matings=[],
        _pending_end={},
        _event_map={"tracker-26": current},
        tracker=SimpleNamespace(active_events={"tracker-26": object()}),
        _current_mating_stimulus_evidence_failure=lambda: None,
        _arm_post_stimulus_rejoin_protection=lambda *args, **kwargs: None,
    )
    logs = []
    session = SimpleNamespace(
        optogenetic=FakeLightController(),
        mating_monitor=monitor,
        session_optogenetics_enabled=True,
        session_optogenetic_mating_numbers=selection,
        optogenetic_blocks=parse_optogenetic_schedule("8:on,28:off"),
        session_optogenetic_events=[],
        _optogenetic_transition_states={},
        _optogenetic_interrupted_mating_ids=set(),
        _optogenetic_active_mating_identity=None,
        _optogenetic_active_valid_number=None,
        opto_status_label=FakeLabel(),
        _log=logs.append,
    )
    return bind_optogenetic_methods(session), current, monitor, logs


def test_schedule_parser_uses_minutes_and_has_no_fixed_transition_limit():
    blocks = parse_optogenetic_schedule(
        "0:off, 2:on, 4:off, 6:on, 8:off, 10:on, 12:off, 14:on, 16:off"
    )

    assert len(blocks) == 9
    assert blocks[1].time_seconds == 120.0
    assert blocks[1].light_on is True
    assert format_optogenetic_schedule(blocks).startswith("0 min OFF, 2 min ON")
    assert parse_optogenetics_setting("Yes") is True
    assert parse_optogenetics_setting("No") is False


def test_schedule_parser_rejects_duplicate_or_malformed_transitions():
    for raw in ("8:on,8:off", "eight:on", "8:maybe", "-1:on"):
        try:
            parse_optogenetic_schedule(raw)
        except ValueError:
            continue
        raise AssertionError(f"invalid optogenetic schedule was accepted: {raw!r}")


def test_valid_mating_six_runs_from_eight_to_twenty_eight_minutes():
    session, _mating, _monitor, _logs = make_session()

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        session._handle_optogenetic_schedule(479.9)
        assert session.optogenetic.is_active is False

        session._handle_optogenetic_schedule(480.0)
        assert session.optogenetic.is_active is True
        assert session.optogenetic.started == [480.0]
        assert session.session_optogenetic_events[-1]["valid_mating_number"] == 6
        assert session.session_optogenetic_events[-1]["result"] == "applied"

        session._handle_optogenetic_schedule(1680.0)
        assert session.optogenetic.is_active is False
        assert session.optogenetic.stop_calls == 1
        assert session.session_optogenetic_events[-1]["requested_light_on"] is False
        assert session.session_optogenetic_events[-1]["time_into_mating_s"] == 1680.0


def test_light_forces_off_at_observed_end_and_resumes_only_same_rejoined_mating():
    session, mating, monitor, _logs = make_session()

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        session._handle_optogenetic_schedule(480.0)
        monitor.tracker.active_events = {}
        monitor._event_map = {}
        monitor._pending_end = {
            "tracker-26": {"mating": mating, "ended_at": 600.0}
        }

        session._handle_optogenetic_schedule(600.0)
        assert session.optogenetic.is_active is False
        assert id(mating) in session._optogenetic_interrupted_mating_ids
        assert session.session_optogenetic_events[-1]["reason"] == (
            "Mating ended; fail-safe light shutoff"
        )

        monitor._pending_end = {}
        monitor._event_map = {"tracker-27": mating}
        monitor.tracker.active_events = {"tracker-27": object()}
        monitor.current_mating = mating
        session._handle_optogenetic_schedule(620.0)

        assert session.optogenetic.is_active is True
        assert session.optogenetic.started == [480.0, 480.0]
        assert session.session_optogenetic_events[-1]["reason"] == (
            "Same mating rejoined during its ON interval"
        )


def test_unselected_valid_mating_never_turns_on():
    session, _mating, _monitor, _logs = make_session(selection=frozenset({5}))

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        session._handle_optogenetic_schedule(480.0)

    assert session.optogenetic.is_active is False
    assert session.optogenetic.started == []
    assert session.session_optogenetic_events[-1]["result"] == "skipped"


def test_summary_metadata_records_valid_order_schedule_and_decisions():
    blocks = parse_optogenetic_schedule("8:on,28:off")
    event = {"result": "applied", "requested_light_on": True}

    metadata = optogenetic_session_metadata(
        True,
        frozenset({2, 6}),
        blocks,
        [event],
        light_active=True,
    )

    assert metadata["mating_selection"] == [2, 6]
    assert metadata["mating_selection_basis"] == "valid_mating_order"
    assert metadata["end_behavior"] == "force_off_at_observed_mating_end"
    assert metadata["schedule"][0]["time_into_mating_min"] == 8.0
    assert metadata["schedule"][1]["light_on"] is False
    assert metadata["events"] == [event]
    assert metadata["light_active"] is True


def test_controller_claims_state_only_after_serial_write_and_force_off_writes():
    serial_port = FakeSerial()
    controller = OptogeneticController(serial_port)
    on_block = OptogeneticBlock(480.0, True)

    assert controller.start_light(on_block) is True
    assert controller.is_active is True
    assert controller.stop_light(force=True) is True
    assert controller.is_active is False
    assert controller.stop_light(force=True) is True
    assert serial_port.commands == [b"3", b"2", b"2"]

    serial_port.is_open = False
    assert controller.start_light(on_block) is False
    assert controller.is_active is False


def test_repeated_failed_mating_end_off_is_coalesced_but_keeps_retrying():
    class RefusingOffController(FakeLightController):
        def stop_light(self, force=False):
            self.stop_calls += 1
            return False

    session, mating, monitor, _logs = make_session()
    session.optogenetic = RefusingOffController()
    session.optogenetic.is_active = True
    session._optogenetic_active_mating_identity = id(mating)
    session._optogenetic_active_valid_number = 6
    session.optogenetic_blocks = []
    monitor.current_mating = None
    monitor._event_map = {}
    monitor.tracker.active_events = {}
    monitor._pending_end = {
        "tracker-26": {"mating": mating, "ended_at": 600.0}
    }

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        for frame_index in range(100):
            session._handle_optogenetic_schedule(600.0 + frame_index / 10.0)

    assert session.optogenetic.stop_calls == 100
    assert len(session.session_optogenetic_events) == 1
    failure = session.session_optogenetic_events[0]
    assert failure["result"] == "failed"
    assert failure["repeat_count"] == 100
    assert failure["first_session_time_s"] == 600.0
    assert failure["latest_session_time_s"] == 609.9


def test_failed_scheduled_off_is_recorded_and_retried_until_applied():
    class RecoveringOffController(FakeLightController):
        def __init__(self):
            super().__init__()
            self.refuse_off = True

        def stop_light(self, force=False):
            self.stop_calls += 1
            if self.refuse_off:
                return False
            self.is_active = False
            return True

    session, mating, _monitor, _logs = make_session()
    session.optogenetic = RecoveringOffController()
    session.optogenetic.is_active = True
    session._optogenetic_active_mating_identity = id(mating)
    session._optogenetic_active_valid_number = 6
    session._optogenetic_transition_states[(id(mating), 0)] = "applied"

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        session._handle_optogenetic_schedule(1680.0)
        session._handle_optogenetic_schedule(1680.1)

        assert session._optogenetic_transition_states[(id(mating), 1)] == "failed"
        assert len(session.session_optogenetic_events) == 1
        failure = session.session_optogenetic_events[0]
        assert failure["requested_light_on"] is False
        assert failure["result"] == "failed"
        assert failure["transition_index"] == 1
        assert failure["repeat_count"] == 2

        session.optogenetic.refuse_off = False
        session._handle_optogenetic_schedule(1680.2)

    assert session._optogenetic_transition_states[(id(mating), 1)] == "applied"
    assert session.optogenetic.is_active is False
    assert [event["result"] for event in session.session_optogenetic_events] == [
        "failed",
        "applied",
    ]


def test_mating_end_off_resolves_the_illuminated_mating_not_new_current_mating():
    session, illuminated, monitor, _logs = make_session(selection=None)

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        session._handle_optogenetic_schedule(480.0)

        replacement = MatingEvent(99, 700.0, datetime.now(), lineage_id=99)
        monitor.current_mating = replacement
        monitor._pending_end = {
            "tracker-26": {"mating": illuminated, "ended_at": 690.0}
        }
        monitor._event_map = {"tracker-99": replacement}
        monitor.tracker.active_events = {"tracker-99": object()}

        session._handle_optogenetic_schedule(700.0)

    off_event = session.session_optogenetic_events[-1]
    assert off_event["requested_light_on"] is False
    assert off_event["event_id"] == illuminated.event_id
    assert id(illuminated) in session._optogenetic_interrupted_mating_ids
    assert id(replacement) not in session._optogenetic_interrupted_mating_ids


def test_monitor_helper_exception_records_once_and_forces_light_off():
    session, mating, monitor, _logs = make_session()

    def fail_rejoin_helper(*_args, **_kwargs):
        raise RuntimeError("rejoin helper failed")

    monitor._arm_post_stimulus_rejoin_protection = fail_rejoin_helper

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        for frame_index in range(100):
            session._handle_optogenetic_schedule(480.0 + frame_index / 10.0)

    assert session.optogenetic.started == [480.0]
    assert session.optogenetic.stop_calls == 1
    assert session.optogenetic.is_active is False
    assert session._optogenetic_transition_states[(id(mating), 0)] == "failed"
    assert [
        (event["requested_light_on"], event["result"])
        for event in session.session_optogenetic_events
    ] == [(True, "applied"), (False, "applied")]


def test_on_transition_state_distinguishes_evidence_skip_from_hardware_failure():
    class RefusingOnController(FakeLightController):
        def start_light(self, block):
            self.started.append(block.time_seconds)
            return False

    failed_session, failed_mating, _monitor, _logs = make_session()
    failed_session.optogenetic = RefusingOnController()

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        failed_session._handle_optogenetic_schedule(480.0)

    assert failed_session.session_optogenetic_events[-1]["result"] == "failed"
    assert failed_session._optogenetic_transition_states[
        (id(failed_mating), 0)
    ] == "failed"

    skipped_session, skipped_mating, skipped_monitor, _logs = make_session()
    skipped_monitor._current_mating_stimulus_evidence_failure = (
        lambda: "Pair evidence missing at scheduled time"
    )

    with patched_config(
        PUNISHMENT_OUTPUTS_ENABLED=True,
        REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS=True,
        MIN_VALID_DURATION_SECONDS=120.0,
        MIN_VALID_PAIR_EVIDENCE_FRACTION=0.70,
    ):
        skipped_session._handle_optogenetic_schedule(480.0)

    assert skipped_session.session_optogenetic_events[-1]["result"] == "skipped"
    assert skipped_session._optogenetic_transition_states[
        (id(skipped_mating), 0)
    ] == "skipped"
