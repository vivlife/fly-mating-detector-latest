"""Regression tests for deterministic scheduled-stimulus replay."""

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = types.ModuleType("cv2")

from mating_detector_v7 import config
from mating_detector_v7.detection import FlyDetection, synthetic_pair_from_boxes
from mating_detector_v7.offline_runner import run_monitor_over_frames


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


def pair_box():
    return FlyDetection(
        bbox=(89, 89, 133, 111),
        confidence=0.6,
        center=(111, 100),
        area=968.0,
        track_id=7,
    )


def mating_frames(count=30):
    frames = []
    for frame_index in range(count):
        box = pair_box()
        frames.append((
            frame_index,
            frame_index * 0.1,
            synthetic_pair_from_boxes([box]),
            [box],
        ))
    return frames


def replay_settings():
    return {
        "PAIR_ONLY": True,
        "PERSIST_WINDOW_SECONDS": 1.0,
        "PERSIST_MIN_SECONDS": 0.8,
        "PERSIST_GAP_SECONDS": 0.2,
        "PERSIST_FRACTION": 0.7,
        "END_GRACE_SECONDS": 0.4,
        "REQUIRE_COMOTION": False,
        "MATING_PAIR_CONF": 0.2,
        "MATING_PAIR_SUSTAIN_CONF": 0.2,
        "REJOIN_SECONDS": 10.0,
        "NUM_FLIES": 0,
        "USE_BYTETRACK": True,
        "MIN_VALID_DURATION_SECONDS": 0.0,
        "MIN_VALID_PAIR_EVIDENCE_FRACTION": 0.0,
        "PUNISHMENT_OUTPUTS_ENABLED": False,
        "REQUIRE_LIVE_PAIR_EVIDENCE_FOR_STIMULUS": True,
        "STIMULUS_EVIDENCE_WINDOW_SECONDS": 1.0,
        "STIMULUS_EVIDENCE_MIN_FRACTION": 0.7,
    }


def test_offline_replay_delivers_each_scheduled_stimulus_once():
    with patched_config(**replay_settings()):
        _records, summary = run_monitor_over_frames(
            mating_frames(),
            fly_length_px=30.0,
            pixels_per_mm=10.0,
            fps=10,
            verify_enabled=False,
            punishment_timepoints_minutes=[0.0],
        )

        assert summary["deterministic_stimulus"] is True
        assert summary["n_created_matings"] == 1
        assert summary["punishments_delivered"] == [{
            "app_id": 1,
            "time_into_mating_s": 0.0,
            "session_time_s": 0.7,
            "buzz_frame": 7,
        }]
        punishment = summary["matings"][0]["punishments"][0]
        assert punishment["delivered"] is True
        assert punishment["stimulus_duration_s"] is not None
        assert punishment["hard_lock_until_session_time_s"] is not None
        assert config.PUNISHMENT_OUTPUTS_ENABLED is False


def test_offline_replay_without_schedule_preserves_historical_behavior():
    with patched_config(**replay_settings()):
        _records, summary = run_monitor_over_frames(
            mating_frames(),
            fly_length_px=30.0,
            pixels_per_mm=10.0,
            fps=10,
            verify_enabled=False,
        )

        assert summary["deterministic_stimulus"] is False
        assert summary["punishments_delivered"] == []
        assert config.PUNISHMENT_OUTPUTS_ENABLED is False


def test_observed_live_stimulus_arms_continuity_without_becoming_predicted_output():
    with patched_config(**replay_settings()):
        _records, summary = run_monitor_over_frames(
            mating_frames(),
            fly_length_px=30.0,
            pixels_per_mm=10.0,
            fps=10,
            verify_enabled=False,
            observed_stimulus_frames=[15],
        )

    assert summary["n_created_matings"] == 1
    assert summary["punishments_delivered"] == []
    assert summary["observed_stimulus_frames"] == [15]
    assert summary["observed_stimuli"] == [{
        "app_id": 1,
        "session_time_s": 1.5,
        "buzz_frame": 15,
        "applied": True,
        "skipped_reason": None,
    }]
    assert summary["matings"][0]["punishments"] == []


def test_offline_replay_restores_output_flag_after_frame_error():
    def broken_frames():
        yield mating_frames(1)[0]
        raise RuntimeError("synthetic frame failure")

    with patched_config(**replay_settings()):
        try:
            run_monitor_over_frames(
                broken_frames(),
                fly_length_px=30.0,
                pixels_per_mm=10.0,
                fps=10,
                verify_enabled=False,
                punishment_timepoints_minutes=[0.0],
            )
        except RuntimeError as error:
            assert str(error) == "synthetic frame failure"
        else:
            raise AssertionError("broken frame generator did not raise")

        assert config.PUNISHMENT_OUTPUTS_ENABLED is False


def displaced_pair_box(cx):
    """The pair box, moved horizontally to `cx` (used to place the post-buzz return far from home)."""
    return FlyDetection(
        bbox=(cx - 22, 89, cx + 22, 111),
        confidence=0.6,
        center=(cx, 100),
        area=968.0,
        track_id=7,
    )


def buzz_then_dropout_frames(buzz_frame=15, dropout=6, total=40, displaced_cx=400):
    """One confirmed mating, then (via the runner) a buzz at `buzz_frame`, a detector dropout, and the
    pair returning ~9.6 FL away at `displaced_cx`. The runner blanks the box during the dropout window;
    here we only decide where the box sits before it (home) and after it (displaced)."""
    frames = []
    for frame_index in range(total):
        cx = 111 if frame_index <= buzz_frame + dropout else displaced_cx
        box = displaced_pair_box(cx)
        frames.append((frame_index, frame_index * 0.1,
                       synthetic_pair_from_boxes([box]), [box]))
    return frames


def test_hard_lock_on_holds_mating_through_buzz_dropout_and_displaced_return():
    # Lock ON (shipped default): the buzz arms the hard lock, the injected dropout is ridden over, and
    # the displaced pair reconnects to the same mating -> one count, no split.
    with patched_config(**replay_settings(),
                        STIMULUS_HARD_LOCK_ENABLED=True,
                        POST_STIMULUS_REACQUIRE_FL=20.0):
        _records, summary = run_monitor_over_frames(
            buzz_then_dropout_frames(),
            fly_length_px=30.0,
            pixels_per_mm=10.0,
            fps=10,
            verify_enabled=False,
            punish_at_frames=[15],
            stimulus_dropout_frames=6,
        )
    assert summary["stimulus_hard_lock_enabled"] is True
    assert len(summary["punishments_delivered"]) == 1
    assert summary["injected_dropout_windows"] == [
        {"buzz_frame": 15, "dropout_end_frame": 21, "app_id": 1}
    ]
    assert summary["n_created_matings"] == 1


def test_hard_lock_off_splits_on_the_same_buzz_dropout():
    # Lock OFF + no post-stimulus widening = the pre-fix behavior: the dropout ends the mating and the
    # displaced return is confirmed as a brand-new one -> two counts. This is the split the lock removes.
    with patched_config(**replay_settings(),
                        STIMULUS_HARD_LOCK_ENABLED=False,
                        POST_STIMULUS_REACQUIRE_FL=0.0,
                        POST_STIMULUS_CONTINUITY_SECONDS=0.0):
        _records, summary = run_monitor_over_frames(
            buzz_then_dropout_frames(),
            fly_length_px=30.0,
            pixels_per_mm=10.0,
            fps=10,
            verify_enabled=False,
            punish_at_frames=[15],
            stimulus_dropout_frames=6,
        )
    assert summary["stimulus_hard_lock_enabled"] is False
    assert summary["n_created_matings"] == 2


def test_conf_trace_writes_one_row_per_frame_without_changing_counts():
    # --conf-trace must record every frame (box presence + best confidence + whether a mating is active)
    # while leaving the count identical to a plain run -- it observes, it does not steer the logic.
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "trace.csv"
        with patched_config(**replay_settings()):
            _records, summary = run_monitor_over_frames(
                mating_frames(),
                fly_length_px=30.0,
                pixels_per_mm=10.0,
                fps=10,
                verify_enabled=False,
                conf_trace=csv_path,
            )
        rows = csv_path.read_text().strip().splitlines()
    assert summary["n_created_matings"] == 1
    assert rows[0] == "frame,t,n_boxes,best_conf,present_at_confirm,active_app_id,ended_app_id"
    assert len(rows) == 1 + 30  # header + one row per frame
    body = [r.split(",") for r in rows[1:]]
    assert all(cols[2] == "1" for cols in body)          # one box every frame
    assert all(cols[3] == "0.6" for cols in body)        # at the pair box's confidence
    assert all(cols[4] == "1" for cols in body)          # 0.6 >= the 0.2 confirm floor here


if __name__ == "__main__":
    for test_name, test_function in sorted(globals().items()):
        if test_name.startswith("test_"):
            test_function()
            print(f"ok  {test_name}")
    print("all offline punishment replay tests passed")
