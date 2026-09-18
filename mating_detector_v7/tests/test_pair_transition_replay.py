"""Tests for the Control3, mating91, and mating93 pair-transition comparison."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools.compare_pair_transition_replays import (
    CALIBRATED_FLY_LENGTHS,
    DEFAULT_PAIR_CONF,
    live_environment,
    load_schedules,
    match_events,
    parse_args,
    runner_command,
)
from tools.replay_jetson_stimuli import load_protocol, stimulus_frames


PROTOCOL = Path(__file__).resolve().parent.parent.parent / "tools" / (
    "pair_transition_control3_mating91_93_protocol.csv"
)


def test_protocol_contains_control3_and_both_duplicate_vibration_clips():
    records = load_protocol(PROTOCOL)

    assert list(records) == ["control3", "mating91", "mating93"]
    assert [item["start_s"] for item in records["control3"]["ground_truth"]] == [
        620.0, 1614.0, 2304.0, 3190.0, 4403.0,
        5283.0, 7425.0, 8956.0, 9319.0, 9532.0,
    ]
    assert stimulus_frames(records["control3"], 10) == []
    assert stimulus_frames(records["mating91"], 10) == [
        3608, 19944, 32633, 36441, 62415,
    ]
    assert stimulus_frames(records["mating93"], 10) == [
        4765, 12042, 21381, 23940, 30251, 39816,
    ]
    assert CALIBRATED_FLY_LENGTHS == {
        "control3": 33.6,
        "mating91": 31.210254725009854,
        "mating93": 28.999310336626973,
    }


def test_only_stimulus_clips_schedule_predicted_three_minute_output():
    schedules = load_schedules(PROTOCOL)

    assert "control3" not in schedules
    assert schedules["mating91"] == [3.0]
    assert schedules["mating93"] == [3.0]


def test_transition_profile_changes_handoff_only_and_keeps_validity_floor():
    baseline = live_environment(0.35, "stable_baseline")
    transition = live_environment(0.35, "transition_handoff")

    assert baseline["FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF"] == "0"
    assert transition["FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF"] == "1"
    assert transition["FLY_MATING_PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL"] == "8"
    assert baseline["FLY_MATING_MIN_VALID_DURATION_S"] == "120"
    assert transition["FLY_MATING_MIN_VALID_DURATION_S"] == "120"
    assert DEFAULT_PAIR_CONF == 0.35
    arguments = parse_args([
        "--protocol", str(PROTOCOL),
        "--video-dir", ".",
        "--model", "WITHOUT.pt",
        "--out", "results",
    ])
    assert arguments.pair_conf == 0.35


def test_control_command_has_no_predicted_or_observed_stimulus():
    record = load_protocol(PROTOCOL)["control3"]
    command = runner_command(
        record,
        Path("control3.mp4"),
        Path("WITHOUT.pt"),
        Path("control3.jsonl"),
        Path("control3_summary.json"),
        10,
        CALIBRATED_FLY_LENGTHS["control3"],
        0.35,
        [],
        False,
    )

    assert "--punish-at" not in command
    assert "--observed-stimulus-at-frame" not in command


def test_match_score_reports_one_transition_without_inventing_a_match():
    record = {
        "video_key": "example",
        "ground_truth": [
            {"mating": 1, "start_s": 100.0},
            {"mating": 2, "start_s": 300.0},
        ],
    }
    summary = {
        "matings": [
            {
                "app_id": 1,
                "start_time_s": 101.0,
                "end_time_s": 300.0,
                "end_method": "transition",
                "punishments": [],
            },
            {
                "app_id": 2,
                "start_time_s": 500.0,
                "end_time_s": 700.0,
                "end_method": "box",
                "punishments": [{"delivered": True}],
            },
        ],
        "observed_stimuli": [{"applied": True}],
    }

    rows, score = match_events(record, summary, tolerance_s=30.0)

    assert [row["status"] for row in rows] == ["matched", "missed", "false_positive"]
    assert score == {
        "ground_truth_count": 2,
        "predicted_count": 2,
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "transition_ends": 1,
        "delivered_vibrations": 1,
        "observed_stimuli_applied": 1,
    }
