"""Tests for the 5070 Jetson-stimulus replay launcher."""

from pathlib import Path
import tempfile

from tools.replay_jetson_stimuli import (
    build_runner_command,
    comparison_rows,
    load_protocol,
    stimulus_frames,
)


PROTOCOL = Path(__file__).resolve().parent.parent.parent / "tools" / (
    "mating91_93_ground_truth_and_jetson_stimuli.csv"
)


def test_protocol_contains_all_ground_truth_and_physical_stimuli():
    records = load_protocol(PROTOCOL)

    assert [item["start_s"] for item in records["mating91"]["ground_truth"]] == [
        180.0, 1356.0, 1805.0, 2598.0, 3069.0,
    ]
    assert [item["start_s"] for item in records["mating93"]["ground_truth"]] == [
        296.0, 724.0, 1020.0, 1477.0, 1950.0,
    ]
    assert stimulus_frames(records["mating91"], 10) == [3608, 19944, 32633, 36441, 62415]
    assert stimulus_frames(records["mating93"], 10) == [4765, 12042, 21381, 23940, 30251, 39816]


def test_runner_command_keeps_observed_and_predicted_stimuli_separate():
    record = load_protocol(PROTOCOL)["mating91"]
    command = build_runner_command(
        record,
        Path("mating91.mp4"),
        Path("without.engine"),
        Path("summary.json"),
        Path("boxes.jsonl"),
        10,
        32.0,
        0.35,
        False,
    )

    assert "--punish-at" in command
    assert "--observed-stimulus-at-frame" in command
    observed = command[command.index("--observed-stimulus-at-frame") + 1:]
    assert observed == ["3608", "19944", "32633", "36441", "62415"]


def test_comparison_reports_duplicate_jetson_vibration_on_ground_truth_five():
    record = load_protocol(PROTOCOL)["mating93"]
    summary = {
        "matings": [{
            "app_id": 1,
            "lineage_id": 1,
            "tracker_event_history": ["event_415", "event_463"],
            "start_time_s": 1951.0,
            "punishments": [{"delivered": True, "delivery_session_time_s": 2131.0}],
        }],
    }
    rows = comparison_rows(record, summary, tolerance_s=30.0)
    fifth = next(row for row in rows if row["ground_truth_mating"] == 5)

    assert fifth["offline_status"] == "matched"
    assert fifth["jetson_vibration_roles"] == "primary;duplicate"
    assert fifth["tracker_event_history"] == "event_415;event_463"

