"""Regression coverage for the three-video 5070 satiety self-validator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import validate_satiety_5070 as validator
from tools.validate_satiety_5070 import (
    LOGIC_FAILURE,
    MODEL_FAILURE,
    load_protocol,
    recommendation,
    runner_command,
    score_video,
    validation_environment,
)


PROTOCOL = Path(__file__).resolve().parent.parent.parent / "tools" / (
    "satiety_5070_ground_truth.csv"
)


def present_trace(end_s, absent_ranges=()):
    rows = []
    frame_count = round(end_s * 10)
    for frame_index in range(frame_count + 1):
        time_s = frame_index / 10.0
        present = not any(start <= time_s <= end for start, end in absent_ranges)
        rows.append({
            "frame": frame_index,
            "t": time_s,
            "present": int(present),
            "best_conf": 0.8 if present else None,
        })
    return rows


def base_record(**overrides):
    record = {
        "video_key": "example",
        "video_filename": "example.mp4",
        "condition_minutes": 3.0,
        "fly_length_px": 30.0,
        "declared_true_count": 1,
        "ground_truth_complete": True,
        "truths": [{
            "mating_number": 1,
            "start_s": 10.0,
            "end_s": 300.0,
            "expected_stimulus": "deliver",
            "expected_stimulus_s": 190.0,
            "annotation": "",
            "source_workbook": "test.xlsx",
            "source_row": 2,
        }],
        "false_markers": [],
        "observed_stimuli_s": [],
    }
    record.update(overrides)
    return record


def event(
    app_id,
    start_s,
    end_s,
    delivery_s=None,
    skipped_reason="Mating ended before punishment time",
):
    return {
        "app_id": app_id,
        "start_time_s": start_s,
        "end_time_s": end_s,
        "max_persistence": 1.0,
        "punishments": [{
            "delivered": delivery_s is not None,
            "delivery_session_time_s": delivery_s,
            "skipped_reason": (
                None if delivery_s is not None
                else skipped_reason
            ),
        }],
    }


def test_protocol_uses_exact_real_video_names_and_annotation_semantics():
    records = load_protocol(PROTOCOL)

    assert list(records) == ["9_8min", "mating89", "26_8min"]
    assert records["9_8min"]["video_filename"] == (
        "9_8min_20260720_185701_026657.mp4"
    )
    assert records["9_8min"]["ground_truth_complete"] is False
    assert records["9_8min"]["declared_true_count"] == 3
    assert len(records["9_8min"]["truths"]) == 1
    assert records["9_8min"]["false_markers"][0]["start_s"] == 2764.0
    assert records["9_8min"]["false_markers"][0][
        "linked_observed_stimulus_s"
    ] == 3255.274663

    assert records["mating89"]["video_filename"] == (
        "mating89_20260720_150730_151663.mp4"
    )
    assert len(records["mating89"]["truths"]) == 6
    assert records["mating89"]["truths"][-1]["end_s"] is None
    assert records["mating89"]["truths"][-1]["expected_stimulus"] == "deliver"

    assert records["26_8min"]["video_filename"] == (
        "26_8min_20260721_123121_771046.mp4"
    )
    assert len(records["26_8min"]["truths"]) == 5
    fourth = records["26_8min"]["truths"][3]
    assert fourth["start_s"] == 3606.0
    assert fourth["end_s"] == 4330.0
    assert fourth["expected_stimulus"] == "deliver"
    assert fourth["expected_stimulus_s"] == 4086.0


def test_validator_uses_exact_pair_transition_profile():
    environment = validation_environment()

    assert environment["FLY_MATING_PAIR_CONF"] == "0.35"
    assert environment["FLY_MATING_PAIR_SUSTAIN_CONF"] == "0.35"
    assert environment["FLY_MATING_PAIR_ONLY_TRANSITION_HANDOFF"] == "1"
    assert environment["FLY_MATING_PAIR_ONLY_TRANSITION_MIN_DISTANCE_FL"] == "8"
    assert environment["FLY_MATING_YOLO_DEVICE"] == "0"


def test_runner_command_uses_engine_and_replays_physical_stimuli():
    record = base_record(observed_stimuli_s=[50.04, 90.06])
    command = runner_command(
        record,
        Path("example.mp4"),
        Path("without_hn_5070.engine"),
        Path("cache.jsonl"),
        Path("trace.csv"),
        Path("summary.json"),
        using_cache=False,
    )

    assert command[0] == sys.executable
    assert "without_hn_5070.engine" in command
    assert "--punish-at" in command
    observed_index = command.index("--observed-stimulus-at-frame")
    assert command[observed_index + 1:] == ["500", "901"]


def test_run_video_executes_the_uncached_engine_path(tmp_path, monkeypatch):
    video = tmp_path / "example.mp4"
    model = tmp_path / "without_hn_5070.engine"
    video.write_bytes(b"video")
    model.write_bytes(b"engine")
    record = base_record(video_filename=video.name)

    def fake_run(command, **_kwargs):
        summary = Path(command[command.index("--summary") + 1])
        trace = Path(command[command.index("--conf-trace") + 1])
        summary.write_text('{"matings": []}\n', encoding="utf-8")
        trace.write_text(
            "frame,t,n_boxes,best_conf,present_at_confirm,active_app_id,ended_app_id\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(validator.subprocess, "run", fake_run)

    summary, trace_path, selected_video, model_hash = validator.run_video(
        record, tmp_path, model, tmp_path / "results", force_inference=False
    )

    assert summary == {"matings": []}
    assert trace_path.is_file()
    assert selected_video == video
    assert model_hash == validator.sha256_file(model)


def test_false_fire_reproduced_by_engine_recommends_retraining():
    record = base_record(
        truths=[],
        declared_true_count=0,
        false_markers=[{
            "start_s": 100.0,
            "expected_stimulus": "must_not_deliver",
            "linked_observed_stimulus_s": 580.0,
            "annotation": "known false fire",
            "source_workbook": "test.xlsx",
            "source_row": 2,
        }],
    )
    summary = {
        "matings": [event(1, 105.0, 700.0, 585.0)],
        "punishments_delivered": [{"app_id": 1, "session_time_s": 585.0}],
    }

    rows, video_summary = score_video(
        record, summary, present_trace(720.0), video_end_s=720.0
    )

    assert rows[0]["event_status"] == "false_positive_reproduced"
    assert rows[0]["diagnosis"] == MODEL_FAILURE
    assert video_summary["false_vibrations"] == 1
    assert recommendation(set(video_summary["issue_categories"])) == (
        "RETRAIN_MODEL_BEFORE_MORE_LOGIC_TUNING"
    )


def test_detector_dropout_split_recommends_retraining():
    summary = {
        "matings": [
            event(1, 10.0, 120.0),
            event(2, 150.0, 300.0),
        ],
        "punishments_delivered": [],
    }
    trace = present_trace(320.0, absent_ranges=[(121.0, 149.0)])

    rows, video_summary = score_video(
        base_record(), summary, trace, video_end_s=320.0
    )

    assert rows[0]["event_status"] == "split"
    assert rows[0]["diagnosis"] == MODEL_FAILURE
    assert rows[0]["stimulus_status"] == "missed"
    assert video_summary["split_true_matings"] == 1


def test_sustained_due_evidence_without_output_recommends_code_tuning():
    summary = {
        "matings": [event(1, 10.0, 300.0, skipped_reason=None)],
        "punishments_delivered": [],
    }

    rows, video_summary = score_video(
        base_record(), summary, present_trace(320.0), video_end_s=320.0
    )

    assert rows[0]["event_status"] == "matched"
    assert rows[0]["stimulus_status"] == "missed"
    assert rows[0]["diagnosis"] == LOGIC_FAILURE
    assert recommendation(set(video_summary["issue_categories"])) == "TWEAK_CODE"


def test_live_pair_evidence_skip_recommends_retraining_despite_other_boxes():
    summary = {
        "matings": [
            event(
                1,
                10.0,
                300.0,
                skipped_reason="No current live pair evidence at scheduled time",
            )
        ],
        "punishments_delivered": [],
    }

    rows, video_summary = score_video(
        base_record(), summary, present_trace(320.0), video_end_s=320.0
    )

    assert rows[0]["diagnosis"] == MODEL_FAILURE
    assert recommendation(set(video_summary["issue_categories"])) == (
        "RETRAIN_MODEL_BEFORE_MORE_LOGIC_TUNING"
    )


def test_second_delivery_from_split_event_is_counted_as_false():
    summary = {
        "matings": [
            event(1, 10.0, 120.0, 190.0),
            event(2, 150.0, 300.0, 240.0),
        ],
        "punishments_delivered": [
            {"app_id": 1, "session_time_s": 190.0},
            {"app_id": 2, "session_time_s": 240.0},
        ],
    }

    rows, video_summary = score_video(
        base_record(), summary, present_trace(320.0), video_end_s=320.0
    )

    assert video_summary["correct_vibrations"] == 1
    assert video_summary["false_vibrations"] == 1
    extra = [row for row in rows if row["record_type"] == "unmatched_delivery"]
    assert len(extra) == 1
    assert extra[0]["predicted_stimulus_s"] == 240.0
    assert extra[0]["diagnosis"] == MODEL_FAILURE


def test_one_event_spanning_two_truths_is_reported_as_a_logic_merge():
    truths = [
        {
            "mating_number": 1,
            "start_s": 10.0,
            "end_s": 100.0,
            "expected_stimulus": "deliver",
            "expected_stimulus_s": 70.0,
            "annotation": "",
            "source_workbook": "test.xlsx",
            "source_row": 2,
        },
        {
            "mating_number": 2,
            "start_s": 150.0,
            "end_s": 280.0,
            "expected_stimulus": "deliver",
            "expected_stimulus_s": 210.0,
            "annotation": "",
            "source_workbook": "test.xlsx",
            "source_row": 2,
        },
    ]
    spanning_event = event(1, 10.0, 280.0, 70.0)
    spanning_event["punishments"].append({
        "delivered": True,
        "delivery_session_time_s": 210.0,
        "skipped_reason": None,
    })
    trace = present_trace(300.0, absent_ranges=[(101.0, 149.0)])

    rows, video_summary = score_video(
        base_record(truths=truths, declared_true_count=2),
        {
            "matings": [spanning_event],
            "punishments_delivered": [],
        },
        trace,
        video_end_s=300.0,
    )

    assert [row["event_status"] for row in rows] == ["merged", "merged"]
    assert all(LOGIC_FAILURE in row["diagnosis"] for row in rows)
    assert video_summary["merged_event_groups"] == 1
    assert recommendation(set(video_summary["issue_categories"])) == "TWEAK_CODE"
