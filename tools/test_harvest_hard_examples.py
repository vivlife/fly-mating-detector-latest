"""Tests for the hard-example harvester's decision logic (no model/video needed).

Covers the part that decides training signal -- classify_frame -- plus the ground-truth parsing and the
timestamped-filename matching, since those are where a silent mistake would quietly corrupt the retrain set.
"""

import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harvest_hard_examples as H  # noqa: E402

STRONG, FP = 0.35, 0.25


def test_inside_and_silent_is_a_blackout():
    # true mating, model saw nothing -> the bucket a plain low-conf harvest misses.
    assert H.classify_frame(inside=True, has_detection=False, best_conf=0.0, strong=STRONG, fp_conf=FP) \
        == "blackouts"


def test_inside_and_weak_is_a_hard_positive():
    assert H.classify_frame(inside=True, has_detection=True, best_conf=0.20, strong=STRONG, fp_conf=FP) \
        == "hard_positives"


def test_inside_and_strong_is_skipped():
    # model already confident and correct -> teaches nothing.
    assert H.classify_frame(inside=True, has_detection=True, best_conf=0.90, strong=STRONG, fp_conf=FP) is None


def test_outside_and_firing_is_a_hard_negative():
    assert H.classify_frame(inside=False, has_detection=True, best_conf=0.40, strong=STRONG, fp_conf=FP) \
        == "hard_negatives"


def test_outside_and_weak_below_fp_is_skipped():
    # a faint blip outside every mating, below the FP floor -> not worth mining.
    assert H.classify_frame(inside=False, has_detection=True, best_conf=0.10, strong=STRONG, fp_conf=FP) is None


def test_outside_and_silent_is_skipped():
    assert H.classify_frame(inside=False, has_detection=False, best_conf=0.0, strong=STRONG, fp_conf=FP) is None


def test_to_seconds_formats():
    assert H._to_seconds("1:07:34") == 4054.0
    assert H._to_seconds("07:34") == 454.0
    assert H._to_seconds("452") == 452.0
    assert H._to_seconds("x") is None
    assert H._to_seconds("") is None


def test_ground_truth_and_prefix_match():
    with tempfile.TemporaryDirectory() as d:
        gt_path = os.path.join(d, "gt.csv")
        with open(gt_path, "w") as f:
            f.write("some_title_row,,,\n")                       # Excel preamble the parser must skip
            f.write("video_filename,n_true,m1s,m1e,m2s,m2e\n")
            f.write("mating4,1,0:00:10,0:05:00,x,x\n")
            f.write("mating45,1,0:02:03,0:17:05,x,x\n")
        gt = H.load_ground_truth(gt_path)
        assert set(gt) == {"mating4", "mating45"}
        assert gt["mating45"] == [(123.0, 1025.0)]

        # timestamped files: exact-or-prefix, and mating4 must NOT grab mating45's file.
        for name in ["mating4_20260101_000000.mp4", "mating45_20260714_125354.mp4"]:
            open(os.path.join(d, name), "w").close()
        assert H.find_video(d, "mating45").endswith("mating45_20260714_125354.mp4")
        assert H.find_video(d, "mating4").endswith("mating4_20260101_000000.mp4")
        assert H.find_video(d, "mating9") is None                # no match, no false grab


def test_periodic_coverage_uses_midpoints_and_keeps_mating_identity():
    targets = list(H.periodic_coverage_targets([(100.0, 170.0), (200.0, 210.0)], 30.0))
    assert targets == [
        (1, 100.0, 170.0, 115.0),
        (1, 100.0, 170.0, 145.0),
        (2, 200.0, 210.0, 205.0),
    ]


def test_periodic_coverage_disabled_or_invalid_intervals_are_empty():
    assert list(H.periodic_coverage_targets([(0.0, 100.0)], 0.0)) == []
    assert list(H.periodic_coverage_targets([(10.0, 10.0), (20.0, 19.0)], 30.0)) == []


def test_blackout_repair_removes_only_empty_labels():
    with tempfile.TemporaryDirectory() as directory:
        bucket = os.path.join(directory, "blackouts")
        os.makedirs(bucket)
        old_image = os.path.join(bucket, "mating45_0-30-00.jpg")
        old_label = os.path.join(bucket, "mating45_0-30-00.txt")
        labeled_image = os.path.join(bucket, "mating45_0-31-00.jpg")
        labeled_label = os.path.join(bucket, "mating45_0-31-00.txt")
        open(old_image, "wb").close()
        open(old_label, "w").close()
        open(labeled_image, "wb").close()
        with open(labeled_label, "w") as handle:
            handle.write("0 0.5 0.5 0.2 0.2\n")

        result = H.repair_unlabeled_positive_bucket(directory, "blackouts")

        assert result == {"repaired": 1, "already_unlabeled": 0, "hand_labeled": 1}
        assert not os.path.exists(old_image)
        assert not os.path.exists(old_label)
        assert os.path.isfile(os.path.join(bucket, "UNLABELED_mating45_0-30-00.jpg"))
        assert os.path.isfile(labeled_image)
        with open(labeled_label) as handle:
            assert handle.read() == "0 0.5 0.5 0.2 0.2\n"


def test_blackout_repair_is_idempotent():
    with tempfile.TemporaryDirectory() as directory:
        bucket = os.path.join(directory, "blackouts")
        os.makedirs(bucket)
        image = os.path.join(bucket, "UNLABELED_mating45_0-30-00.jpg")
        open(image, "wb").close()

        first = H.repair_unlabeled_positive_bucket(directory, "blackouts")
        second = H.repair_unlabeled_positive_bucket(directory, "blackouts")

        assert first["already_unlabeled"] == 1
        assert second["already_unlabeled"] == 1
        assert os.path.isfile(image)


def test_periodic_coverage_resume_skips_completed_targets():
    class FakeCapture:
        def __init__(self, _path):
            self.frame_index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == fake_cv2.CAP_PROP_FPS:
                return 10.0
            if prop == fake_cv2.CAP_PROP_FRAME_COUNT:
                return 400
            return 0

        def set(self, _prop, value):
            self.frame_index = int(value)

        def read(self):
            return True, f"frame-{self.frame_index}".encode()

        def release(self):
            return None

    def fake_imwrite(path, frame):
        with open(path, "wb") as handle:
            handle.write(frame)
        return True

    fake_cv2 = SimpleNamespace(
        VideoCapture=FakeCapture,
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_POS_FRAMES=3,
        imwrite=fake_imwrite,
    )
    previous_cv2 = sys.modules.get("cv2")
    sys.modules["cv2"] = fake_cv2
    try:
        with tempfile.TemporaryDirectory() as directory:
            open(os.path.join(directory, "mating41.mp4"), "wb").close()
            output = os.path.join(directory, "harvest")
            args = SimpleNamespace(
                coverage_spacing=10.0,
                dry_run=False,
                out=output,
                resume=False,
                video_dir=directory,
            )
            ground_truth = {"mating41": [(5.0, 35.0)]}

            first = H.harvest_periodic_coverage(args, ground_truth, set())
            args.resume = True
            second = H.harvest_periodic_coverage(args, ground_truth, set())

            assert first["new"] == 3
            assert second["new"] == 0
            assert second["existing"] == 3
            coverage_dir = os.path.join(output, "mating_coverage")
            assert len([name for name in os.listdir(coverage_dir) if name.endswith(".jpg")]) == 3
    finally:
        if previous_cv2 is None:
            del sys.modules["cv2"]
        else:
            sys.modules["cv2"] = previous_cv2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok  {name}")
    print("all harvester tests passed")
