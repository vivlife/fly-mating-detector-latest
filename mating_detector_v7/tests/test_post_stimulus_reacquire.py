"""Regression test for the post-stimulus split bug.

The bug: a vibration fired ~3 min into a mating physically flings the pair, so the pair-box
reappears farther than the normal same-mating radius. _apply_mating_rejoin used to reject it
as "too far," and the next frame confirmed it as a brand-new mating -- an overcount, a split
mating, and a second vibration fired minutes too late.

The fix: while the mating is still inside its post-stimulus window, widen the rejoin reach to
POST_STIMULUS_REACQUIRE_FL so the displaced pair reconnects instead of splitting. These tests pin
that behavior: it catches the displaced pair in the window, changes nothing outside it, and stays
bounded so two genuinely separate pairs are not glued together.
"""

import datetime
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = ModuleType("cv2")

from mating_detector_v7 import config                       # noqa: E402
from mating_detector_v7.experiment import MatingEvent       # noqa: E402
from mating_detector_v7.monitor import V7MatingMonitor      # noqa: E402


def _bare_monitor(fly_len=30.0):
    """A monitor with only the state _apply_mating_rejoin / _resume_mating read, so we can drive
    the rejoin decision without building the whole detection stack."""
    m = object.__new__(V7MatingMonitor)
    state = dict(
        fly_length=fly_len, _pending_end={}, _pending_ids=set(), _event_map={}, _event_order=[],
        _separation_seen={}, _post_stimulus_rejoin_until={}, _movement_bins={}, _bin_distance_px={},
        _bin_start_session_time={}, _last_positions={}, _mating_blob_anchor={}, _finalized_event_ids=set(),
        frame_count=5000, persistence_gate=SimpleNamespace(is_persistent=lambda _e: True),
        logger=logging.getLogger("test"),
    )
    for k, v in state.items():
        setattr(m, k, v)
    return m


def _rejoined(displacement_fl, session_time, deadline):
    """Set up one ended mating (in _pending_end, post-stimulus armed to `deadline`) and one
    reappearing box displaced `displacement_fl` fly-lengths away; return True if the mating resumed."""
    m = _bare_monitor()
    mating = MatingEvent(1, 100.0, datetime.datetime.now())
    m._pending_end["old"] = {"mating": mating, "centroid": (200.0, 200.0), "ended_at": 1000.0,
                             "rejoin_until": 1000.0 + config.REJOIN_SECONDS}
    m._pending_ids.add("old")
    m._post_stimulus_rejoin_until[mating.event_id] = deadline
    ev = SimpleNamespace(event_id="new", last_centroid=(200.0 + displacement_fl * m.fly_length, 200.0),
                         state=None, confirm_frame=None, confirmed_start_frame=None, start_frame=4990, blob_id=7)
    m._apply_mating_rejoin(SimpleNamespace(active_events=[ev]), session_time)
    return ("old" not in m._pending_end) and ("new" in m._event_map)


def test_displaced_pair_reconnects_inside_the_window():
    # 15 FL is past the normal same-mating radius but inside POST_STIMULUS_REACQUIRE_FL -- the fix.
    assert _rejoined(15.0, session_time=1010.0, deadline=1060.0) is True


def test_no_widening_outside_the_window():
    # Same 15 FL displacement, but the post-stimulus window has passed -> normal (tight) reach, no rejoin.
    assert _rejoined(15.0, session_time=1100.0, deadline=1060.0) is False


def test_widening_is_bounded():
    # 25 FL is beyond POST_STIMULUS_REACQUIRE_FL (20) -> not glued, so a truly separate pair still counts.
    assert _rejoined(25.0, session_time=1010.0, deadline=1060.0) is False


def test_close_reacquire_still_works():
    # A normal small drift inside the window rejoins as it always did.
    assert _rejoined(3.0, session_time=1010.0, deadline=1060.0) is True


def _chained_rebound():
    """Drive TWO dropout/reacquire cycles, the way mating41's true mating 2 actually behaved:
    box drops -> comes back at 8 FL (inside the window) -> drops again -> comes back at 8 FL a hair
    PAST the original deadline. Returns (rearmed_deadline, did_the_second_rebound_rejoin)."""
    m = _bare_monitor()
    mating = MatingEvent(1, 100.0, datetime.datetime.now())
    disp = 8.0 * m.fly_length                     # each rebound lands ~8 FL away (like 7.77 / 8.16)
    D = 1060.0                                     # original post-stimulus deadline (buzz + 60s)
    m._pending_end["e0"] = {"mating": mating, "centroid": (200.0, 200.0), "ended_at": 1040.0,
                            "rejoin_until": max(1040.0 + config.REJOIN_SECONDS, D)}
    m._pending_ids.add("e0")
    m._post_stimulus_rejoin_until[mating.event_id] = D

    # First rebound at t=1050 (inside the window): should rejoin AND re-arm the window to 1050+60.
    ev1 = SimpleNamespace(event_id="e1", last_centroid=(200.0 + disp, 200.0), state=None,
                          confirm_frame=None, confirmed_start_frame=None, start_frame=4990, blob_id=7)
    m._apply_mating_rejoin(SimpleNamespace(active_events=[ev1]), 1050.0)
    rearmed = m._post_stimulus_rejoin_until[mating.event_id]

    # That resumed event now drops again -> back to pending at t=1055.
    m._event_map.pop("e1", None)
    m._pending_end["e1"] = {"mating": mating, "centroid": (200.0 + disp, 200.0), "ended_at": 1055.0,
                            "rejoin_until": max(1055.0 + config.REJOIN_SECONDS, rearmed)}
    m._pending_ids.add("e1")

    # Second rebound at t=1075 -- PAST the original deadline (1060), 8 FL from e1. Only the re-armed
    # window (1110) can catch it. Before this fix it would have been minted as a new mating.
    ev2 = SimpleNamespace(event_id="e2", last_centroid=(200.0 + 2 * disp, 200.0), state=None,
                          confirm_frame=None, confirmed_start_frame=None, start_frame=5990, blob_id=8)
    m._apply_mating_rejoin(SimpleNamespace(active_events=[ev2]), 1075.0)
    second_rejoined = ("e1" not in m._pending_end) and ("e2" in m._event_map)
    return rearmed, second_rejoined


def test_reacquire_rearms_the_window():
    # A reacquire inside the window pushes the deadline out to now + continuity (1050 + 60).
    rearmed, _ = _chained_rebound()
    assert abs(rearmed - (1050.0 + config.POST_STIMULUS_CONTINUITY_SECONDS)) < 1e-6


def test_chained_rebound_past_original_deadline_still_rejoins():
    # The second rebound lands past the ORIGINAL deadline but inside the re-armed one -> one identity,
    # no split, no duplicate vibration. This is the mating41 true-mating-2 failure, fixed.
    _, second_rejoined = _chained_rebound()
    assert second_rejoined is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok  {name}")
    print("all post-stimulus reacquire tests passed")
