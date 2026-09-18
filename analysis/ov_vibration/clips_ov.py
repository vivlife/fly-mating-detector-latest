#!/usr/bin/env python3
"""Turn each diagnosed failure window into an exact (video segment, timestamp) to harvest.

Session time -> segment file + offset inside that file, using the summary's own
video_segments table rather than assuming every segment is exactly 3 h.
"""

from __future__ import annotations

import glob
import json
import os

from diagnose_ov import fmt

OVLOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ovlogs")

# (session, label, start_session_s, end_session_s, why)
WINDOWS = [
    ("ov5", "BLIND  true#11", 17755, 18714, "model lost the pair 2:12 + 0:58 + 0:39; record died at 5:35 -> no buzz"),
    ("ov6", "BLIND  true#9",  20281, 21083, "model lost the pair 1:22 + 1:17; 3 records over one mating"),
    ("ov7", "BLIND  true#5",   8662,  9606, "1:46 blackout split the mating -> +1 count, buzz at 15:45"),
    ("ov5", "BLIND  true#14", 25521, 26108, "0:36 blackout, 2 records"),
    ("ov2", "BLIND  true#6",  10684, 11675, "0:32 blackout, 2 records"),
    ("ov6", "PHANTOM ev17",   17380, 17712, "5:33 counted mating with no true mating under it (evidence 0.90)"),
    ("ov6", "PHANTOM ev25",   29289, 30071, "13:03 counted mating with no true mating under it (evidence 0.76)"),
]


def segments(session: str):
    matches = glob.glob(os.path.join(OVLOGS, f"{session}_*_summary.json"))
    with open(matches[0]) as handle:
        return json.load(handle)["video_segments"]


def locate(session: str, session_s: float) -> str:
    for segment in segments(session):
        if segment["start_session_s"] <= session_s < segment["end_session_s"]:
            offset = session_s - segment["start_session_s"]
            return f"{os.path.basename(segment['path'])} @ {fmt(offset)}"
    return f"(past the last segment, session {fmt(session_s)})"


def main() -> None:
    print("FRAMES TO HARVEST -- exact video file and timestamp for every diagnosed failure\n")
    for session, label, start, end, why in WINDOWS:
        print(f"{session}  {label}")
        print(f"    from : {locate(session, start)}")
        print(f"    to   : {locate(session, end)}")
        print(f"    why  : {why}")
        print()


if __name__ == "__main__":
    main()
