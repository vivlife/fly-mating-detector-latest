#!/usr/bin/env python3
"""Render an annotated review video from an offline run.

The clean overlay shows the count, current lifecycle state, confirmation progress,
and end countdown. Candidate pair boxes are orange; confirmed matings are green.
Individual fly tracks are drawn as faint points so they do not obscure the mating
box. A metrics style is also available for debugging frame-level evidence.

``offline_runner`` imports this module only when ``--save-video`` is requested,
which keeps ordinary report replays independent of video rendering.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import cv2

from . import config

GREEN = (60, 200, 60)
ORANGE = (0, 165, 255)
RED = (50, 50, 230)
GRAY = (150, 150, 150)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PANEL_BG = (28, 28, 28)
PURPLE = (190, 70, 170)     # the mating-pair detection box (BGR)
LILAC = (210, 150, 205)     # purple-ish text for the confidence line
CYAN = (220, 190, 90)       # individual fly boxes (two-model only)
YELLOW = (60, 220, 230)     # the two member flies the program is tracking as the pair
AMBER = (0, 190, 255)       # a mating being detected but not yet counted (clean style)


def _text(img, s, org, color=WHITE, scale=0.5, thick=1):
    """Draw outlined text that remains readable over light and dark frames."""
    # dark outline first so the label stays readable over any background
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _bar(img, x, y, w, h, frac, color, marker=None):
    """A 0..1 progress bar with an optional threshold tick (0..1)."""
    frac = max(0.0, min(1.0, frac))
    cv2.rectangle(img, (x, y), (x + w, y + h), (65, 65, 65), -1)
    cv2.rectangle(img, (x, y), (x + int(w * frac), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    if marker is not None:
        mx = x + int(w * max(0.0, min(1.0, marker)))
        cv2.line(img, (mx, y - 3), (mx, y + h + 3), WHITE, 2)


def _draw_frame(frame, rec: dict, st: dict):
    """Draw the original compact overlay and update its persistent event numbers."""
    h, w = frame.shape[:2]
    events = rec.get("events", [])

    # classify this frame's events; assign a stable mating number the first time one confirms
    confirmed = None
    best_cand = None
    for e in events:
        if str(e.get("state", "")).upper().endswith("CONFIRMED"):
            eid = e.get("id")
            if eid is not None and eid not in st["numbers"]:
                st["numbers"][eid] = len(st["numbers"]) + 1
            if confirmed is None:
                confirmed = e
        else:
            f = float(e.get("persistence") or 0.0)
            if best_cand is None or f > float(best_cand.get("persistence") or 0.0):
                best_cand = e
    count = len(st["numbers"])

    # faint fly dots -- no ids, no boxes
    for d in rec.get("fly_tracks", []):
        b = d.get("bbox")
        if not b:
            continue
        cx, cy = (int(b[0]) + int(b[2])) // 2, (int(b[1]) + int(b[3])) // 2
        cv2.circle(frame, (cx, cy), 2, GRAY, -1)

    # decide the box colour, the status words, and which accumulator (if any) to show
    box_color, headline_color, status, accum, mating_tag = GRAY, WHITE, "watching for a pair...", None, None
    if confirmed is not None:
        eid = confirmed.get("id")
        num = st["numbers"].get(eid, count)
        mating_tag = f"MATING #{num}"
        if confirmed.get("has_box"):
            st["absent"][eid] = 0
            box_color, headline_color = GREEN, GREEN
            status = f"MATING #{num} in progress"
        else:
            st["absent"][eid] = st["absent"].get(eid, 0) + 1
            grace = max(1, int(round(config.END_GRACE_SECONDS * st["fps"])))
            box_color, headline_color = ORANGE, ORANGE
            status = f"MATING #{num}: pair lost - deciding if it ended"
            accum = ("END countdown", min(1.0, st["absent"][eid] / grace), RED, None)
    elif best_cand is not None:
        frac = float(best_cand.get("persistence") or 0.0)
        box_color, headline_color = ORANGE, ORANGE
        status = "pair detected - confirming..."
        accum = ("CONFIRM", frac, ORANGE, config.PERSIST_FRACTION)

    # the pair-box: colour by state, NO confidence number
    for b in rec.get("pair_boxes", []):
        bb = b.get("bbox")
        if not bb:
            continue
        x1, y1, x2, y2 = (int(v) for v in bb)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
        if mating_tag and box_color is GREEN:
            _text(frame, mating_tag, (x1, max(16, y1 - 8)), GREEN, 0.6, 2)

    # top-left decision panel
    px, py, pw = 10, 10, 300
    ph = 104 if accum else 74
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    _text(frame, f"MATINGS: {count}", (px + 12, py + 36), headline_color, 1.0, 2)
    _text(frame, status, (px + 12, py + 60), WHITE, 0.48, 1)
    if accum:
        label, frac, color, mark = accum
        _text(frame, label, (px + 12, py + 82), GRAY, 0.42, 1)
        _bar(frame, px + 110, py + 72, pw - 122, 12, frac, color, marker=mark)

    # one-line reminder of the rule, along the bottom
    _text(frame, "confirms when the pair holds ~8s   |   ends when they separate",
          (10, h - 12), GRAY, 0.44, 1)


def _nearest_box(boxes, pos):
    """The pair-box whose center is closest to pos=[x, y]; the bbox, or None if there's none."""
    if not boxes or pos is None:
        return None
    px, py = pos
    best, bd = None, float("inf")
    for b in boxes:
        bb = b.get("bbox")
        if not bb:
            continue
        cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
        d = (cx - px) ** 2 + (cy - py) ** 2
        if d < bd:
            best, bd = bb, d
    return best


def _draw_frame_metrics(frame, rec: dict, st: dict):
    """Demo overlay: the BOXES stay on the pair, the NUMBERS go to the corner.

    Around the pair: the purple mating-pair detection box, the program's tracked box in its state
    colour (orange while confirming/ending, green once counted), and -- in two-model mode -- every
    fly box with the two tracked members highlighted. In the top-left panel: the running count, the
    state in words, the pair-box confidence, and the persistence p=. Top-right: which mating/phase
    this stitched segment is and the clip clock. No confidence or p= is ever drawn on a box."""
    h, w = frame.shape[:2]
    fps = st["fps"]
    events = rec.get("events", [])

    # assign a stable mating number the first time an event confirms; pick the primary event for the panel
    confirmed = best_cand = None
    for e in events:
        if str(e.get("state", "")).upper().endswith("CONFIRMED"):
            eid = e.get("id")
            if eid is not None and eid not in st["numbers"]:
                st["numbers"][eid] = len(st["numbers"]) + 1
            if confirmed is None:
                confirmed = e
        else:
            f = float(e.get("persistence") or 0.0)
            if best_cand is None or f > float(best_cand.get("persistence") or 0.0):
                best_cand = e
    count = len(st["numbers"])
    active = confirmed or best_cand

    # individual flies -- two-model only (single-model has none, which is the visible difference)
    if not st["pair_only"]:
        members = set(active.get("members") or []) if active else set()
        for d in rec.get("fly_tracks", []):
            bb = d.get("bbox")
            if not bb:
                continue
            x1, y1, x2, y2 = (int(v) for v in bb)
            member = d.get("id") in members
            cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW if member else CYAN, 2 if member else 1)

    # the mating-pair detection box(es): PURPLE, no numbers on them; remember the best confidence
    best_conf = None
    for b in rec.get("pair_boxes", []):
        bb = b.get("bbox")
        if not bb:
            continue
        x1, y1, x2, y2 = (int(v) for v in bb)
        cv2.rectangle(frame, (x1, y1), (x2, y2), PURPLE, 2)
        c = b.get("conf")
        if c is not None and (best_conf is None or float(c) > best_conf):
            best_conf = float(c)

    # each tracked mating's box, in its state colour (green = counted, orange = confirming/ending)
    for e in events:
        is_conf = str(e.get("state", "")).upper().endswith("CONFIRMED")
        near = _nearest_box(rec.get("pair_boxes", []), e.get("pos"))
        col = GREEN if (is_conf and e.get("has_box")) else ORANGE
        if near is not None:
            bx1, by1, bx2, by2 = (int(v) for v in near)
            st["last_box_wh"] = (bx2 - bx1, by2 - by1)
            x1, y1, x2, y2 = bx1 - 4, by1 - 4, bx2 + 4, by2 + 4   # ring just outside the purple box
        elif e.get("pos") and st["last_box_wh"]:
            (bw, bh), (cx, cy) = st["last_box_wh"], e["pos"]
            x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
        else:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
        if is_conf:
            _text(frame, f"MATING #{st['numbers'].get(e.get('id'), '?')}",
                  (x1, max(16, y1 - 8)), col, 0.6, 2)

    # decide the panel's words + accumulator from the primary event
    headline, status, accum, p_frac = WHITE, "watching for a pair...", None, None
    if active is not None:
        p_frac = float(active.get("persistence") or 0.0)
        eid = active.get("id")
        if active is confirmed and active.get("has_box"):
            st["absent"][eid] = 0
            headline, status = GREEN, f"MATING #{st['numbers'].get(eid, count)} in progress"
        elif active is confirmed:
            st["absent"][eid] = st["absent"].get(eid, 0) + 1
            grace = max(1, int(round(config.END_GRACE_SECONDS * fps)))
            headline = ORANGE
            status = f"MATING #{st['numbers'].get(eid, count)}: pair lost - deciding if it ended"
            accum = ("END countdown", min(1.0, st["absent"][eid] / grace), RED, None)
        else:
            headline, status = ORANGE, "pair detected - confirming..."
            accum = ("CONFIRM", p_frac, ORANGE, config.PERSIST_FRACTION)

    # top-left panel: count + state + the numbers moved off the boxes
    px, py, pw = 10, 10, 340
    ph = 150 if accum else 116
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    _text(frame, f"MATINGS: {count}", (px + 12, py + 36), headline, 1.0, 2)
    _text(frame, status, (px + 12, py + 60), WHITE, 0.46, 1)
    _text(frame, f"pair-box conf: {best_conf:.2f}" if best_conf is not None else "pair-box conf: --",
          (px + 12, py + 84), LILAC, 0.46, 1)
    _text(frame, f"persistence  p = {p_frac:.2f}" if p_frac is not None else "persistence  p = --",
          (px + 12, py + 106), WHITE, 0.46, 1)
    if accum:
        label, frac, color, mark = accum
        _text(frame, label, (px + 12, py + 130), GRAY, 0.42, 1)
        _bar(frame, px + 120, py + 120, pw - 132, 12, frac, color, marker=mark)

    # clip clock, top-right (short -- always clears the panel)
    t = float(rec.get("t") or 0.0)
    clock = f"{int(t) // 60:02d}:{int(t) % 60:02d}"
    (cw, _c), _ = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    _text(frame, clock, (w - cw - 14, 34), WHITE, 0.7, 2)

    # bottom bar: which program (left) + the segment's phase caption (right); never over the panel
    bar_h = 30
    ov = frame.copy()
    cv2.rectangle(ov, (0, h - bar_h), (w, h), PANEL_BG, -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    tag = "SINGLE-MODEL" if st["pair_only"] else "TWO-MODEL"
    _text(frame, tag, (12, h - 9), WHITE, 0.55, 1)
    label = (st.get("labels") or {}).get(int(rec["frame"]))
    if label:
        (lw, _l), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        _text(frame, label, (w - lw - 14, h - 8), YELLOW if "CONFIRMED" in label else WHITE, 0.55, 2)


def _draw_frame_clean(frame, rec: dict, st: dict):
    """Clean single-model overlay: ONE box on the pair, coloured by state; a big STARTED/ENDED banner
    at each onset/end; and every live number in ONE slim line at the very bottom (matings, plain-words
    state, clock). No second box, no confidence/persistence jargon, nothing over the dish."""
    h, w = frame.shape[:2]

    confirmed = best_cand = None
    for e in rec.get("events", []):
        if str(e.get("state", "")).upper().endswith("CONFIRMED"):
            eid = e.get("id")
            if eid is not None and eid not in st["numbers"]:
                st["numbers"][eid] = len(st["numbers"]) + 1
            if confirmed is None:
                confirmed = e
        else:
            f = float(e.get("persistence") or 0.0)
            if best_cand is None or f > float(best_cand.get("persistence") or 0.0):
                best_cand = e
    count = len(st["numbers"])
    active = confirmed or best_cand

    # one box, coloured by state
    status = "watching..."
    if active is not None:
        is_conf = active is confirmed
        num = st["numbers"].get(active.get("id"))
        near = _nearest_box(rec.get("pair_boxes", []), active.get("pos"))
        box = None
        if near is not None:
            box = tuple(int(v) for v in near)
            st["last_box"] = box
        elif active.get("pos") and st.get("last_box"):
            (lx1, ly1, lx2, ly2), (cx, cy) = st["last_box"], active["pos"]
            bw, bh = lx2 - lx1, ly2 - ly1
            box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
        if is_conf and active.get("has_box"):
            col, status = GREEN, f"mating #{num} in progress"
        elif is_conf:
            col, status = ORANGE, f"mating #{num} ending"
        else:
            col, status = AMBER, "mating forming..."
        if box is not None:
            cv2.rectangle(frame, box[:2], box[2:], col, 3)
            if is_conf:
                _text(frame, f"MATING #{num}", (box[0], max(18, box[1] - 8)), col, 0.7, 2)

    # onset / end banner near the top (from the frame->banner map), so the moments are unmistakable
    banner = (st.get("banners") or {}).get(int(rec["frame"]))
    if banner:
        text, kind = banner
        col = GREEN if kind == "start" else RED
        (tw, _t), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        ov = frame.copy()
        cv2.rectangle(ov, (0, 16), (w, 66), BLACK, -1)
        cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
        _text(frame, text, ((w - tw) // 2, 52), col, 1.0, 3)

    # the one slim line at the very bottom: everything live, no jargon
    t = float(rec.get("t") or 0.0)
    clock = f"{int(t) // 60:02d}:{int(t) % 60:02d}"
    line = f"Matings: {count}   |   {status}   |   {clock}"
    bh = 24
    ov = frame.copy()
    cv2.rectangle(ov, (0, h - bh), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    _text(frame, line, (10, h - 7), WHITE, 0.5, 1)
    tag = st.get("tag")           # which config this video is (small, top-left, out of the dish)
    if tag:
        _text(frame, tag, (10, 20), (210, 210, 210), 0.5, 1)


def render_annotated_video(video_path, per_frame_records: List[dict], out_path,
                           fps: float, start_frame: int = 0, keep_windows=None,
                           style: str = "decision", pair_only: bool = False,
                           frame_labels: Optional[dict] = None, frame_banners: Optional[dict] = None,
                           tag: Optional[str] = None, stride: int = 1, scale: float = 1.0,
                           logger: Optional[logging.Logger] = None) -> dict:
    """Overlay onto the clip and write an mp4 at `fps`. per_frame_records are the dicts offline_runner
    produces (0-based `frame`); start_frame seeks the source clip. keep_windows (list of (f0, f1)
    0-based ranges) renders only those, stitched into one mp4.
    style: "decision" = clean no-numbers panel; "metrics" = boxes + corner numbers; "clean" = ONE box
    coloured by state, STARTED/ENDED banners (frame_banners maps frame -> (text, "start"|"end")), and
    one slim bottom line (matings/state/clock, with an optional `tag`).
    stride writes every Nth frame (condenses + speeds up); scale (<1) downsizes the output.
    Raises if the clip or writer won't open."""
    log = logger or logging.getLogger(__name__)
    by_frame = {int(r["frame"]): r for r in per_frame_records}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"save-video: cannot open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    stride = max(1, int(stride))
    ow, oh = (int(w * scale), int(h * scale)) if scale and scale != 1.0 else (w, h)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (ow, oh))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"save-video: could not open a video writer for {out_path} "
                           f"(size {ow}x{oh}); make sure the path ends in .mp4")

    # Which per-frame indices to render: the given edge windows, or (default) everything.
    if keep_windows:
        segments = sorted((max(0, int(a)), int(b)) for a, b in keep_windows)
    else:
        segments = [(0, max(by_frame) if by_frame else -1)]

    st = {"numbers": {}, "absent": {}, "fps": float(fps),
          "pair_only": bool(pair_only), "labels": frame_labels or {}, "last_box_wh": None,
          "banners": frame_banners or {}, "tag": tag, "last_box": None}
    draw = {"metrics": _draw_frame_metrics, "clean": _draw_frame_clean}.get(style, _draw_frame)
    written = 0
    for wf0, wf1 in segments:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame) + wf0)
        idx = wf0
        while idx <= wf1:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - wf0) % stride == 0:
                rec = by_frame.get(idx)
                if rec is not None:
                    draw(frame, rec, st)
                if (ow, oh) != (w, h):
                    frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
                if written % 2000 == 0:
                    log.info("  ... rendered %d frames", written)
            idx += 1
    cap.release()
    writer.release()

    kind = "edge windows" if keep_windows else "full clip"
    log.info("Annotated video (%s) -> %s  (%d frames, %d matings shown)",
             kind, out_path, written, len(st["numbers"]))
    return {"out": str(out_path), "frames": written, "matings": len(st["numbers"])}
