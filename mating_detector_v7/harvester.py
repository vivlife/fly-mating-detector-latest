#!/usr/bin/env python3
"""Select detector mistakes and uncertain frames for human labeling.

This in-package harvester uses the program's confirmed event windows instead of a
separate ground-truth CSV. It scans the video at a low confidence floor so it can
recover weak boxes that the live threshold removed. It writes low-confidence
frames from inside confirmed matings, high-confidence pair boxes from outside
those matings, a CSV describing every selected frame, and a short summary.

Selection enforces a minimum time gap and visual diversity so adjacent,
near-identical frames do not dominate the retraining set. The standalone tools in
``tools/`` should be used when human ground truth or holdout protection is
available.
"""
from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

from . import config


@dataclass
class Window:
    """Inclusive session-time interval for one confirmed mating."""

    start: float
    end: float


@dataclass
class Cand:
    """Frame candidate with time, confidence, and optional appearance feature."""

    frame_idx: int
    t_sec: float
    conf: float
    feat: object = field(default=None)


def in_any_window(t: float, windows: List[Window]) -> bool:
    """Return whether a timestamp falls inside any confirmed-mating window."""
    return any(w.start <= t <= w.end for w in windows)


def in_fp_exclusion(t: float, windows: List[Window], before: float, after: float) -> bool:
    """True if t sits just BEFORE (or optionally AFTER) a mating, so it should not count as a
    false positive: pre-mating courtship and post-mating tangle aren't useful 'not-mating'
    examples."""
    for w in windows:
        if before > 0 and (w.start - before) <= t < w.start:
            return True
        if after > 0 and w.end < t <= (w.end + after):
            return True
    return False


def windows_from_summary(summary: dict) -> List[Window]:
    """Confirmed mating windows from an offline_runner summary dict. A mating still ongoing at
    clip end (no end time) runs to +inf and is naturally capped by the scan's last frame."""
    wins: List[Window] = []
    for m in summary.get("matings", []):
        start = m.get("start_time_s")
        if start is None:
            continue
        end = m.get("end_time_s")
        wins.append(Window(float(start), float(end) if end is not None else float("inf")))
    return wins


def _feature(frame):
    """Normalized 32x32 gray thumbnail -- a cheap appearance signature for the visual-diversity
    filter."""
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype("float32").ravel()
    n = float((g * g).sum()) ** 0.5
    return g / n if n > 0 else g


def select(cands: List[Cand], n_target: int, lowest_first: bool,
           min_gap_sec: float, diff_thresh: float, diff_floor: float = 0.02) -> List[Cand]:
    """Greedy pick, ordered by confidence priority, under two rules that NEVER relax: every pick is
    >= min_gap_sec apart in time from the others, AND differs visually from every already-chosen
    pick by at least `diff_floor`. So two frames 15 s apart that still look near-identical (the pair
    barely moved) are not both kept -- the second is rejected. The preferred visual bar starts at
    `diff_thresh` and relaxes toward, but never below, `diff_floor` to reach the count. Candidates
    with no feature skip the visual check (unit-testable on confidence + spacing alone). Returns the
    picks sorted by time; may return fewer than n_target when the clip simply doesn't hold that many
    genuinely different frames -- diverse-but-fewer beats near-duplicates."""
    if not cands:
        return []
    ordered = sorted(cands, key=lambda c: c.conf, reverse=(not lowest_first))
    chosen: List[Cand] = []

    def ok_spacing(c) -> bool:
        """Reject a frame within the required time gap of an existing pick."""
        return all(abs(c.t_sec - o.t_sec) >= min_gap_sec for o in chosen)

    def ok_visual(c, thr) -> bool:
        """Reject a frame too similar to an existing pick at this threshold."""
        if c.feat is None:
            return True
        for o in chosen:
            if o.feat is None:
                continue
            if float(((c.feat - o.feat) ** 2).sum()) < thr:
                return False
        return True

    def scan(thr):
        """Take candidates in confidence order under the current visual threshold."""
        for c in ordered:
            if len(chosen) >= n_target:
                break
            if any(c is o for o in chosen):
                continue
            if ok_spacing(c) and ok_visual(c, thr):
                chosen.append(c)

    # Try for the preferred spacing of appearances, then relax toward -- but never below -- the
    # hard floor. The floor is enforced on every pass, so no near-duplicate is ever admitted.
    floor = max(0.0, diff_floor)
    thr = max(diff_thresh, floor)
    scan(thr)
    while len(chosen) < n_target and thr > floor:
        thr = max(floor, thr * 0.5)
        scan(thr)
    return sorted(chosen, key=lambda c: c.t_sec)


def select_diverse(cands: List[Cand], n_target: int, min_gap_sec: float) -> List[Cand]:
    """Farthest-point sampling on the frame features: pick n_target frames that look as different from
    each other as possible, IGNORING confidence. Seed at the frame nearest the mean appearance, then
    repeatedly add the candidate whose closest already-chosen frame is the farthest away -- so the
    picks spread to cover the range of what a mating looks like, rather than clustering. Every pick is
    >= min_gap_sec apart in time. Returns picks sorted by time; fewer than n_target only if the pool
    is that small. Use for a representative validation sample, not for hard-example mining."""
    pool = [c for c in cands if c.feat is not None]
    if len(pool) <= n_target:
        return sorted(pool, key=lambda c: c.t_sec)

    def d2(a, b):
        """Return squared distance between two normalized appearance features."""
        return float(((a.feat - b.feat) ** 2).sum())

    mean = sum(c.feat for c in pool) / float(len(pool))
    seed = min(pool, key=lambda c: float(((c.feat - mean) ** 2).sum()))
    chosen = [seed]
    mind = {id(c): d2(c, seed) for c in pool}         # each candidate's distance to the nearest pick
    while len(chosen) < n_target:
        pick, best = None, -1.0
        for c in pool:
            if any(c is o for o in chosen):
                continue
            if any(abs(c.t_sec - o.t_sec) < min_gap_sec for o in chosen):
                continue
            if mind[id(c)] > best:
                best, pick = mind[id(c)], c
        if pick is None:
            break                                     # spacing exhausted the pool
        chosen.append(pick)
        for c in pool:
            dd = d2(c, pick)
            if dd < mind[id(c)]:
                mind[id(c)] = dd
    return sorted(chosen, key=lambda c: c.t_sec)


def select_low_diverse(cands: List[Cand], n_target: int, min_gap_sec: float,
                       lowest_first: bool) -> List[Cand]:
    """Keep n_target frames at the confidence extreme (lowest_first -> lowest conf, else highest),
    >= min_gap_sec apart, chosen to look as DIFFERENT from each other as possible.

    Difference is a PREFERENCE here, never a hard filter -- the old select()'s hard visual floor
    collapsed to a handful whenever frames looked alike (a fairly still pair). This gathers a generous
    pool of the most-extreme-confidence frames that are >= min_gap apart, then farthest-point-samples
    n_target from that pool. So it returns the full count whenever that many spaced frames exist, and
    orders the picks by how different they look. Falls back to the whole pool if it's smaller than
    n_target (e.g. false positives, which are only as many as the model actually fires)."""
    if not cands or n_target <= 0:
        return []
    ordered = sorted(cands, key=lambda c: c.conf, reverse=(not lowest_first))
    pool: List[Cand] = []
    for c in ordered:
        if all(abs(c.t_sec - o.t_sec) >= min_gap_sec for o in pool):
            pool.append(c)
            if len(pool) >= n_target * 4:      # a generous pool of the most-extreme, spaced frames
                break
    if len(pool) <= n_target:
        return sorted(pool, key=lambda c: c.t_sec)
    return select_diverse(pool, n_target, min_gap_sec)


def harvest_from_windows(
    video_path,
    pair_model,
    windows: List[Window],
    out_dir: str,
    n_lowconf: int = 75,
    n_fp: int = 25,
    n_diverse: int = 0,
    min_gap_sec: float = 15.0,
    fp_exclude_before: float = 10.0,
    fp_exclude_after: float = 0.0,
    detect_thresh: float = 0.05,
    fire_thresh: Optional[float] = None,
    diff_thresh: float = 0.02,
    diff_floor: float = 0.02,
    device=None,
    imgsz: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> dict:
    """Scan `video_path` with the pair model at a low floor, classify each frame against the
    program's confirmed `windows`, and write the two hard-example buckets under `out_dir`.
    `fire_thresh` (default MATING_PAIR_CONF) is the line below which an in-mating box counts as
    low-confidence. Returns a small result dict; raises FileNotFoundError if the video won't open.
    """
    import cv2
    from ultralytics import YOLO

    log = logger or logging.getLogger(__name__)
    if fire_thresh is None:
        fire_thresh = config.MATING_PAIR_CONF

    low_dir = os.path.join(out_dir, "lowconf_in_mating")
    fp_dir = os.path.join(out_dir, "false_positive")
    div_dir = os.path.join(out_dir, "diverse_in_mating")
    os.makedirs(low_dir, exist_ok=True)
    os.makedirs(fp_dir, exist_ok=True)
    if n_diverse > 0:
        os.makedirs(div_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"harvest: cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or float(config.DEFAULT_CAMERA_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    model = YOLO(str(pair_model))
    predict_kwargs = {"conf": detect_thresh, "verbose": False}
    if device is not None and str(device) != "":
        predict_kwargs["device"] = device  # ultralytics accepts "0" / "cpu" / "cuda:0"
    if imgsz:
        predict_kwargs["imgsz"] = imgsz

    log.info("Harvest pass 1/2: scanning %s (%d frames, fps=%.2f) at conf>=%.2f over %d confirmed window(s)",
             os.path.basename(str(video_path)), total, fps, detect_thresh, len(windows))

    low_c: List[Cand] = []
    fp_c: List[Cand] = []
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        res = model.predict(frame, **predict_kwargs)
        r0 = res[0] if res else None
        best = None
        if r0 is not None and getattr(r0, "boxes", None) is not None and len(r0.boxes) > 0:
            best = max(float(c) for c in r0.boxes.conf.tolist())
        if in_any_window(t, windows):
            c = best if best is not None else 0.0  # a miss is the lowest possible confidence
            if c < fire_thresh:
                low_c.append(Cand(idx, t, c, _feature(frame)))
        elif best is not None and not in_fp_exclusion(t, windows, fp_exclude_before, fp_exclude_after):
            fp_c.append(Cand(idx, t, best, _feature(frame)))
        if idx % 500 == 0 and idx:
            log.info("  ... frame %d (t=%.0fs) low_cands=%d fp_cands=%d", idx, t, len(low_c), len(fp_c))
    cap.release()

    # Select confidence extremes while keeping useful time and visual separation.
    low_sel = select_low_diverse(low_c, n_lowconf, min_gap_sec, lowest_first=True)
    fp_sel = select_low_diverse(fp_c, n_fp, min_gap_sec, lowest_first=False)
    # The diverse bucket uses the same in-mating pool and is most useful when
    # that pool includes all labeled mating frames.
    div_sel = select_diverse(low_c, n_diverse, min_gap_sec) if n_diverse > 0 else []
    log.info("Harvest selected: %d/%d low-conf-in-mating (from %d), %d/%d false-positive (from %d), "
             "%d/%d diverse", len(low_sel), n_lowconf, len(low_c), len(fp_sel), n_fp, len(fp_c),
             len(div_sel), n_diverse)

    rows = []
    cap2 = cv2.VideoCapture(str(video_path))

    def _write(sel, outdir, tag):
        """Seek to selected frames, write JPEGs, and append manifest rows."""
        for c in sel:
            cap2.set(cv2.CAP_PROP_POS_FRAMES, c.frame_idx)
            ok, frame = cap2.read()
            if not ok:
                continue
            fn = f"{tag}_f{c.frame_idx:07d}_t{c.t_sec:07.1f}_conf{c.conf:.3f}.jpg"
            cv2.imwrite(os.path.join(outdir, fn), frame)
            rows.append((tag, c.frame_idx, round(c.t_sec, 2), round(c.conf, 4), fn))

    log.info("Harvest pass 2/2: writing %d + %d frames ...", len(low_sel), len(fp_sel))
    _write(low_sel, low_dir, "lowconf")
    _write(fp_sel, fp_dir, "fp")
    if n_diverse > 0:
        _write(div_sel, div_dir, "mating")
    cap2.release()

    with open(os.path.join(out_dir, "harvest_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bucket", "frame_index", "time_sec", "confidence", "filename"])
        w.writerows(rows)

    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(f"In-program harvest -- {os.path.basename(str(video_path))}\n")
        f.write(f"fps={fps:.2f} total_frames={total} confirmed_windows={len(windows)}\n")
        f.write("windows come from the program's own CONFIRMED matings, not a ground-truth csv\n")
        f.write(f"spacing >= {min_gap_sec}s; fire_thresh={fire_thresh}; scan floor={detect_thresh}\n\n")
        f.write(f"LOW-CONF IN-MATING: {len(low_sel)}/{n_lowconf} from {len(low_c)} candidates\n")
        if low_sel:
            f.write(f"    conf range {min(c.conf for c in low_sel):.3f} .. {max(c.conf for c in low_sel):.3f}\n")
        f.write(f"HIGH-CONF FALSE-POSITIVE: {len(fp_sel)}/{n_fp} from {len(fp_c)} candidates\n")
        if fp_sel:
            f.write(f"    conf range {min(c.conf for c in fp_sel):.3f} .. {max(c.conf for c in fp_sel):.3f}\n")

    result = {
        "out_dir": out_dir,
        "n_lowconf_selected": len(low_sel),
        "n_fp_selected": len(fp_sel),
        "n_lowconf_candidates": len(low_c),
        "n_fp_candidates": len(fp_c),
        "confirmed_windows": len(windows),
    }
    log.info("Harvest done -> %s  (low-conf=%d, false-positive=%d)", out_dir, len(low_sel), len(fp_sel))
    return result


def harvest_boundaries(
    video_path,
    windows: List[Window],
    out_dir: str,
    subdir: str = "boundaries",
    pad_sec: float = 0.0,
    step_sec: float = 1.0,
    logger: Optional[logging.Logger] = None,
) -> dict:
    """Save the frame at each labeled mating onset and end -- the transition moments the timing
    metrics turn on -- into `out_dir`/`subdir`. No model needed: these come straight from the
    labeled times. With pad_sec > 0 it also samples +/- pad_sec around each boundary every step_sec
    (t-pad .. t+pad) to capture the lead-in / lead-out. A boundary off the clip (an ongoing mating
    with no end) is skipped. Filenames encode the mating index, onset/end, frame, and time."""
    import cv2

    log = logger or logging.getLogger(__name__)
    bdir = os.path.join(out_dir, subdir)
    os.makedirs(bdir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"harvest_boundaries: cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or float(config.DEFAULT_CAMERA_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    offsets = [0.0]
    if pad_sec > 0:
        offsets, k = [], -pad_sec
        while k <= pad_sec + 1e-6:
            offsets.append(round(k, 3))
            k += step_sec

    written = 0
    for wi, w in enumerate(windows, 1):
        for kind, t0 in (("onset", w.start), ("end", w.end)):
            if t0 is None or t0 == float("inf") or t0 < 0:
                continue
            for off in offsets:
                t = t0 + off
                if t < 0:
                    continue
                fi = int(round(t * fps))
                if total and fi >= total:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok:
                    continue
                fn = f"boundary_m{wi}_{kind}_f{fi:07d}_t{t:07.1f}.jpg"
                cv2.imwrite(os.path.join(bdir, fn), frame)
                written += 1
    cap.release()
    log.info("Boundary frames: wrote %d around %d matings' onsets/ends -> %s", written, len(windows), bdir)
    return {"n_boundary_frames": written, "subdir": bdir}


def harvest_diverse(
    video_path,
    windows: List[Window],
    out_dir: str,
    subdir: str = "diverse_in_mating",
    n_diverse: int = 25,
    stride_sec: float = 3.0,
    logger: Optional[logging.Logger] = None,
) -> dict:
    """Pick ~n_diverse frames from INSIDE the labeled matings that look as different from each other as
    possible (farthest-point sampling on a cheap appearance signature), IGNORING model confidence --
    a representative spread of what the matings actually look like, for eyeballing the model. No model
    is run: it samples in-mating frames every stride_sec, then selects the most visually distinct.
    Complements the confidence-driven buckets (this one is neither low nor high confidence)."""
    import cv2

    log = logger or logging.getLogger(__name__)
    ddir = os.path.join(out_dir, subdir)
    os.makedirs(ddir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"harvest_diverse: cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or float(config.DEFAULT_CAMERA_FPS)

    cands: List[Cand] = []
    last_t, idx = -1e9, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        if in_any_window(t, windows) and (t - last_t) >= stride_sec:
            cands.append(Cand(idx, t, 0.0, _feature(frame)))
            last_t = t
    cap.release()

    sel = select_diverse(cands, n_diverse, max(1.0, stride_sec))
    cap2 = cv2.VideoCapture(str(video_path))
    written = 0
    for c in sel:
        cap2.set(cv2.CAP_PROP_POS_FRAMES, c.frame_idx)
        ok, frame = cap2.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(ddir, f"mating_f{c.frame_idx:07d}_t{c.t_sec:07.1f}.jpg"), frame)
        written += 1
    cap2.release()
    log.info("Diverse in-mating: wrote %d/%d visually-distinct frames from %d samples -> %s",
             written, n_diverse, len(cands), ddir)
    return {"n_diverse": written, "n_samples": len(cands), "subdir": ddir}
