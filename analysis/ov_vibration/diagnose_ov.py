#!/usr/bin/env python3
"""Align an ov session's program output against the hand-scored ground truth.

For every true (hand-scored) mating it answers three questions:
  1. How many mating records did the program create over that true mating?  (split / merge / miss)
  2. What valid-mating number did the program think it was?                 (parity drift)
  3. Did the 8-min vibration fire, when, and if not, why?                   (skip reason)

Inputs
  ground truth : ~/Downloads/vib_every_other_mate_ov.xlsx
  program      : <session>_summary.json (+ the .log for the narrative lines)

Usage
  python3 diagnose_ov.py ov4 /Volumes/Lexar/ov4_20260726_170200_375855_summary.json
  python3 diagnose_ov.py --all /Volumes/Lexar        # every ov*_summary.json it finds
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

GT_XLSX = os.path.expanduser("~/Downloads/vib_every_other_mate_ov.xlsx")
SEGMENT_SECONDS = 10800.0  # 3 h video rotation
MIN_PAIR_EVIDENCE_FRACTION = 0.70  # FLY_MATING_MIN_VALID_PAIR_EVIDENCE_FRACTION


# --------------------------------------------------------------------- helpers
def hms_to_seconds(text: str) -> Optional[float]:
    m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})", text)
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + s


def fmt(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--:--"
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def fmt_mmss(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--"
    seconds = int(round(seconds))
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    return f"{sign}{seconds // 60}:{seconds % 60:02d}"


# ------------------------------------------------------------------ truth sheet
@dataclass
class TrueMating:
    number: int          # hand-scored order, 1-based
    start_s: float       # absolute session seconds
    end_s: Optional[float]
    start_note: str = ""
    end_note: str = ""

    @property
    def duration_s(self) -> Optional[float]:
        return None if self.end_s is None else self.end_s - self.start_s

    @property
    def notes(self) -> str:
        return " ".join(n for n in (self.start_note, self.end_note) if n).strip()


@dataclass
class TrueSession:
    name: str
    parity: str                  # "odd" or "even"
    usable_until: str
    matings: list[TrueMating] = field(default_factory=list)

    def expected_buzz(self, n: int) -> bool:
        """Under the protocol, should true mating n have received a vibration?"""
        return (n % 2 == 0) if self.parity == "even" else (n % 2 == 1)


def load_truth(path: str = GT_XLSX, segment_seconds: float = SEGMENT_SECONDS) -> dict[str, TrueSession]:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    sessions: dict[str, TrueSession] = {}

    for row in rows[1:]:
        if not row or not row[0]:
            continue
        name = str(row[0]).strip()
        parity = str(row[1] or "").strip().lower()
        usable = str(row[2] or "").strip()
        session = TrueSession(name=name, parity=parity, usable_until=usable)

        segment = 1  # cells carry "v#" only when the segment changes
        cells = [("" if c is None else str(c)) for c in row[3:]]
        for index in range(0, len(cells) - 1, 2):
            start_cell, end_cell = cells[index], cells[index + 1]
            if not start_cell.strip() and not end_cell.strip():
                continue

            def resolve(cell: str, seg: int) -> tuple[Optional[float], int, str]:
                """-> (absolute seconds, segment after this cell, note text)"""
                seg_match = re.search(r"\bv(\d+)\b", cell)
                if seg_match:
                    seg = int(seg_match.group(1))
                within = hms_to_seconds(cell)
                note = re.sub(r"\d{1,2}:\d{2}:\d{2}", "", cell)
                note = re.sub(r"\bv\d+\b", "", note).strip(" ()")
                absolute = None if within is None else (seg - 1) * segment_seconds + within
                return absolute, seg, note

            start_s, segment, start_note = resolve(start_cell, segment)
            end_s, segment, end_note = resolve(end_cell, segment)
            if start_s is None and end_s is None:
                # a text-only cell such as "more matings occur"
                continue
            session.matings.append(TrueMating(
                number=len(session.matings) + 1,
                start_s=start_s if start_s is not None else float("nan"),
                end_s=end_s,
                start_note=start_note,
                end_note=end_note,
            ))
        sessions[name] = session
    return sessions


# ------------------------------------------------------------- program summary
@dataclass
class ProgramMating:
    event_id: str
    start_s: float
    end_s: Optional[float]
    duration_s: Optional[float]
    valid: bool
    validity_reason: str
    pair_evidence: Optional[float]
    end_method: str
    status: str
    confirm_time_s: Optional[float]
    lineage_id: Optional[int]
    history: list[str] = field(default_factory=list)
    punishments: list[dict] = field(default_factory=list)


def load_program(summary_path: str) -> tuple[dict, list[ProgramMating]]:
    """Read a *_summary.json into ProgramMating rows.

    Validity is exactly the live rule: a completed record that failed neither the
    duration floor nor the pair-evidence floor consumes one protocol number.
    """
    with open(summary_path) as handle:
        data = json.load(handle)

    # Sessions saved mid-run split their records across two lists: `matings` holds
    # the kept ones and `discarded_matings` the sub-threshold ones. Both are real
    # detector events and both matter for measuring how badly a mating fragmented,
    # so read the union and let the validity rule below decide what counts.
    matings = []
    kept_ids = {id(r) for r in data.get("matings", [])}
    for record in list(data.get("matings", [])) + list(data.get("discarded_matings", [])):
        start = record.get("start_time_s")
        end = record.get("end_time_s")
        duration = record.get("duration_s")
        if duration is None and start is not None and end is not None:
            duration = end - start
        # The exported below_min_* flags are never populated, so recompute validity
        # the way mating_validity_failure() does live: duration floor + pair-evidence
        # floor. The floor is 120 s once a qualifying during-mating pulse landed,
        # 240 s otherwise; effective_min_valid_duration_s already carries that choice.
        floor = record.get("effective_min_valid_duration_s")
        floor = 240.0 if floor is None else float(floor)
        evidence = record.get("pair_evidence_fraction")
        # Live summaries carry a `status` field; offline_runner's do not, so fall back to
        # which list the record came from -- `matings` means kept, `discarded_matings`
        # means the monitor threw it out.
        status = str(record.get("status")
                     or ("completed" if id(record) in kept_ids else "discarded"))
        below_duration = duration is not None and duration < floor
        below_evidence = evidence is not None and evidence < MIN_PAIR_EVIDENCE_FRACTION
        valid = (status == "completed") and not below_duration and not below_evidence
        reasons = []
        if below_duration:
            reasons.append(f"{duration:.0f}s < {floor:.0f}s floor")
        if below_evidence:
            reasons.append(f"pair evidence {evidence:.2f} < {MIN_PAIR_EVIDENCE_FRACTION:.2f}")
        if status != "completed":
            reasons.append(f"status={status}")
        matings.append(ProgramMating(
            # Live summaries put the numeric mating id in event_id; offline_runner puts the
            # tracker event string there and the numeric id in app_id. Prefer app_id.
            event_id=str(record.get("app_id", record.get("event_id"))),
            start_s=float(start) if start is not None else float("nan"),
            end_s=float(end) if end is not None else None,
            duration_s=float(duration) if duration is not None else None,
            valid=valid,
            validity_reason=", ".join(reasons),
            pair_evidence=record.get("pair_evidence_fraction"),
            end_method=str(record.get("end_method") or ""),
            status=status,
            confirm_time_s=record.get("confirm_time_s"),
            lineage_id=record.get("lineage_id"),
            history=list(record.get("tracker_event_history") or []),
            punishments=list(record.get("punishments") or []),
        ))
    matings.sort(key=lambda m: m.start_s)
    return data, matings


# ------------------------------------------------------------------- alignment
def overlap(a0: float, a1: Optional[float], b0: float, b1: Optional[float]) -> float:
    a1 = a1 if a1 is not None else a0
    b1 = b1 if b1 is not None else b0
    return max(0.0, min(a1, b1) - max(a0, b0))


def diagnose(session_name: str, summary_path: str, truth: dict[str, TrueSession],
             log_path: Optional[str] = None) -> str:
    if session_name not in truth:
        return f"!! no ground-truth row for {session_name}\n"
    truth_session = truth[session_name]
    data, program = load_program(summary_path)

    out: list[str] = []
    add = out.append
    add("=" * 108)
    add(f"{session_name.upper()}   protocol = vibrate every 2nd valid mating starting on the "
        f"{'2nd' if truth_session.parity == 'even' else '1st'} true mating "
        f"({truth_session.parity})   usable until: {truth_session.usable_until}")
    add(f"  true matings (hand-scored)      : {len(truth_session.matings)}")
    add(f"  program mating records created  : {data.get('n_created_matings', len(program))}")
    # offline_runner's summary has no n_valid_completed_matings, so fall back to the count
    # this script derives, which matches the live number on every session checked.
    valid_total = data.get("n_valid_completed_matings")
    if valid_total is None:
        valid_total = f"{sum(1 for m in program if m.valid)} (derived)"
    add(f"  program VALID completed matings : {valid_total}   "
        f"<- this number drives the every-2nd parity")
    if data.get("session_elapsed_s") is not None:
        add(f"  session elapsed                 : {fmt(data['session_elapsed_s'])}")
    vib = data.get("vibrations") or {}
    if vib.get("mating_selection") is not None:
        add(f"  vibration selection             : {vib['mating_selection']}")
    if data.get("observed_stimulus_frames"):
        add(f"  live vibrations replayed        : "
            f"{len(data['observed_stimulus_frames'])} at frames "
            f"{data['observed_stimulus_frames']}")
    add("")

    # The program's own valid-mating numbers, reconstructed exactly as
    # ended_mating_count()+1 does live: valid records numbered in END order.
    valid_number: dict[str, int] = {}
    counter = 0
    for record in sorted([m for m in program if m.end_s is not None], key=lambda m: m.end_s):
        if record.valid:
            counter += 1
            valid_number[record.event_id] = counter
    # Cross-check against the numbers the program actually stamped on each stimulus.
    stamped = {}
    for record in program:
        for punishment in record.punishments:
            number = punishment.get("valid_mating_number")
            if number is not None:
                stamped[record.event_id] = number
    mismatches = [(eid, valid_number.get(eid), n) for eid, n in stamped.items()
                  if valid_number.get(eid) != n]
    if mismatches:
        add(f"  note: reconstructed numbering differs from the stamped one on "
            f"{len(mismatches)} record(s); the stamped number is used where present.")
    valid_number.update(stamped)

    header = (f"{'true#':>5} {'true start':>10} {'true end':>10} {'dur':>7} | "
              f"{'prog records':>12} {'prog #':>18} | {'buzz?':>5} {'fired at':>9} | verdict")
    add(header)
    add("-" * len(header))

    parity_drift_at = None
    for true_mating in truth_session.matings:
        hits = [p for p in program
                if overlap(p.start_s, p.end_s, true_mating.start_s, true_mating.end_s) > 30]
        valid_hits = [p for p in hits if p.valid]
        numbers = [valid_number.get(p.event_id) for p in valid_hits]
        numbers = [n for n in numbers if n]

        buzzes = []
        for p in hits:
            for punishment in p.punishments:
                if punishment.get("delivered"):
                    buzzes.append((p, punishment))

        expected = truth_session.expected_buzz(true_mating.number)
        fired_at = []
        for p, punishment in buzzes:
            delivery = punishment.get("delivery_session_time_s")
            if delivery is not None:
                fired_at.append(delivery - true_mating.start_s)

        # verdict
        problems = []
        if not hits:
            problems.append("MISSED ENTIRELY (no program record overlaps this mating)")
        if len(valid_hits) > 1:
            problems.append(f"SPLIT into {len(valid_hits)} counted matings (+{len(valid_hits)-1} to the count)")
        if len(hits) > len(valid_hits) and valid_hits:
            problems.append(f"{len(hits)-len(valid_hits)} extra sub-threshold fragment(s)")
        if hits and not valid_hits:
            problems.append("counted as INVALID (consumed no protocol number)")
        merged_with = [p for p in valid_hits
                       if sum(1 for t in truth_session.matings
                              if overlap(p.start_s, p.end_s, t.start_s, t.end_s) > 30) > 1]
        if merged_with:
            problems.append("MERGED with an adjacent true mating (one record spans both)")
        if expected and not buzzes:
            problems.append("NO BUZZ although the protocol selected this mating")
        if not expected and buzzes:
            problems.append("BUZZED although the protocol did NOT select this mating")
        if len(buzzes) > 1:
            problems.append(f"{len(buzzes)} BUZZES inside one true mating")
        for offset in fired_at:
            if abs(offset - 480) > 60:
                problems.append(f"buzz landed {fmt_mmss(offset)} into the true mating, not 8:00")
        if numbers and numbers[0] != true_mating.number and parity_drift_at is None:
            parity_drift_at = true_mating.number
        if numbers and (numbers[0] % 2) != (true_mating.number % 2):
            problems.append(f"PARITY FLIPPED (program calls it #{numbers[0]}, truth is #{true_mating.number})")

        add(f"{true_mating.number:>5} {fmt(true_mating.start_s):>10} {fmt(true_mating.end_s):>10} "
            f"{fmt_mmss(true_mating.duration_s):>7} | "
            f"{len(hits):>4} ({len(valid_hits)} valid) {','.join(str(n) for n in numbers) or '-':>18} | "
            f"{'yes' if expected else 'no':>5} "
            f"{','.join(fmt_mmss(o) for o in fired_at) or '-':>9} | "
            f"{'; '.join(problems) if problems else 'ok'}")
        if true_mating.notes:
            add(f"{'':>5} sheet note: {true_mating.notes}")

    add("")
    if parity_drift_at:
        add(f"  >> the program's mating number first diverged from truth at true mating "
            f"#{parity_drift_at}; every later selection decision is made on the wrong number.")

    # every skipped stimulus, with the program's own reason
    add("")
    add("  SKIPPED / NOT-DELIVERED scheduled stimuli (program's own reason):")
    any_skip = False
    for p in program:
        for punishment in p.punishments:
            if punishment.get("delivered"):
                continue
            reason = punishment.get("skipped_reason") or "(no reason recorded)"
            any_skip = True
            add(f"    event {p.event_id:>12}  start {fmt(p.start_s)}  "
                f"dur {fmt_mmss(p.duration_s)}  valid={p.valid}  ->  {reason}")
    if not any_skip:
        add("    (none)")

    if log_path and os.path.exists(log_path):
        add("")
        add("  LOG counts:")
        text = open(log_path, errors="replace").read()
        for label, pattern in [
            ("MATING CONFIRMED", r">>> MATING CONFIRMED"),
            ("mating ended", r"V7 mating ended:"),
            ("same pair resumed (no new count)", r"same pair resumed, NO new count"),
            ("ended (coverage, pair-only)", r"ended \(coverage, pair-only\)"),
            ("post-stimulus dropout pending", r"post-stimulus dropout pending"),
            ("punishment triggered", r"Punishment triggered"),
            ("vibration skipped (not selected)", r"is not selected"),
            ("punishment skipped (other)", r"Punishment skipped"),
            ("duplicate stimulus blocked", r"Duplicate stimulus blocked"),
        ]:
            add(f"    {label:<38} {len(re.findall(pattern, text)):>5}")

    add("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="?", help="ov4, ov5, ...")
    parser.add_argument("summary", nargs="?", help="path to *_summary.json")
    parser.add_argument("--all", metavar="DIR", help="scan DIR for ov*_summary.json")
    parser.add_argument("--gt", default=GT_XLSX)
    args = parser.parse_args()

    truth = load_truth(args.gt)

    targets: list[tuple[str, str]] = []
    if args.all:
        for path in sorted(glob.glob(os.path.join(args.all, "ov*_summary.json"))):
            name = os.path.basename(path).split("_")[0]
            targets.append((name, path))
    elif args.session and args.summary:
        targets.append((args.session, args.summary))
    else:
        parser.error("give SESSION SUMMARY, or --all DIR")

    if not targets:
        print("no summaries found", file=sys.stderr)
        return 1

    for name, path in targets:
        log = path.replace("_summary.json", ".log")
        print(diagnose(name, path, truth, log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
