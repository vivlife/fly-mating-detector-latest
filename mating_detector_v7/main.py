"""Choose between the live GUI and the offline replay command.

``python -m mating_detector_v7`` opens the GUI. ``--offline VIDEO`` runs model
inference on a recording, and ``--report JSONL`` replays cached detections without
loading a model. Arguments not consumed here are passed to ``offline_runner``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    """Parse the top-level mode and return the selected runner's exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="mating_detector_v7",
        description="Unified fly-mating detector. Default: launch the live GUI. "
                    "Use --offline to score a recorded clip, or --report to re-score a JSONL. "
                    "Extra flags are forwarded to the offline runner.",
    )
    parser.add_argument("--offline", metavar="VIDEO",
                        help="Run the offline harness on a recorded clip.")
    parser.add_argument("--report", metavar="JSONL",
                        help="Re-score a prior per-frame JSONL (no YOLO / no weights needed).")
    args, extra = parser.parse_known_args(argv)

    if args.offline or args.report:
        from .offline_runner import main as offline_main
        offline_argv: List[str] = []
        if args.report:
            offline_argv += ["--report", args.report]
        else:
            offline_argv += [args.offline]
        offline_argv += extra
        return offline_main(offline_argv)

    # GUI path -- requires a display; never invoked in the headless build/test path.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from .gui import MainApplication
    app = MainApplication()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
