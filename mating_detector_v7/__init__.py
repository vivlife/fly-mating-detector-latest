"""Fly-mating detection for live Jetson experiments and offline replay.

The current live profile uses one model that draws a box around a mating pair.
That box is only frame-level evidence: the monitor must see a persistent run
before it creates a mating, and it applies separate rules for ending, rejoining,
counting, and scheduling stimuli.

This package does not import its heavy submodules here. Keeping initialization
small lets logic tests import individual modules without first loading OpenCV,
Ultralytics, Tkinter, or serial hardware support.
"""

import os

# PyTorch and OpenCV can load different OpenMP runtimes in the same Windows
# Conda process. Without this compatibility setting, that combination aborts
# before inference starts. ``setdefault`` preserves an explicit operator choice.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "7.0.0"
