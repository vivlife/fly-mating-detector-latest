#!/usr/bin/env python3
"""Choose a basic stimulus protocol, then open the tested live GUI."""

from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Optional

from experiment_launcher import run_profile


def _normalize_minutes(raw: str) -> str:
    """Validate comma-separated non-negative minute values."""
    values = []
    try:
        for token in raw.split(","):
            text = token.strip()
            if not text:
                raise ValueError
            value = float(text)
            if not math.isfinite(value) or value < 0:
                raise ValueError
            values.append(value)
    except ValueError as exc:
        raise ValueError(
            "Vibration time must be a non-negative number of minutes. "
            "Use commas for multiple times, such as 3,8."
        ) from exc
    if not values:
        raise ValueError("Enter at least one vibration time.")
    return ",".join(f"{value:g}" for value in values)


def _parse_stop_after(raw: str) -> int:
    """Return a non-negative valid-mating stop target."""
    text = raw.strip()
    try:
        value = int(text) if text else 0
    except ValueError as exc:
        raise ValueError("Stop after must be a whole number.") from exc
    if value < 0:
        raise ValueError("Stop after cannot be negative.")
    return value


def build_simple_environment(
    *,
    control_trial: bool,
    vibrations_enabled: bool,
    vibration_minutes: str,
    mating_selection: str,
    optogenetics_enabled: bool,
    run_until_stopped: bool,
    stop_after: str,
) -> Dict[str, str]:
    """Validate the simple form and return live-GUI default overrides."""
    from mating_detector_v7.gui import (
        parse_vibration_mating_selection,
        validate_vibration_mating_selection,
    )

    stop_target = 0 if run_until_stopped else _parse_stop_after(stop_after)

    if control_trial:
        vibrations_enabled = False
        optogenetics_enabled = False

    normalized_minutes = (
        _normalize_minutes(vibration_minutes)
        if vibrations_enabled
        else "8"
    )
    selection_text = (
        mating_selection.strip()
        if vibrations_enabled or optogenetics_enabled
        else "All"
    )
    selection = parse_vibration_mating_selection(
        selection_text,
        field_label="Mating(s)",
    )
    validate_vibration_mating_selection(
        selection,
        stop_target,
        selection_label="Selected mating",
    )

    profile = "simple_control" if control_trial else "simple_experiment"
    return {
        "FLY_MATING_PROFILE_NAME": profile,
        "FLY_MATING_DEFAULT_VIBRATIONS": "1" if vibrations_enabled else "0",
        "FLY_MATING_DEFAULT_DURING_VIBRATION_MIN": normalized_minutes,
        "FLY_MATING_DEFAULT_DURING_VIBRATION_MATINGS": selection_text,
        "FLY_MATING_DEFAULT_POST_MATING_VIBRATIONS": "0",
        "FLY_MATING_DEFAULT_OPTOGENETICS": (
            "1" if optogenetics_enabled else "0"
        ),
        "FLY_MATING_DEFAULT_OPTOGENETIC_MATINGS": selection_text,
        "FLY_MATING_DEFAULT_OPTOGENETIC_SCHEDULE": "8:on,28:off",
        "FLY_MATING_DEFAULT_RUN_UNTIL_STOPPED": (
            "1" if run_until_stopped else "0"
        ),
        "FLY_MATING_STOP_AFTER_MATINGS": str(stop_target),
        "FLY_MATING_VIDEO_SEGMENT_S": "10800",
        "FLY_MATING_VIDEO_MIN_FREE_GB": "5",
        "FLY_MATING_VIDEO_DISK_CHECK_INTERVAL_S": "60",
    }


class SimpleProtocolWindow:
    """Collect basic protocol choices before opening the live application."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.environment: Optional[Dict[str, str]] = None

        root.title("Simple mating experiment")
        root.resizable(False, False)

        container = ttk.Frame(root, padding=14)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(1, weight=1)

        self.control_var = tk.StringVar(value="Off")
        self.vibration_var = tk.StringVar(value="On")
        self.vibration_minutes_var = tk.StringVar(value="8")
        self.mating_selection_var = tk.StringVar(value="All")
        self.optogenetics_var = tk.StringVar(value="Off")
        self.run_until_stopped_var = tk.StringVar(value="Off")
        self.stop_after_var = tk.StringVar(value="0")

        ttk.Label(
            container,
            text="Choose the protocol, then open the live camera GUI.",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))

        self.control_input = self._add_switch(
            container,
            row=1,
            label="Control trial",
            variable=self.control_var,
        )
        ttk.Label(
            container,
            text="On forces vibration and optogenetics off",
            foreground="gray",
        ).grid(row=1, column=2, sticky="w", padx=(8, 0))

        self.vibration_input = self._add_switch(
            container,
            row=2,
            label="Vibration",
            variable=self.vibration_var,
        )

        ttk.Label(container, text="Vibration minute(s)").grid(
            row=3, column=0, sticky="w", pady=4
        )
        self.vibration_minutes_input = ttk.Entry(
            container,
            textvariable=self.vibration_minutes_var,
            width=18,
        )
        self.vibration_minutes_input.grid(row=3, column=1, sticky="ew", pady=4)
        ttk.Label(container, text="Example: 3 or 3,8", foreground="gray").grid(
            row=3, column=2, sticky="w", padx=(8, 0)
        )

        ttk.Label(container, text="On valid mating(s)").grid(
            row=4, column=0, sticky="w", pady=4
        )
        self.mating_selection_input = ttk.Entry(
            container,
            textvariable=self.mating_selection_var,
            width=18,
        )
        self.mating_selection_input.grid(row=4, column=1, sticky="ew", pady=4)
        ttk.Label(
            container,
            text="All, 6, 1,3,5, Every 6",
            foreground="gray",
        ).grid(row=4, column=2, sticky="w", padx=(8, 0))

        self.optogenetics_input = self._add_switch(
            container,
            row=5,
            label="Optogenetics",
            variable=self.optogenetics_var,
        )
        ttk.Label(
            container,
            text="On uses 8 min ON, 28 min OFF; editable later",
            foreground="gray",
        ).grid(row=5, column=2, sticky="w", padx=(8, 0))

        self.run_until_stopped_input = self._add_switch(
            container,
            row=6,
            label="Run until stopped",
            variable=self.run_until_stopped_var,
        )

        ttk.Label(container, text="Stop after valid matings").grid(
            row=7, column=0, sticky="w", pady=4
        )
        self.stop_after_input = ttk.Entry(
            container,
            textvariable=self.stop_after_var,
            width=18,
        )
        self.stop_after_input.grid(row=7, column=1, sticky="ew", pady=4)
        ttk.Label(
            container,
            text="0 uses the normal duration",
            foreground="gray",
        ).grid(row=7, column=2, sticky="w", padx=(8, 0))

        ttk.Separator(container).grid(
            row=8, column=0, columnspan=3, sticky="ew", pady=10
        )
        ttk.Button(
            container,
            text="Open live experiment",
            command=self._accept,
        ).grid(row=9, column=0, columnspan=3, pady=(0, 2))

        self.control_input.bind("<<ComboboxSelected>>", self._sync_controls)
        self.vibration_input.bind("<<ComboboxSelected>>", self._sync_controls)
        self.optogenetics_input.bind("<<ComboboxSelected>>", self._sync_controls)
        self.run_until_stopped_input.bind(
            "<<ComboboxSelected>>",
            self._sync_controls,
        )
        self._sync_controls()

    @staticmethod
    def _add_switch(
        parent: ttk.Frame,
        *,
        row: int,
        label: str,
        variable: tk.StringVar,
    ) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        widget = ttk.Combobox(
            parent,
            textvariable=variable,
            values=("On", "Off"),
            state="readonly",
            width=15,
        )
        widget.grid(row=row, column=1, sticky="ew", pady=4)
        return widget

    @staticmethod
    def _is_on(variable: tk.StringVar) -> bool:
        return variable.get().strip().casefold() == "on"

    def _sync_controls(self, *_args) -> None:
        control_trial = self._is_on(self.control_var)
        if control_trial:
            self.vibration_var.set("Off")
            self.optogenetics_var.set("Off")

        stimulus_state = "disabled" if control_trial else "readonly"
        self.vibration_input.configure(state=stimulus_state)
        self.optogenetics_input.configure(state=stimulus_state)

        vibration_active = (
            not control_trial and self._is_on(self.vibration_var)
        )
        any_stimulus_active = vibration_active or (
            not control_trial and self._is_on(self.optogenetics_var)
        )
        self.vibration_minutes_input.configure(
            state=("normal" if vibration_active else "disabled")
        )
        self.mating_selection_input.configure(
            state=("normal" if any_stimulus_active else "disabled")
        )
        self.stop_after_input.configure(
            state=(
                "disabled"
                if self._is_on(self.run_until_stopped_var)
                else "normal"
            )
        )

    def _accept(self) -> None:
        try:
            self.environment = build_simple_environment(
                control_trial=self._is_on(self.control_var),
                vibrations_enabled=self._is_on(self.vibration_var),
                vibration_minutes=self.vibration_minutes_var.get(),
                mating_selection=self.mating_selection_var.get(),
                optogenetics_enabled=self._is_on(self.optogenetics_var),
                run_until_stopped=self._is_on(self.run_until_stopped_var),
                stop_after=self.stop_after_var.get(),
            )
        except ValueError as exc:
            messagebox.showerror("Invalid simple experiment", str(exc))
            return
        self.root.destroy()

    def run(self) -> Optional[Dict[str, str]]:
        """Return environment overrides, or None when the window is closed."""
        self.root.mainloop()
        return self.environment


def main() -> int:
    root = tk.Tk()
    environment = SimpleProtocolWindow(root).run()
    if environment is None:
        return 0
    os.environ.update(environment)
    return run_profile("run_main.sh")


if __name__ == "__main__":
    raise SystemExit(main())
