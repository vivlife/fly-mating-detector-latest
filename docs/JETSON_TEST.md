# Jetson stimulus-lock test

The package does not contain a TensorRT engine. Build `NEWEST_fp16.engine` on the Jetson where it
will run if you want TensorRT inference. You can also choose any compatible YOLO `.pt` file directly
in the GUI.

## Install

```bash
cd ~/Downloads
unzip aviv_mating.zip
cd aviv_mating
```

Optionally copy a Jetson-built `NEWEST_fp16.engine` beside `run_main.sh`. It is not required to open
the program or to select a `.pt` model.

Keep the old deployment folder unchanged until this test passes.

## Run one test session

Open `six_mating_vibration_optional_opto.py` in VS Code and click the **Run Python File** triangle.

In the GUI:

1. Start the camera and calibrate fly length.
2. Click `...` beside `Mating` and select the `.pt` or Jetson-built `.engine` you want to use. It
   loads immediately; an incompatible file shows an error but leaves the GUI running so you can choose
   another one.
3. Set `During mating at (min) = 2`, `Pulses = 10`, `Pulse (ms) = 500`, `Gaps = Yes`, and
   `Gap between pulses (ms) = 500`. Confirm that the bout-total preview reads `9.5 s`.
4. Set `Vibrations = Yes`, `During pulse on valid mating(s) = All`, and
   `After valid mating ends = No` for this test. For real sessions the valid-mating field
   also accepts any positive number (`3`), lists (`1,3,5`), and ranges (`2-4`). A selected number
   greater than `Stop after` produces a startup error instead of silently waiting for that mating.
5. For an optogenetic test, leave the preloaded `8 min ON, 28 min OFF` schedule, select the
   desired valid mating, and change `Optogenetics` to `Yes`. Leave it `No` for vibration-only work.
6. Start the experiment and observe at least one genuine mating through its configured stimulus.
7. Stop with `Stop & Save` after the post-stimulus behavior is visible.

## Pass criteria

- The relay delivers one 10-pulse bout for that scheduled timepoint.
- Detector dropout during or just after vibration does not end or increment the mating.
- A displaced returning pair within 20 fly lengths keeps the same mating number and original onset.
- A later true end still works; if the pair returns during the recovery window, the same mating resumes.
- The log contains `V7 stimulus hard lock armed` followed by
  `V7 stimulus hard lock observing actuator completion`.
- The delivered punishment in `_summary.json` has `stimulus_duration_s` near `9.5` and a non-null
  `hard_lock_until_session_time_s`.
- When optogenetics is enabled, the light turns on at the configured minute and turns off at its
  OFF transition or immediately when the selected mating ends, whichever occurs first.

The launcher does not change exposure, gain, white balance, or dynamic-framerate camera controls. It
uses fixed 10 FPS and does not require a particular model filename to open the GUI.
