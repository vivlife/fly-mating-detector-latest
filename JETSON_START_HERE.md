# Start `aviv_mating` on a Jetson

`aviv_mating.zip` is the Jetson deployment package built from the current repository commit. It
contains the live program, all experiment launchers, `models/NEWEST.pt`, the operator guides, and
the VS Code launcher. It does not contain a TensorRT engine.

The launchers request 640 x 480 MJPEG at 10 FPS. They do not change exposure, gain, white balance,
or dynamic-framerate controls.

## Install the folder

Copy `aviv_mating.zip` into the Jetson's `~/Downloads` folder. Keep the previous deployment until
the new one passes a short test.

Open a terminal on the Jetson and run:

```bash
cd ~/Downloads
mv aviv_mating "aviv_mating_previous_$(date +%Y%m%d_%H%M%S)" 2>/dev/null || true
unzip -q aviv_mating.zip
cd aviv_mating
cat SOURCE_COMMIT.txt
cd models
sha256sum -c NEWEST.pt.sha256
cd ..
```

The checksum command must report:

```text
NEWEST.pt: OK
```

## Check the Python environment

Run:

```bash
python3 -c "import cv2, openpyxl, serial, tkinter; from ultralytics import YOLO; print('Python dependencies OK')"
```

If only `openpyxl` is missing, install it with:

```bash
python3 -m pip install --user openpyxl
```

Do not replace the Jetson's PyTorch, CUDA, TensorRT, or Ultralytics installation immediately before
an experiment.

## Open an experiment in VS Code

Open the extracted folder:

```bash
code ~/Downloads/aviv_mating
```

In the VS Code Explorer, open the Python file whose name matches the experiment. Click the
**Run Python File** triangle in the upper-right corner.

| Open this file | Preset |
| --- | --- |
| `simple.py` | Basic setup window for control trial, vibration on/off, vibration minute(s), valid mating target(s), optogenetics, and run-until-stopped |
| `custom_experiment.py` | Base 10-FPS GUI; choose the target and stimulus schedule yourself |
| `vibration_30s_after_first_5_then_8min_into_6th.py` | One block: matings 1-5 vibrate 30 seconds after ending, mating 6 vibrates eight minutes after onset, then the session stops |
| `vibration_30s_after_each_except_8min_every_6th_overnight.py` | Repeat that six-mating pattern until **Stop & Save** |
| `vibration_8min_into_odd_matings.py` | Vibrate eight minutes into valid matings 1, 3, 5, and so on |
| `vibration_8min_into_even_matings.py` | Vibrate eight minutes into valid matings 2, 4, 6, and so on |
| `vibration_8min_into_every_mating.py` | Vibrate eight minutes into every valid mating until **Stop & Save** |
| `six_mating_vibration_optional_opto.py` | One six-mating block: 30 seconds after matings 1-5, eight minutes into mating 6, and editable optogenetics |

The Python wrapper calls the matching shell profile automatically. You do not need to open a
terminal, type the shell filename, or run `chmod`.

In `simple.py`, **Control trial = On** forces both vibration and optogenetics off. With control
mode off, vibration and optogenetics are independent. The mating-selection field accepts `All`, a
number such as `6`, a list such as `1,3,5`, a range such as `2-6`, or a repeating rule such as
`Every 6`. Optogenetics uses the existing 8-minute ON and 28-minute OFF schedule; the full live GUI
still lets you edit that schedule before starting.

If the camera image is unexpectedly dark, bright, or slow after another program changed its
settings, close all camera programs, unplug the USB camera for five seconds, reconnect it, and then
run:

```bash
v4l2-ctl -d /dev/video0 --get-fmt-video
v4l2-ctl -d /dev/video0 --get-parm
v4l2-ctl -d /dev/video0 --list-ctrls-menus
```

The active stream should use MJPG. The live launcher requests 10 FPS after the application opens
the camera. It intentionally leaves the camera's exposure controls alone.

## Complete the GUI setup

After the GUI opens:

1. Confirm that the **Mating** field points to `models/NEWEST.pt`, then click **Load**.
2. Click **Start Stream**. Confirm that the image exposure looks correct and the FPS display stays
   near `10.0 / 10.0`.
3. Click **Fly Length** and complete the calibration.
4. Enter the experiment name and choose a writable output folder.
5. Check the prefilled stop, vibration, and optogenetic fields for the experiment you intend to run.
6. Confirm **Pulses**, **Pulse (ms)**, **Gaps**, and **Gap between pulses (ms)**. The gray **Bout
   total** line shows the resulting duration; choosing `No` for **Gaps** produces continuous output.
7. Confirm that **Vibrations** is `Yes` for stimulated trials or `No` for controls.
8. Click **Start Experiment**.

Use **Stop & Save** to end a manual or overnight run. Wait for the final save message before closing
the window or removing the output drive.

## Optional Jetson TensorRT engine

Build a TensorRT engine separately on each Jetson. A Windows RTX engine cannot be used on the
Jetson. Name the Jetson engine `NEWEST_fp16.engine` and place it either:

```text
~/Downloads/aviv_mating/NEWEST_fp16.engine
```

or:

```text
~/Downloads/aviv_mating/models/NEWEST_fp16.engine
```

`run_main.sh` will prefer that engine over `models/NEWEST.pt`. Remove or rename the engine to return
to the `.pt` model.
