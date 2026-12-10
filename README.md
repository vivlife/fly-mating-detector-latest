# Fly mating detector

`aviv_mating` follows successive matings in a dish with one male and several females.
A YOLO model finds possible mating pairs in the video. The program uses detections over
time to confirm each mating and record when it began. That record lets it trigger
vibration or light at a chosen point in the mating sequence.

## Run an experiment

Start with the lab’s Jetson Orin Nano, USB camera, and an Arduino Zero set up to
drive the vibration plate or optogenetic light. Use a checkout of this repo or
unzip the Jetson deployment package into a new folder. Both include the
`models/NEWEST.pt` mating detector.

Use the Jetson’s Python environment with compatible builds of PyTorch and
Ultralytics. It also needs OpenCV, NumPy, pandas, Pillow, pyserial, openpyxl, and
Tkinter. From the project folder, check the environment and launch the setup window:

```bash
python3 -c "import cv2, numpy, pandas, PIL, serial, openpyxl, tkinter, torch, ultralytics"
python3 simple.py
```

You can also open `simple.py` in VS Code, select the Jetson’s Python interpreter,
and click **Run Python File**.

1. Choose a control or set the mating numbers and times for stimulation. Control
   mode turns off both vibration and light.
2. In the live window, check the **Mating** model field and click **Load**. Click
   **Start Stream**, check the camera image, and use **Fly Length** to calibrate.
3. Name the experiment, choose where to save it, and review the schedule and
   stop condition. Check that the camera and any stimulus hardware work before
   starting an experiment.
4. Click **Start Experiment**. When you’re done, click **Stop & Save** and wait for
   the final save message. Keep the video, log, JSON summary, and Excel file together.

The live launchers request 640 × 480 MJPEG at 10 FPS and leave exposure, gain, and
white balance as set on the camera. To use TensorRT, build the engine on the target
Jetson and put `NEWEST_fp16.engine` beside `run_main.sh` or in `models/`. The launcher
will use it by default when present.

### Presets

Run any of these files with `python3` or from VS Code. Review the prefilled
settings in the live window before starting.

| File | Schedule |
| --- | --- |
| `custom_experiment.py` | Set up a protocol directly in the live window |
| `vibration_8min_into_every_mating.py` | Vibrate eight minutes into every valid mating |
| `vibration_8min_into_odd_matings.py` | Vibrate eight minutes into odd-numbered valid matings |
| `vibration_8min_into_even_matings.py` | Vibrate eight minutes into even-numbered valid matings |
| `vibration_30s_after_first_5_then_8min_into_6th.py` | Vibrate 30 seconds after each of the first five matings, then eight minutes into mating six |
| `vibration_30s_after_each_except_8min_every_6th_overnight.py` | Repeat that six-mating schedule until stopped |
| `six_mating_vibration_optional_opto.py` | Run one six-mating block with editable light settings |

## Replay a recording

Run this from the project folder. Replace the video path, frame rate, and fly
length with values for your recording. The replay saves detections and a mating
summary without connecting to the Arduino.

```bash
FLY_MATING_PAIR_ONLY=1 python3 -m mating_detector_v7.offline_runner /path/to/video.mp4 \
  --mating-model models/NEWEST.pt --fps 10 --fly-length-px 32 --no-verify \
  --out detections.jsonl --summary replay_summary.json
```

To rerun the mating logic on the saved detections, use the same frame rate and fly
length:

```bash
FLY_MATING_PAIR_ONLY=1 python3 -m mating_detector_v7.offline_runner --report detections.jsonl \
  --fps 10 --fly-length-px 32 --no-verify --summary cached_replay_summary.json
```

Use `python3 -m mating_detector_v7.offline_runner --help` for other settings.

## Code and tests

The detector, mating state machine, GUI, and hardware code are in
[`mating_detector_v7/`](mating_detector_v7/). From a source checkout, run
`python3 -m pytest -q` to check the software. To build the deployment ZIP from a
clean checkout, run `python3 tools/build_jetson_bundle.py --output-root /path/to/new-output-folder`.
