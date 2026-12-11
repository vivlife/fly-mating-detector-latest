# Fly mating detector

This program uses video to follow one male fruit fly through successive matings.
It confirms each mating from several frames, records when it started, and can
trigger vibration or light at a set time in a chosen mating.

## Run an experiment

On the Jetson Orin Nano, connect the USB camera and the Arduino Zero that drives
the vibration plate or light. Use the Jetson’s Python environment with PyTorch,
Ultralytics, OpenCV, NumPy, pandas, Pillow, pyserial, openpyxl, and Tkinter.

Start the program from the project folder.

```bash
bash run_main.sh
```

1. Click **Load** to load the mating model. The project includes `models/NEWEST.pt`.
2. Click **Start Stream** and use **Fly Length** to calibrate.
3. Name the experiment and choose an output folder. Set when to deliver vibration
   or light and when to end the session. For a control, set **Vibrations** and
   **Optogenetics** to **No**.
4. Click **Start Experiment**. When you’re done, click **Stop & Save** and wait for
   the video and session files to finish saving.

## Replay a recording

Use the video path, frame rate, and fly length for your session. The command
saves the detections and a summary of the matings.

```bash
FLY_MATING_PAIR_ONLY=1 python3 -m mating_detector_v7.offline_runner /path/to/video.mp4 \
  --mating-model models/NEWEST.pt --fps 10 --fly-length-px 32 --no-verify \
  --out detections.jsonl --summary replay_summary.json
```

Use the same frame rate and fly length when replaying the saved detections.

```bash
FLY_MATING_PAIR_ONLY=1 python3 -m mating_detector_v7.offline_runner --report detections.jsonl \
  --fps 10 --fly-length-px 32 --no-verify --summary cached_replay_summary.json
```

Use `python3 -m mating_detector_v7.offline_runner --help` for other settings.

## Source checkout

The detector, mating logic, and interface are in [`mating_detector_v7/`](mating_detector_v7/).
Run the tests with `python3 -m pytest -q`. To make a Jetson ZIP, run
`python3 tools/build_jetson_bundle.py --output-root /path/to/new-output-folder` from a clean checkout.
