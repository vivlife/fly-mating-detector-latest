# Overnight manual-stop experiment

This profile keeps one live mating session running until the operator clicks **Stop & Save**. It
delivers one vibration bout eight minutes into every confirmed mating and rotates the raw video
every three hours.

## Launch from VS Code

Open `vibration_8min_into_every_mating.py` and click the **Run Python File** triangle. Its shell
profile delegates model selection to `run_main.sh`, which selects `NEWEST.pt`. It keeps the same
fixed-10-FPS camera, mating, rejoin, and stimulus logic and does not change exposure, gain, white
balance, or other V4L2 controls.

## Confirm these GUI values

Before clicking **Start Experiment**, check:

- `Run until stopped = Yes`
- `During mating at (min) = 8`
- `Vibrations = Yes`
- `During pulse on valid mating(s) = All`
- `After valid mating ends = No`
- `Optogenetics = No`
- `Pulses = 10`
- `Pulse (ms) = 500`
- `Gaps = Yes`
- `Gap between pulses (ms) = 500`
- `Bout total = 9.5 s`
- FPS remains fixed at `10`

The duration and mating-count stop fields are disabled in manual-stop mode. Load the model, start
the camera, calibrate fly length, choose the output folder, and then start the experiment normally.

The pulse count, pulse length, and gap settings apply to every vibration bout in the session. Change
them before starting when the protocol requires another pattern. Setting **Gaps** to `No` disables
the gap-length field and keeps the relay continuously on across the selected pulse count. The gray
**Bout total** line updates as these fields change.

`All` applies to every confirmed mating and does not use internal tracker IDs. Mating onset is
retroactive: it is the first candidate frame of the pair that later passed confirmation, not the
later confirmation frame. The vibration is still subject to the normal scheduled-stimulus evidence
gate. If the pair model lacks current or recent evidence on the first processed frame at eight
minutes, the bout is recorded as skipped rather than fired late.

At eight minutes, an active mating has already exceeded the ordinary 240-second count floor. The
current box and trailing five-second pair-evidence gate still have to pass on the scheduled frame.

## Three-hour video files

The session starts with:

```text
<session prefix>_v1.mp4
```

At three hours the recorder closes and verifies `v1`, opens `v2`, and continues. Later files are
`v3`, `v4`, and so on. Rotation changes only the video writer. It does not reset:

- the monitor or current mating;
- mating counts or valid mating order;
- an eight-minute vibration timer;
- delivered-vibration records;
- the session log, summary JSON, or Excel logger.

The summary JSON contains `video_segments` and `artifacts.videos`, including each segment's path,
session start/end time, frame count, byte count, status, and integrity result.

## Crash and storage behavior

Closing an MP4 writes metadata needed to open it later. Each completed three-hour segment is closed,
checked for frames and bytes, and flushed to storage before the next segment begins. A hard Jetson
crash can still damage the segment that is open at that moment, but it should not damage earlier
finalized segments.

The overnight launcher also:

- keeps the atomic summary checkpoint at least every 30 seconds;
- checks output-disk free space once per minute;
- stops and finalizes the current segment if free space falls below 5 GiB;
- stops cleanly if a new segment cannot open or a video write raises an error;
- uses the existing camera and inference failure stops.

The program cannot finalize the active MP4 or Excel workbook after a sudden power loss, kernel crash,
or storage-device removal. For an important run, use stable power, keep the output drive firmly
connected, and start with substantially more than 5 GiB free.

## Stopping in the morning

Click **Stop & Save** once. Wait for the GUI to report that the experiment stopped and the data
saved before closing the program or disconnecting the output drive.

Afterward, check:

- every numbered MP4 opens;
- `_summary.json` reports `session_status: completed`;
- every video segment reports `status: finalized` and `ok: true`;
- `artifacts.integrity.errors` is empty;
- the `.xlsx` and `.log` files exist.
