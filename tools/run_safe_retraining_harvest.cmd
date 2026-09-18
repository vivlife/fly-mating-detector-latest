@echo off
setlocal

REM Run the conservative frame harvester with explicit video-level holdouts.
REM No YOLO label files are created; every selected image requires human review.

if "%~5"=="" (
    echo Usage:
    echo   call run_safe_retraining_harvest.cmd GROUND_TRUTH.csv VIDEO_DIR SUMMARY_DIR MODEL OUT_DIR [HOLDOUTS]
    echo.
    echo HOLDOUTS is an optional comma-separated list of whole-video keys.
    echo SUMMARY_DIR may equal VIDEO_DIR when the CSV lists every physical
    echo vibration and sets stimulus_log_complete=1.
    exit /b 2
)

set "SCRIPT=%~dp0harvest_safe_retraining_frames.py"
set "GROUND_TRUTH=%~1"
set "VIDEO_DIR=%~2"
set "SUMMARY_DIR=%~3"
set "MODEL=%~4"
set "OUT_DIR=%~5"
set "HOLDOUTS=%~6"

if not exist "%SCRIPT%" (
    echo ERROR: Missing %SCRIPT%
    exit /b 2
)

python "%SCRIPT%" ^
    --gt "%GROUND_TRUTH%" ^
    --video-dir "%VIDEO_DIR%" ^
    --summary-dir "%SUMMARY_DIR%" ^
    --model "%MODEL%" ^
    --out "%OUT_DIR%" ^
    --holdout "%HOLDOUTS%" ^
    --boundary-buffer 10 ^
    --stimulus-default-duration 10 ^
    --stimulus-padding 0 ^
    --sample-every 1 ^
    --min-gap 7 ^
    --hard-per-mating 8 ^
    --diverse-per-mating 12 ^
    --negative-review-per-video 5 ^
    --hard-conf 0.35 ^
    --negative-conf 0.35 ^
    --device 0 ^
    --imgsz 640

exit /b %errorlevel%
