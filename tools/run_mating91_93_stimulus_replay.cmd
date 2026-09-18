@echo off
setlocal
cd /d "%~dp0\.."

REM Replay mating91 and mating93 with their recorded Jetson stimulus times.
REM Arguments: VIDEO_DIR [MODEL] [FPS]. Results are written beside the videos.

set "VIDEO_DIR=%~1"
set "MODEL=%~2"
set "FPS=%~3"
if "%VIDEO_DIR%"=="" set "VIDEO_DIR=%USERPROFILE%\Downloads"
if "%MODEL%"=="" set "MODEL=%USERPROFILE%\Downloads\without_hn_5070_fp32.engine"
if "%FPS%"=="" set "FPS=10"

if not exist "%VIDEO_DIR%" (
    echo ERROR: Video folder not found: %VIDEO_DIR%
    exit /b 1
)
if not exist "%MODEL%" (
    echo ERROR: Model not found: %MODEL%
    echo Usage: tools\run_mating91_93_stimulus_replay.cmd "C:\video-folder" "C:\model.engine" 10
    exit /b 1
)
python -c "import cv2, torch, ultralytics" 1>nul 2>nul
if errorlevel 1 (
    echo ERROR: Open this in the activated pytorch_env.
    exit /b 1
)

python tools\replay_jetson_stimuli.py ^
    --protocol tools\mating91_93_ground_truth_and_jetson_stimuli.csv ^
    --video-dir "%VIDEO_DIR%" ^
    --model "%MODEL%" ^
    --out "%VIDEO_DIR%\mating91_93_5070_replay" ^
    --fps %FPS%

if errorlevel 1 exit /b %errorlevel%
echo.
echo Results: %VIDEO_DIR%\mating91_93_5070_replay\mating91_93_replay_comparison.csv
exit /b 0
