@echo off
setlocal
cd /d "%~dp0\.."

REM Compare the stable baseline and optional transition-handoff profile on
REM Control3, mating91, and mating93 using one shared detection cache.

set "VIDEO_DIR=%~1"
set "MODEL=%~2"
set "FPS=%~3"
if "%VIDEO_DIR%"=="" set "VIDEO_DIR=%USERPROFILE%\Downloads"
if "%MODEL%"=="" set "MODEL=%~dp0..\WITHOUT.pt"
if "%FPS%"=="" set "FPS=10"

if not exist "%VIDEO_DIR%" (
    echo ERROR: Video folder not found: %VIDEO_DIR%
    exit /b 1
)
if not exist "%MODEL%" (
    echo ERROR: Model not found: %MODEL%
    echo Usage: tools\run_pair_transition_5070_compare.cmd "C:\video-folder" "C:\model.pt-or-engine" 10
    exit /b 1
)
python -c "import cv2, torch, ultralytics" 1>nul 2>nul
if errorlevel 1 (
    echo ERROR: Open this in the activated pytorch_env.
    exit /b 1
)

python tools\compare_pair_transition_replays.py ^
    --protocol tools\pair_transition_control3_mating91_93_protocol.csv ^
    --video-dir "%VIDEO_DIR%" ^
    --model "%MODEL%" ^
    --out "%VIDEO_DIR%\pair_transition_control3_mating91_93_5070" ^
    --fps %FPS%

if errorlevel 1 exit /b %errorlevel%
echo.
echo Results: %VIDEO_DIR%\pair_transition_control3_mating91_93_5070
exit /b 0
