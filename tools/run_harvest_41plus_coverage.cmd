@echo off
setlocal

REM Add 30-second coverage frames to the existing 41-plus hard-example harvest.
REM The command resumes an existing output folder and skips the held-out mating49/50 videos.

set "ROOT=%USERPROFILE%\Downloads"
set "SCRIPT=%ROOT%\harvest_hard_examples.py"
set "GROUND_TRUTH=%ROOT%\ground_truth_41plus.csv"
set "OUTPUT=%ROOT%\harvest_41plus_without_hn_engine_v2"

if not exist "%SCRIPT%" (
    echo ERROR: Missing %SCRIPT%
    exit /b 1
)
if not exist "%GROUND_TRUTH%" (
    echo ERROR: Missing %GROUND_TRUTH%
    exit /b 1
)

python -c "import cv2" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Open this from the activated pytorch_env; its Python must import cv2.
    exit /b 1
)

python "%SCRIPT%" ^
    --gt "%GROUND_TRUTH%" ^
    --video-dir "%ROOT%" ^
    --out "%OUTPUT%" ^
    --holdout mating49,mating50 ^
    --coverage-only ^
    --coverage-spacing 30 ^
    --resume

if errorlevel 1 exit /b %errorlevel%

echo.
echo Coverage supplement complete: %OUTPUT%
echo Hand-label every UNLABELED image in mating_coverage and blackouts.
exit /b 0
