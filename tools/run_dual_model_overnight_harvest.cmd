@echo off
setlocal EnableExtensions
title Dual-model mating-frame harvest

REM Run BOTH 5070 engines over segmented Jetson recordings.
REM
REM Double-click with no arguments for the standard 30-second/sixth-mating
REM folder in Downloads. Advanced callers may still provide all paths:
REM   call run_dual_model_overnight_harvest.cmd GT.csv MEDIA_DIR WITHOUT.engine NEWEST.engine OUT_DIR [HOLDOUTS] [SUMMARY_DIR]

set "SCRIPT=%~dp0harvest_dual_model_frames.py"
set "EXIT_CODE=0"
set "PAUSE_ON_EXIT=0"
if /I "%DUAL_HARVEST_PAUSE%"=="1" set "PAUSE_ON_EXIT=1"

if "%~1"=="" goto :standard_run
if "%~5"=="" goto :usage_error

set "GROUND_TRUTH=%~1"
set "MEDIA_DIR=%~2"
set "WITHOUT_MODEL=%~3"
set "NEWEST_MODEL=%~4"
set "OUT_DIR=%~5"
set "HOLDOUTS=%~6"
set "SUMMARY_DIR=%~7"
if not defined SUMMARY_DIR set "SUMMARY_DIR=%MEDIA_DIR%"
goto :validate

:standard_run
REM These are the verified paths on CRICKMOREPC. The ground-truth CSV may sit
REM beside this launcher or inside the copied media folder.
set "PAUSE_ON_EXIT=1"
set "DOWNLOADS=%USERPROFILE%\Downloads"
set "MEDIA_DIR=%DOWNLOADS%\Vib 30 sec after each mate + vib 8 min into 6th mate"
set "GROUND_TRUTH=%MEDIA_DIR%\30_sec_ground_truth.csv"
if not exist "%GROUND_TRUTH%" if exist "%~dp030_sec_ground_truth.csv" set "GROUND_TRUTH=%~dp030_sec_ground_truth.csv"
set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"
set "NEWEST_MODEL=%DOWNLOADS%\mating_train_v1\finetune_updated\weights\best_fp32.engine"
set "OUT_DIR=%DOWNLOADS%\30_sec_dual_model_harvest"
set "HOLDOUTS=%DUAL_HARVEST_HOLDOUTS%"
set "SUMMARY_DIR=%MEDIA_DIR%"
goto :validate

:usage_error
echo.
echo ERROR: Custom mode needs at least five arguments.
echo.
echo Usage:
echo   call run_dual_model_overnight_harvest.cmd GROUND_TRUTH.csv MEDIA_DIR WITHOUT.engine NEWEST.engine OUT_DIR [HOLDOUTS] [SUMMARY_DIR]
echo.
echo Double-click this file with no arguments to use the standard Downloads paths.
set "EXIT_CODE=2"
goto :finish

:validate
if not exist "%SCRIPT%" (
    echo ERROR: Harvester script not found:
    echo   %SCRIPT%
    set "EXIT_CODE=2"
    goto :finish
)
if not exist "%MEDIA_DIR%\" (
    echo ERROR: Media folder not found:
    echo   %MEDIA_DIR%
    echo.
    echo Copy the complete video folder into Downloads with that exact name.
    set "EXIT_CODE=2"
    goto :finish
)
if not exist "%SUMMARY_DIR%\" (
    echo ERROR: Summary folder not found:
    echo   %SUMMARY_DIR%
    set "EXIT_CODE=2"
    goto :finish
)
if not exist "%GROUND_TRUTH%" (
    echo ERROR: Ground-truth CSV not found:
    echo   %GROUND_TRUTH%
    echo.
    echo Copy the requested CSV beside its launcher or pass its full path.
    set "EXIT_CODE=2"
    goto :finish
)
if not exist "%WITHOUT_MODEL%" (
    echo ERROR: WITHOUT TensorRT engine not found:
    echo   %WITHOUT_MODEL%
    set "EXIT_CODE=2"
    goto :finish
)
if not exist "%NEWEST_MODEL%" (
    echo ERROR: NEWEST TensorRT engine not found:
    echo   %NEWEST_MODEL%
    set "EXIT_CODE=2"
    goto :finish
)

REM A double-click does not activate Conda. Prefer an explicit override, then
REM the known pytorch_env, then the active Conda interpreter, then PATH.
set "PYTHON_BIN="
if defined DUAL_HARVEST_PYTHON if exist "%DUAL_HARVEST_PYTHON%" set "PYTHON_BIN=%DUAL_HARVEST_PYTHON%"
if not defined PYTHON_BIN if exist "%USERPROFILE%\anaconda\envs\pytorch_env\python.exe" set "PYTHON_BIN=%USERPROFILE%\anaconda\envs\pytorch_env\python.exe"
if not defined PYTHON_BIN if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_BIN=%CONDA_PREFIX%\python.exe"
if not defined PYTHON_BIN (
    for /f "delims=" %%P in ('where python 2^>nul') do if not defined PYTHON_BIN set "PYTHON_BIN=%%P"
)
if not defined PYTHON_BIN (
    echo ERROR: Python was not found.
    echo Expected:
    echo   %USERPROFILE%\anaconda\envs\pytorch_env\python.exe
    set "EXIT_CODE=2"
    goto :finish
)

echo.
echo Checking the Python environment:
echo   %PYTHON_BIN%
"%PYTHON_BIN%" -c "import cv2, torch, tensorrt; from ultralytics import YOLO; print('Python, CUDA libraries, Ultralytics, and TensorRT imports OK')"
if errorlevel 1 (
    echo.
    echo ERROR: The selected Python cannot import the required GPU packages.
    echo Set DUAL_HARVEST_PYTHON to the full path of the working environment's python.exe.
    set "EXIT_CODE=2"
    goto :finish
)

echo.
echo ============================================================
echo Dual-model harvest
echo ============================================================
echo Ground truth : %GROUND_TRUTH%
echo Media folder : %MEDIA_DIR%
echo Summary folder: %SUMMARY_DIR%
echo WITHOUT      : %WITHOUT_MODEL%
echo NEWEST       : %NEWEST_MODEL%
echo Output       : %OUT_DIR%
if defined HOLDOUTS echo Holdouts     : %HOLDOUTS%
if not defined HOLDOUTS echo Holdouts     : none
echo Started      : %date% %time%
echo ============================================================
echo.

"%PYTHON_BIN%" -u "%SCRIPT%" ^
    --gt "%GROUND_TRUTH%" ^
    --video-dir "%MEDIA_DIR%" ^
    --summary-dir "%SUMMARY_DIR%" ^
    --model "WITHOUT=%WITHOUT_MODEL%" ^
    --model "NEWEST=%NEWEST_MODEL%" ^
    --out "%OUT_DIR%" ^
    --holdout "%HOLDOUTS%" ^
    --sample-every 1 ^
    --boundary-buffer 10 ^
    --stimulus-default-duration 10 ^
    --stimulus-padding 5 ^
    --min-gap 7 ^
    --low-true-per-mating 12 ^
    --high-false-per-session 25 ^
    --post-end-per-mating 10 ^
    --post-end-window 120 ^
    --detect-floor 0.01 ^
    --false-positive-min-conf 0.12 ^
    --device 0 ^
    --imgsz 640 ^
    --resume

set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
    echo Harvest completed successfully.
    echo Results:
    echo   %OUT_DIR%
) else (
    echo ERROR: Harvest stopped with exit code %EXIT_CODE%.
    echo Read the final messages above; they identify the missing path or processing error.
)
echo Finished: %date% %time%

:finish
if "%PAUSE_ON_EXIT%"=="1" (
    echo.
    echo Press any key to close this window.
    pause >nul
)
endlocal & exit /b %EXIT_CODE%
