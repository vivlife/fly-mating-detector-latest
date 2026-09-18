@echo off
setlocal EnableExtensions
title Later eight-minute dual-model harvest

REM Run the ten later scored eight-minute sessions through both 5070 engines.
REM Double-click with no arguments to process every row. An optional first
REM argument excludes comma-separated whole sessions as holdouts.

set "DOWNLOADS=%USERPROFILE%\Downloads"
set "RUNNER=%~dp0run_dual_model_overnight_harvest.cmd"
set "GROUND_TRUTH=%~dp0satiety8_later_scored.csv"
set "MEDIA_DIR=%DOWNLOADS%\aviv_mating_stuff\Vibration 8 min into every mating"
set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"
set "NEWEST_MODEL=%DOWNLOADS%\mating_train_v1\finetune_updated\weights\best_fp32.engine"
set "OUT_DIR=%DOWNLOADS%\satiety8_later_dual_model_harvest"
set "HOLDOUTS=%~1"

if not exist "%WITHOUT_MODEL%" if exist "%DOWNLOADS%\without_hn_5070.engine" set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070.engine"
if not exist "%NEWEST_MODEL%" if exist "%DOWNLOADS%\NEWEST_5070_fp32.engine" set "NEWEST_MODEL=%DOWNLOADS%\NEWEST_5070_fp32.engine"

if not exist "%RUNNER%" (
    echo ERROR: Shared dual-model runner not found:
    echo   %RUNNER%
    echo.
    pause
    exit /b 2
)

if not defined DUAL_HARVEST_PAUSE set "DUAL_HARVEST_PAUSE=1"
call "%RUNNER%" "%GROUND_TRUTH%" "%MEDIA_DIR%" "%WITHOUT_MODEL%" "%NEWEST_MODEL%" "%OUT_DIR%" "%HOLDOUTS%"
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
