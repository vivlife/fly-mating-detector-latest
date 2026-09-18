@echo off
setlocal EnableExtensions
title Recent novel dual-model frame harvest

REM Run the 17 scored sessions that were absent from prior harvest outputs and
REM the current NEWEST training manifest. Each batch resumes completed sessions.

set "DOWNLOADS=%USERPROFILE%\Downloads"
set "RUNNER=%~dp0run_dual_model_overnight_harvest.cmd"
set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"
set "NEWEST_MODEL=%DOWNLOADS%\mating_train_v1\finetune_updated\weights\best_fp32.engine"

if not exist "%WITHOUT_MODEL%" if exist "%DOWNLOADS%\without_hn_5070.engine" set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070.engine"
if not exist "%NEWEST_MODEL%" if exist "%DOWNLOADS%\NEWEST_5070_fp32.engine" set "NEWEST_MODEL=%DOWNLOADS%\NEWEST_5070_fp32.engine"

set "DUAL_HARVEST_PAUSE=0"

call :run_batch "Three-minute sessions" "%~dp0recent_three_min_scored.csv" "%DOWNLOADS%\aviv_mating_stuff\Vib 3 min into each mating" "%DOWNLOADS%\recent_3min_dual_model_harvest"
if errorlevel 1 goto :failed

call :run_batch "Every-other-mating sessions" "%~dp0recent_every_other_scored.csv" "%DOWNLOADS%\aviv_mating_stuff\Vibration every other mating overnight" "%DOWNLOADS%\recent_every_other_dual_model_harvest"
if errorlevel 1 goto :failed

call :run_batch "Later eight-minute sessions" "%~dp0satiety8_later_scored.csv" "%DOWNLOADS%\aviv_mating_stuff\Vibration 8 min into every mating" "%DOWNLOADS%\satiety8_later_dual_model_harvest"
if errorlevel 1 goto :failed

echo.
echo All three harvest batches completed successfully.
endlocal & exit /b 0

:run_batch
echo.
echo ============================================================
echo %~1
echo ============================================================
call "%RUNNER%" "%~2" "%~3" "%WITHOUT_MODEL%" "%NEWEST_MODEL%" "%~4" ""
exit /b %ERRORLEVEL%

:failed
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo ERROR: The combined harvest stopped with exit code %EXIT_CODE%.
echo Fix the reported path or processing error, then run the same command again.
echo Completed sessions will be skipped because resume mode is enabled.
endlocal & exit /b %EXIT_CODE%
