@echo off
setlocal EnableExtensions
title Build frames_for_label

REM Build one labeling folder from the completed 30-second harvest plus the 12
REM selected training sessions. The six final-test sessions are hard holdouts.

set "DOWNLOADS=%USERPROFILE%\Downloads"
REM %~dp0 always ends in a backslash. Passing that value as a quoted Python
REM argument can escape the closing quote and absorb every following option.
REM Appending a dot keeps the same directory while removing that ambiguity.
set "PACKAGE_DIR=%~dp0."
set "DUAL_RUNNER=%PACKAGE_DIR%\run_dual_model_overnight_harvest.cmd"
set "COVERAGE_SCRIPT=%PACKAGE_DIR%\harvest_true_mating_coverage.py"
set "ORGANIZER_SCRIPT=%PACKAGE_DIR%\organize_frames_for_label.py"
set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"
set "NEWEST_MODEL=%DOWNLOADS%\mating_train_v1\finetune_updated\weights\best_fp32.engine"

if not exist "%WITHOUT_MODEL%" if exist "%DOWNLOADS%\without_hn_5070.engine" set "WITHOUT_MODEL=%DOWNLOADS%\without_hn_5070.engine"
if not exist "%NEWEST_MODEL%" if exist "%DOWNLOADS%\NEWEST_5070_fp32.engine" set "NEWEST_MODEL=%DOWNLOADS%\NEWEST_5070_fp32.engine"

set "THREE_MEDIA=%DOWNLOADS%\aviv_mating_stuff\Vib 3 min into each mating"
set "EVERY_OTHER_MEDIA=%DOWNLOADS%\aviv_mating_stuff\Vibration every other mating overnight"
set "EIGHT_MEDIA=%DOWNLOADS%\aviv_mating_stuff\Vibration 8 min into every mating"
set "THIRTY_MEDIA=%DOWNLOADS%\Vib 30 sec after each mate + vib 8 min into 6th mate"
set "MATING89_MEDIA=%DOWNLOADS%"

set "THREE_GT=%PACKAGE_DIR%\recent_three_min_scored.csv"
set "EVERY_OTHER_GT=%PACKAGE_DIR%\recent_every_other_scored.csv"
set "EIGHT_GT=%PACKAGE_DIR%\satiety8_later_scored.csv"
set "THIRTY_GT=%PACKAGE_DIR%\30_sec_ground_truth.csv"
set "MATING89_GT=%PACKAGE_DIR%\mating89_training_scored.csv"

set "PRIOR_CONFIDENCE=%DOWNLOADS%\30_sec_dual_model_harvest"
set "NEW_CONFIDENCE=%DOWNLOADS%\new_12_dual_model_harvest"
set "COVERAGE_ROOT=%DOWNLOADS%\true_mating_coverage_75"
set "FINAL_OUTPUT=%DOWNLOADS%\frames_for_label"

set "THREE_HOLDOUTS=mating61,mating67"
set "EVERY_OTHER_HOLDOUTS=ov8_20260726_171141_289277"
set "EIGHT_HOLDOUTS=37_8min,40_8min,41_8min"

call :find_python
if errorlevel 1 goto :failed
call :validate_inputs
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo frames_for_label build
echo ============================================================
echo Started       : %date% %time%
echo WITHOUT       : %WITHOUT_MODEL%
echo NEWEST        : %NEWEST_MODEL%
echo Prior harvest : %PRIOR_CONFIDENCE%
echo Final folder  : %FINAL_OUTPUT%
echo Holdouts      : mating61, mating67, ov8, 37_8min, 40_8min, 41_8min
echo ============================================================

set "DUAL_HARVEST_PAUSE=0"

call :confidence_batch "1/4 Three-minute confidence harvest" "%THREE_GT%" "%THREE_MEDIA%" "%NEW_CONFIDENCE%\three_min" "%THREE_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :confidence_batch "2/4 Every-other confidence harvest" "%EVERY_OTHER_GT%" "%EVERY_OTHER_MEDIA%" "%NEW_CONFIDENCE%\every_other" "%EVERY_OTHER_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :confidence_batch "3/4 Eight-minute confidence harvest" "%EIGHT_GT%" "%EIGHT_MEDIA%" "%NEW_CONFIDENCE%\eight_min" "%EIGHT_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :confidence_batch "4/4 mating89 confidence harvest" "%MATING89_GT%" "%MATING89_MEDIA%" "%NEW_CONFIDENCE%\mating89" "" "%PACKAGE_DIR%"
if errorlevel 1 goto :failed

call :coverage_batch "1/5 Existing 30-second coverage" "%THIRTY_GT%" "%THIRTY_MEDIA%" "%COVERAGE_ROOT%\thirty_second" "%PRIOR_CONFIDENCE%" "" ""
if errorlevel 1 goto :failed
call :coverage_batch "2/5 Three-minute coverage" "%THREE_GT%" "%THREE_MEDIA%" "%COVERAGE_ROOT%\three_min" "%NEW_CONFIDENCE%\three_min" "%THREE_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :coverage_batch "3/5 Every-other coverage" "%EVERY_OTHER_GT%" "%EVERY_OTHER_MEDIA%" "%COVERAGE_ROOT%\every_other" "%NEW_CONFIDENCE%\every_other" "%EVERY_OTHER_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :coverage_batch "4/5 Eight-minute coverage" "%EIGHT_GT%" "%EIGHT_MEDIA%" "%COVERAGE_ROOT%\eight_min" "%NEW_CONFIDENCE%\eight_min" "%EIGHT_HOLDOUTS%" ""
if errorlevel 1 goto :failed
call :coverage_batch "5/5 mating89 coverage" "%MATING89_GT%" "%MATING89_MEDIA%" "%COVERAGE_ROOT%\mating89" "%NEW_CONFIDENCE%\mating89" "" "%PACKAGE_DIR%"
if errorlevel 1 goto :failed

if exist "%FINAL_OUTPUT%\BUILD_COMPLETE.json" (
    echo.
    echo [merge skip] %FINAL_OUTPUT% already has BUILD_COMPLETE.json.
    echo Delete that folder before rerunning if you intentionally want to rebuild it.
    goto :success
)

echo.
echo ============================================================
echo Final merge into frames_for_label
echo ============================================================
"%PYTHON_BIN%" -u "%ORGANIZER_SCRIPT%" ^
    --confidence-root "%PRIOR_CONFIDENCE%" ^
    --confidence-root "%NEW_CONFIDENCE%\three_min" ^
    --confidence-root "%NEW_CONFIDENCE%\every_other" ^
    --confidence-root "%NEW_CONFIDENCE%\eight_min" ^
    --confidence-root "%NEW_CONFIDENCE%\mating89" ^
    --coverage-root "%COVERAGE_ROOT%\thirty_second" ^
    --coverage-root "%COVERAGE_ROOT%\three_min" ^
    --coverage-root "%COVERAGE_ROOT%\every_other" ^
    --coverage-root "%COVERAGE_ROOT%\eight_min" ^
    --coverage-root "%COVERAGE_ROOT%\mating89" ^
    --out "%FINAL_OUTPUT%" ^
    --force
if errorlevel 1 goto :failed

:success
echo.
echo ============================================================
echo Completed successfully: %date% %time%
echo Final labeling folder:
echo   %FINAL_OUTPUT%
echo Raw 30-second harvest remains at:
echo   %PRIOR_CONFIDENCE%
echo Raw new confidence harvest remains at:
echo   %NEW_CONFIDENCE%
echo Raw coverage harvest remains at:
echo   %COVERAGE_ROOT%
echo ============================================================
endlocal & exit /b 0

:confidence_batch
echo.
echo ============================================================
echo %~1
echo ============================================================
call "%DUAL_RUNNER%" "%~2" "%~3" "%WITHOUT_MODEL%" "%NEWEST_MODEL%" "%~4" "%~5" "%~6"
exit /b %ERRORLEVEL%

:coverage_batch
echo.
echo ============================================================
echo %~1
echo ============================================================
set "COVERAGE_SUMMARY=%~7"
if not defined COVERAGE_SUMMARY set "COVERAGE_SUMMARY=%~3"
"%PYTHON_BIN%" -u "%COVERAGE_SCRIPT%" ^
    --gt "%~2" ^
    --video-dir "%~3" ^
    --summary-dir "%COVERAGE_SUMMARY%" ^
    --out "%~4" ^
    --exclude-confidence-root "%~5" ^
    --holdout "%~6" ^
    --frames-per-session 75 ^
    --sample-every 2 ^
    --boundary-buffer 10 ^
    --stimulus-default-duration 10 ^
    --stimulus-padding 5 ^
    --min-gap 7 ^
    --resume
exit /b %ERRORLEVEL%

:find_python
set "PYTHON_BIN="
if defined DUAL_HARVEST_PYTHON if exist "%DUAL_HARVEST_PYTHON%" set "PYTHON_BIN=%DUAL_HARVEST_PYTHON%"
if not defined PYTHON_BIN if exist "%USERPROFILE%\anaconda\envs\pytorch_env\python.exe" set "PYTHON_BIN=%USERPROFILE%\anaconda\envs\pytorch_env\python.exe"
if not defined PYTHON_BIN if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_BIN=%CONDA_PREFIX%\python.exe"
if not defined PYTHON_BIN (
    echo ERROR: pytorch_env Python was not found.
    exit /b 2
)
"%PYTHON_BIN%" -c "import cv2, numpy, torch, tensorrt; from ultralytics import YOLO; print('Python and GPU imports OK')"
exit /b %ERRORLEVEL%

:validate_inputs
for %%F in ("%DUAL_RUNNER%" "%COVERAGE_SCRIPT%" "%ORGANIZER_SCRIPT%" "%THREE_GT%" "%EVERY_OTHER_GT%" "%EIGHT_GT%" "%THIRTY_GT%" "%MATING89_GT%" "%WITHOUT_MODEL%" "%NEWEST_MODEL%") do (
    if not exist "%%~F" (
        echo ERROR: Required file not found:
        echo   %%~F
        exit /b 2
    )
)
for %%D in ("%THREE_MEDIA%" "%EVERY_OTHER_MEDIA%" "%EIGHT_MEDIA%" "%THIRTY_MEDIA%" "%MATING89_MEDIA%" "%PRIOR_CONFIDENCE%") do (
    if not exist "%%~D\" (
        echo ERROR: Required folder not found:
        echo   %%~D
        exit /b 2
    )
)
exit /b 0

:failed
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" set "EXIT_CODE=2"
echo.
echo ERROR: frames_for_label stopped with exit code %EXIT_CODE%.
echo Read the final error above. After fixing it, run the same tmux command again;
echo completed session/model stages will resume instead of starting over.
endlocal & exit /b %EXIT_CODE%
