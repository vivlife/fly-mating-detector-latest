@echo off
setlocal

REM Harvest the first seven retraining recordings with a 5070-built TensorRT
REM engine. Every positive output still needs a human bounding-box label.

set "DOWNLOADS=%USERPROFILE%\Downloads"
set "MODEL=%~1"
set "OUT_DIR=%~2"

if "%MODEL%"=="" (
    if exist "%DOWNLOADS%\without_hn_5070_fp32.engine" (
        set "MODEL=%DOWNLOADS%\without_hn_5070_fp32.engine"
    ) else if exist "%DOWNLOADS%\without_hn_5070.engine" (
        set "MODEL=%DOWNLOADS%\without_hn_5070.engine"
    ) else (
        echo ERROR: No 5070 TensorRT engine found.
        echo Expected either:
        echo   %DOWNLOADS%\without_hn_5070_fp32.engine
        echo   %DOWNLOADS%\without_hn_5070.engine
        echo Or pass the engine path as the first argument.
        exit /b 2
    )
)

if "%OUT_DIR%"=="" set "OUT_DIR=%DOWNLOADS%\satiety_training_seven_harvest"

for %%F in (
    "7_8min_20260720_185414_436638.mp4"
    "16_8min_20260721_112033_184238.mp4"
    "18_8min_20260721_114519_039562.mp4"
    "25_8min_20260721_120904_851855.mp4"
    "26_8min_20260721_123121_771046.mp4"
    "mating91_20260720_151122_527259.mp4"
    "mating93_20260720_153205_521492.mp4"
) do (
    if not exist "%DOWNLOADS%\%%~F" (
        echo ERROR: Missing video: %DOWNLOADS%\%%~F
        exit /b 2
    )
)

if exist "%OUT_DIR%" (
    echo ERROR: Output already exists: %OUT_DIR%
    echo Rename or delete it before running again.
    exit /b 2
)

echo Model: %MODEL%
echo Videos: %DOWNLOADS%
echo Output: %OUT_DIR%

call "%~dp0run_safe_retraining_harvest.cmd" ^
    "%~dp0satiety_training_seven.csv" ^
    "%DOWNLOADS%" ^
    "%DOWNLOADS%" ^
    "%MODEL%" ^
    "%OUT_DIR%" ^
    ""

exit /b %errorlevel%
