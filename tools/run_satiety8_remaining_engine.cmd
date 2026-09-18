@echo off
setlocal

REM Harvest the remaining scored eight-minute satiety recordings with a
REM 5070-built TensorRT engine and record the complete wall-clock duration.

set "STARTED_AT=%DATE% %TIME%"
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()"`) do set "HARVEST_START_MS=%%T"
set "EXIT_CODE=2"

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
        goto :finish
    )
)

if "%OUT_DIR%"=="" set "OUT_DIR=%DOWNLOADS%\satiety8_remaining_harvest"

for %%F in (
    "1_8min_20260720_182412_526407.mp4"
    "2_8min_20260720_182551_742746.mp4"
    "10_8min_20260720_190118_732382.mp4"
    "12_8min_20260721_111341_475291.mp4"
    "13_8min_20260721_111122_772469.mp4"
    "3_8min_20260720_183243_867094.mp4"
    "4_8min_20260720_183537_851862.mp4"
    "5_8min_20260720_181259_011581.mp4"
    "6_8min_20260720_184502_944791.mp4"
    "8_8min_20260720_190414_160025.mp4"
    "9_8min_20260720_185701_026657.mp4"
    "14_8min_20260721_113243_745210.mp4"
    "15_8min_20260721_111641_820112.mp4"
    "17_8min_20260721_113748_935984.mp4"
    "19_8min_20260721_114823_172049.mp4"
    "20_8min_20260721_115350_091273.mp4"
    "21_8min_20260721_115654_541613.mp4"
    "23_8min_20260721_120412_245177.mp4"
) do (
    if not exist "%DOWNLOADS%\%%~F" (
        echo ERROR: Missing video: %DOWNLOADS%\%%~F
        goto :finish
    )
)

if exist "%OUT_DIR%" (
    echo ERROR: Output already exists: %OUT_DIR%
    echo Rename or delete it before running again.
    goto :finish
)

echo Model: %MODEL%
echo Videos: %DOWNLOADS%
echo Output: %OUT_DIR%

set "HARVEST_INVOKED=1"
call "%~dp0run_safe_retraining_harvest.cmd" ^
    "%~dp0satiety8_remaining.csv" ^
    "%DOWNLOADS%" ^
    "%DOWNLOADS%" ^
    "%MODEL%" ^
    "%OUT_DIR%" ^
    ""

set "EXIT_CODE=%errorlevel%"

:finish
set "FINISHED_AT=%DATE% %TIME%"
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "$elapsed=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()-[int64]$env:HARVEST_START_MS; $span=[TimeSpan]::FromMilliseconds($elapsed); '{0}:{1:00}:{2:00}.{3:000}' -f [math]::Floor($span.TotalHours),$span.Minutes,$span.Seconds,$span.Milliseconds"`) do set "ELAPSED=%%T"
if not defined ELAPSED set "ELAPSED=unavailable"

echo.
echo Started: %STARTED_AT%
echo Finished: %FINISHED_AT%
echo Total elapsed time: %ELAPSED%
echo Exit code: %EXIT_CODE%

if defined HARVEST_INVOKED (
    if exist "%OUT_DIR%" (
        >"%OUT_DIR%\harvest_timing.txt" (
            echo Started: %STARTED_AT%
            echo Finished: %FINISHED_AT%
            echo Total elapsed time: %ELAPSED%
            echo Exit code: %EXIT_CODE%
        )
        echo Timing saved to: %OUT_DIR%\harvest_timing.txt
    )
)

exit /b %EXIT_CODE%
