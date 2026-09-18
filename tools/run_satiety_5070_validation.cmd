@echo off
setlocal
cd /d "%~dp0\.."

REM Self-score the three named satiety recordings and separate model-evidence
REM failures from monitor or output-scheduling failures.

set "VIDEO_DIR=%~1"
set "MODEL=%~2"
if "%VIDEO_DIR%"=="" set "VIDEO_DIR=%USERPROFILE%\Downloads"

if "%MODEL%"=="" if exist "%VIDEO_DIR%\without_hn_5070.engine" set "MODEL=%VIDEO_DIR%\without_hn_5070.engine"
if "%MODEL%"=="" if exist "%VIDEO_DIR%\without_hn_5070_fp32.engine" set "MODEL=%VIDEO_DIR%\without_hn_5070_fp32.engine"
if "%MODEL%"=="" (
    echo ERROR: Neither exact default engine was found:
    echo   %VIDEO_DIR%\without_hn_5070.engine
    echo   %VIDEO_DIR%\without_hn_5070_fp32.engine
    echo.
    echo Engines actually present:
    dir /b "%VIDEO_DIR%\*without*.engine" 2>nul
    echo.
    echo Pass the exact engine as argument 2 if its filename differs.
    exit /b 1
)

for %%V in (
    "9_8min_20260720_185701_026657.mp4"
    "mating89_20260720_150730_151663.mp4"
    "26_8min_20260721_123121_771046.mp4"
) do (
    if not exist "%VIDEO_DIR%\%%~V" (
        echo ERROR: Required exact video missing: %VIDEO_DIR%\%%~V
        exit /b 1
    )
)

if not exist "%MODEL%" (
    echo ERROR: Exact engine/model not found: %MODEL%
    exit /b 1
)

python -c "import cv2, torch, ultralytics" 1>nul 2>nul
if errorlevel 1 (
    echo ERROR: Open this command in the activated pytorch_env.
    exit /b 1
)

echo Using exact model: %MODEL%
echo Video folder:      %VIDEO_DIR%
echo Output folder:     %VIDEO_DIR%\satiety_5070_validation
echo.

python tools\validate_satiety_5070.py ^
    --protocol tools\satiety_5070_ground_truth.csv ^
    --video-dir "%VIDEO_DIR%" ^
    --model "%MODEL%" ^
    --out "%VIDEO_DIR%\satiety_5070_validation"

if errorlevel 1 exit /b %errorlevel%
echo.
echo Results saved under: %VIDEO_DIR%\satiety_5070_validation
exit /b 0
