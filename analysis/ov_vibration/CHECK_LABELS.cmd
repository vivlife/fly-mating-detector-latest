@echo off
REM Check that every harvested frame and its .txt line up, BEFORE training.
REM Writes nothing. Run it on the PC by double-clicking, or:
REM     CHECK_LABELS.cmd <frames folder> <labels folder>
REM
REM Defaults assume:
REM     ..\harvested_frames        the PNGs, one folder per blind window
REM     ..\makesense_labels        the unzipped makesense export

cd /d "%~dp0"

set FRAMES=%~1
set LABELS=%~2
if "%FRAMES%"=="" set FRAMES=..\harvested_frames
if "%LABELS%"=="" set LABELS=..\makesense_labels

echo.
echo frames : %FRAMES%
echo labels : %LABELS%

if not exist "%FRAMES%" (
    echo.
    echo Frames folder not found. Pass it as the first argument:
    echo     CHECK_LABELS.cmd D:\path\to\harvested_frames D:\path\to\labels
    pause
    exit /b 1
)
if not exist "%LABELS%" (
    echo.
    echo Labels folder not found. Pass it as the second argument. If the .txt files
    echo sit beside the PNGs, point both arguments at the same folder.
    pause
    exit /b 1
)

call conda activate pytorch_env
if errorlevel 1 (
    echo.
    echo Could not activate pytorch_env. Any env with opencv and numpy works.
    pause
    exit /b 1
)

python merge_datasets.py --new "%FRAMES%" --new-labels "%LABELS%" --out check_only --dry-run
echo.
echo Nothing was written. Read the per-window table above:
echo   labeled     - you drew a box, becomes a positive
echo   no box      - you opened it and drew nothing, becomes a NEGATIVE
echo   not labeled - never opened, skipped entirely
pause
