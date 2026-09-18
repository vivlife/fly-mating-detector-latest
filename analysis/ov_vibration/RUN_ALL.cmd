@echo off
REM Train the merged dataset, replay ov7 through the whole program, then measure phantoms.
REM Each step waits for the one before it and the chain stops on the first failure.
REM
REM Expects the merge to have already written:
REM     C:\Users\crick\Downloads\mating_merged_v2_all
REM Nothing here overwrites a previous run: change RUNNAME for a second attempt.

setlocal

REM torch and numpy each ship their own libiomp5md.dll, and loading both aborts with
REM "OMP: Error #15". This is the standard workaround. setlocal keeps it to this window --
REM nothing is installed, removed, or changed inside pytorch_env.
set KMP_DUPLICATE_LIB_OK=TRUE

set DATA=C:\Users\crick\Downloads\mating_merged_v2_all\data.yaml
set PROJECT=C:\Users\crick\Downloads\mating_train_v1
set RUNNAME=merged_yolov8s
set VIDEOS=C:\Users\crick\Downloads\HARVEST_BLIND_GAPS_for_PC\videos
set BEST=%PROJECT%\%RUNNAME%\weights\best.pt

cd /d "%~dp0"
call conda activate pytorch_env
if errorlevel 1 goto failed

if not exist "%DATA%" (
    echo.
    echo %DATA% not found -- run merge_datasets.py first.
    goto failed
)

echo.
echo ============ 1/3  training yolov8s from the stock checkpoint ============
REM batch=16 rather than -1: AutoBatch measured 8.8 GB for 16 images on the 5070 Ti's 15.9 GB,
REM so 16 fits with room to spare, and a fixed size skips the profiling pass entirely.
yolo detect train model=yolov8s.pt data=%DATA% epochs=150 patience=30 imgsz=640 batch=16 seed=42 device=0 project=%PROJECT% name=%RUNNAME%
if errorlevel 1 goto failed

echo.
echo ============ 2/3  replaying ov7 through the whole program ============
python validate_model.py --weights "%BEST%" --session ov7 --videos "%VIDEOS%"
if errorlevel 1 goto failed

echo.
echo ============ 3/3  false positives on the held-out clip ============
yolo val model="%BEST%" data=%DATA% split=test
if errorlevel 1 goto failed

echo.
echo Done. What to read, in order of what matters:
echo   step 2, true mating 5 -- "SPLIT into 2 counted matings" becoming "ok" is the result
echo   step 3 -- every detection is a false positive; fewer than WITHOUT.pt means fewer phantoms
echo   step 1 mAP -- least informative, measured on frames the model already handled
pause
exit /b 0

:failed
echo.
echo A step failed above. Nothing later ran; fix it and start again.
pause
exit /b 1
